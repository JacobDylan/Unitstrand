# coding=utf-8
"""
Pipeline orchestration layer: the PipelineConfig (every user-tunable knob), the
fresh-per-run pset/toolbox builder, the unit-constraint schedule, and the main
mass-extinction (residual-boosting) GEP loop, which also returns train/val/test prediction
arrays for true-vs-predicted plotting.

Unit consistency is handled by two independent mechanisms:
  - unit-aware mutation (PipelineConfig.unit_aware_mutation_enabled, unit_bias_strength,
    unit_mutation_scope) biases point-mutation terminal replacement toward unit-correct
    terminals; when disabled, mut_uniform is wired with bias_strength=0.0, which
    pick_terminal() (see operators.py) treats as a plain uniform draw;
  - the unit-constraint schedule (PipelineConfig.unit_constraint_mode: none / first_round /
    all_rounds / custom) decides which rounds penalize, and then filter for, exact
    dimensional correctness.

The algorithm comes from the original research script; the generalizations here are:
  - every global the original closed over (unit_map, variable names, training data, toolbox,
    unit-penalty cache, ...) is an explicit parameter, so this can run repeatedly in one
    long-lived process for different datasets/configs without stale state;
  - run_mass_extinction_gep() additionally returns the ensemble's final train/val/test
    prediction arrays;
  - round_requires_units() is a user-selectable schedule instead of a hardcoded "round 1
    only";
  - gep_simple's per-generation stdout table (only ever printed for sub_idx==0) is captured
    via LogRedirector into a RunState instead of going to the process's real stdout, so a
    Streamlit background thread can surface it as live logs.
"""
import contextlib
import copy
import functools
import operator
import random
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
from deap import base, creator, tools
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import geppy as gep

from .data_prep import DataBundle
from .operators import (
    GEP_SYMBOLIC_FUNCTION_MAP,
    Square_root,
    mutate_uniform_unit_aware,
    protected_div,
)
from .units import UnitError, compute_unit_penalty, get_units, get_units_graded


# =====================================================================================
# Config
# =====================================================================================
@dataclass
class PipelineConfig:
    # --- run scope ---
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2])
    n_rounds: int = 1
    pop_size: int = 500
    max_gen: int = 200
    # Per-round population budget split into this many independently-evolved partitioned
    # populations; their final hall-of-fame + population are pooled afterward and the single
    # best candidate is picked. 50 matches 2M2P's default restart count -- with n_rounds now
    # defaulting to 1, a default run's total search effort is directly comparable to 2M2P's
    # single-shot 50-restart Source model instead of being multiplied across several rounds.
    n_subpops: int = 50
    # Ensemble-acceptance gate: a round's winning candidate is only kept (appended in
    # 'add_terms' mode, or swapped in in 'fine_tune_last' mode) if it improves this
    # equal-weighted train+val R2 (0.5*(train_r2 + val_r2), same equal-weighting rationale as
    # round_selection_metric above -- avoids letting val dominate when val >> train in size) by
    # more than this amount over the ensemble's current combined R2. Previously this gate was
    # validation-R2-only; it now folds training performance in too, matching how the
    # round-winner is itself selected (see combined_score_c at its use site).
    min_r2_improvement: float = 0.002
    unit_tol: float = 1e-6
    # Metric used to pick each round's winning candidate (and gate ensemble acceptance).
    # 'mae' (default) -- equal-weighted average of train+val MAE against the residual; a
    # deliberate anti-overfitting choice (see the comment at its use site) that avoids letting
    # val dominate when val >> train in size. 'r2' -- matches 2M2P's Source-model selection,
    # which scores candidates by R2 instead.
    round_selection_metric: str = 'mae'

    # --- unit-constraint schedule (generalized from the original's hardcoded "round 1 only") ---
    # 'first_round' (default, matches the original script) | 'all_rounds' | 'none' | 'custom'
    unit_constraint_mode: str = 'first_round'
    unit_constraint_custom_rounds: List[int] = field(default_factory=list)

    # How the unit penalty is computed when checking/scoring a chromosome's dimensional
    # consistency (see get_unit_penalty_cached / get_unit_penalty_per_gene_cached below).
    # 'whole_chromosome' (default): simplify ALL n_genes genes, already combined via
    # gene_linker, into ONE expression, and check only that single derived unit against
    # target_unit. For a sum-linked multigenic chromosome this means every gene's own unit
    # only gets compared to whichever gene sympy's Add happens to put first -- not directly to
    # target_unit -- so two different failure modes (genes disagreeing with each other vs. the
    # whole thing disagreeing with target_unit) get blended into one opaque number.
    # 'per_gene': each of the n_genes gene outputs is independently simplified and checked
    # against target_unit on its own, then averaged (mean) across genes into one score -- a
    # cleaner, more granular signal ("3 of 4 genes are already right, only this one is off")
    # that gives evolution a clearer gradient toward fixing specific genes rather than one
    # blended whole-chromosome verdict. Only meaningful when gene_linker='sum' (every additive
    # term in a sum must independently carry the target's unit by definition of dimensional
    # analysis); with gene_linker='product' this automatically falls back to
    # 'whole_chromosome' behavior regardless of this setting, since individual genes in a
    # product are SUPPOSED to have different units that only need to multiply out correctly,
    # not each independently match target_unit.
    unit_penalty_granularity: str = 'whole_chromosome'

    # --- unit-aware mutation (toggle + strength; see module docstring) ---
    unit_aware_mutation_enabled: bool = True
    unit_bias_strength: float = 3.0
    # What the unit-aware terminal-replacement bias is computed AGAINST (see
    # operators.py::_mutate_uniform_from_pool for the full mechanics).
    # 'sibling' (default, original behavior): only fires when the mutated locus's immediate
    # parent is add/sub, and biases toward whatever unit the OTHER child of that same add/sub
    # currently happens to have -- a purely local, one-hop heuristic that only ever looks at
    # the node directly being matched against, and ignores mul/protected_div/Square_root
    # parents entirely.
    # 'whole_gene': instead back-propagates the REQUIRED unit for this exact locus from the
    # gene's root all the way down through every operator on the path (add/sub pass the
    # requirement through unchanged; mul/protected_div divide/multiply by the OTHER child's
    # actual current unit; Square_root squares it) -- i.e. "what unit would need to sit here
    # for the WHOLE GENE to come out dimensionally correct", not just to match whatever single
    # sibling this locus happens to be paired with. Covers every operator in the primitive set,
    # and reflects the gene's real target instead of a possibly-already-wrong sibling. For
    # gene_linker='product', the per-gene target itself is also derived chromosome-wide
    # (target_unit divided by the other genes' current actual units) rather than assuming every
    # gene must equal target_unit directly.
    unit_mutation_scope: str = 'sibling'

    # --- gene / chromosome shape ---
    head_length: int = 5
    round1_head_length: int = 17
    rnc_array_length: int = 10
    rnc_min: int = -10
    rnc_max: int = 10
    # 4 genes per chromosome (raised from 1 -- monogenic), linked by gene_linker below (sum by
    # default), applied to EVERY round (see configure_round_genes, called fresh each round with
    # this same config.n_genes). Matches 2M2P's default gene count, giving each round's
    # chromosome the same 4-term joint-fit expressive power as 2M2P's single-shot model, at no
    # extra runtime cost (chromosome shape, not search budget).
    n_genes: int = 4
    # How a chromosome's n_genes compiled gene outputs are combined into one scalar (only
    # matters when n_genes > 1 -- a monogenic chromosome has no linker regardless). 'sum'
    # (default): genes are additively combined (link_sum below) -- this is the tool's original
    # mass-extinction behavior, and requires every gene to independently resolve to the SAME
    # unit for the whole chromosome to be dimensionally valid (see units.py's Add handling).
    # 'product': genes are multiplicatively combined (link_prod below) -- units COMBINE across
    # genes instead of having to match (e.g. a length-gene times an area-gene yields a
    # volume-unit chromosome), which the dimensional-analysis engine already supports natively
    # (units.py's Mul handling applies regardless of which linker produced the expression), so
    # no changes were needed there to support this option.
    gene_linker: str = 'sum'

    # --- round behavior: what rounds 2+ actually search for ---
    # 'add_terms' (default): every round searches for a BRAND NEW term fitted to the current
    # residual, which gets APPENDED to the ensemble on acceptance (the ensemble grows by one
    # term per accepted round) -- this is the tool's original mass-extinction-boosting
    # behavior. 'fine_tune_last': round 1 is unchanged (there's nothing yet to fine-tune), but
    # every later round instead REFINES the most recently accepted term -- it seeds each
    # partitioned population with a copy of that term's individual (instead of a fully random
    # population, letting evolution's own mutation/crossover diverge it from there) and
    # searches against the residual with that term's own contribution added back in, so it's
    # polishing the SAME term rather than discovering an additional one; on acceptance the
    # refined term REPLACES the previous version instead of being appended. Useful for e.g.
    # running round 1 under a strict unit constraint to find a dimensionally-valid seed
    # expression, then relaxing the constraint (unit_constraint_mode) for later rounds while
    # keeping unit-aware mutation's soft bias, to let that same expression keep improving
    # without being forced to stay exactly dimensionally correct.
    round_mode: str = 'add_terms'

    # --- selection / operator probabilities (advanced) ---
    tournament_size: int = 5
    n_elites: int = 1
    mut_uniform_ind_pb: float = 0.05
    mut_invert_pb: float = 0.1
    mut_is_transpose_pb: float = 0.1
    mut_ris_transpose_pb: float = 0.1
    mut_gene_transpose_pb: float = 0.1
    cx_1p_pb: float = 0.3
    cx_2p_pb: float = 0.2
    cx_gene_pb: float = 0.1


def round_requires_units(round_num: int, config: PipelineConfig) -> bool:
    mode = config.unit_constraint_mode
    if mode == 'first_round':
        return round_num == 1
    if mode == 'all_rounds':
        return True
    if mode == 'none':
        return False
    if mode == 'custom':
        return round_num in (config.unit_constraint_custom_rounds or [])
    raise ValueError(f"Unknown unit_constraint_mode: {mode!r}")


def round_head_length(round_num: int, config: PipelineConfig) -> int:
    """Round 1 uses a longer head (more search depth, since it's typically the only round
    required to be exactly dimensionally correct); every later round uses the standard
    (shorter) head length. Gene COUNT is a separate, round-independent knob -- see
    config.n_genes, applied identically to every round by configure_round_genes -- so
    multigenic chromosomes are fully available regardless of round number or boosting."""
    if round_num == 1:
        return config.round1_head_length
    return config.head_length


# =====================================================================================
# Extended data: thin wrapper around DataBundle holding the terminal alphabet the GEP search
# runs over. variable_names/unit_map/S_*_list are exactly the dataset's raw input columns.
# =====================================================================================
@dataclass
class ExtendedData:
    bundle: DataBundle
    variable_names: List[str]
    unit_map: Dict[str, str]
    S_train_list: List[np.ndarray]
    S_val_list: List[np.ndarray]
    S_test_list: List[np.ndarray]


def build_extended_data(bundle: DataBundle, config: PipelineConfig, log_fn: Optional[Callable] = None) -> ExtendedData:
    return ExtendedData(
        bundle=bundle,
        variable_names=list(bundle.variable_names),
        unit_map=dict(bundle.unit_map),
        S_train_list=list(bundle.S_train_list),
        S_val_list=list(bundle.S_val_list),
        S_test_list=list(bundle.S_test_list),
    )


# =====================================================================================
# DEAP creator objects -- must be created exactly ONCE per process (DEAP raises/warns on
# re-creation of the same named class), never per run.
# =====================================================================================
def _ensure_creator():
    if not hasattr(creator, 'FitnessMin'):
        creator.create('FitnessMin', base.Fitness, weights=(-1,))
    if not hasattr(creator, 'Individual'):
        creator.create('Individual', gep.Chromosome, fitness=creator.FitnessMin)


@dataclass
class ToolboxBundle:
    pset: object
    toolbox: object


def build_pset_and_toolbox(ext: ExtendedData, config: PipelineConfig) -> ToolboxBundle:
    """Builds a FRESH PrimitiveSet + Toolbox for this run. Must be called once per pipeline
    run (not reused across runs with different datasets/configs/terminal alphabets)."""
    _ensure_creator()

    pset = gep.PrimitiveSet('Main', input_names=ext.variable_names)
    pset.add_function(operator.add, 2)
    pset.add_function(operator.sub, 2)
    pset.add_function(protected_div, 2)
    pset.add_function(operator.mul, 2)
    pset.add_function(Square_root, 1)
    pset.add_rnc_terminal()

    toolbox = gep.Toolbox()
    toolbox.register('rnc_gen', random.randint, a=config.rnc_min, b=config.rnc_max)
    toolbox.register('compile', gep.compile_, pset=pset)

    toolbox.register('select', tools.selTournament, tournsize=config.tournament_size)
    # Unit-aware mutation toggle: when disabled, bias_strength=0.0 makes pick_terminal()
    # (operators.py) fall back to a plain uniform terminal draw -- no separate "plain"
    # mutation operator is needed, see module docstring.
    effective_bias_strength = config.unit_bias_strength if config.unit_aware_mutation_enabled else 0.0
    toolbox.register('mut_uniform', mutate_uniform_unit_aware, pset_local=pset, unit_map_local=ext.unit_map,
                      ind_pb=config.mut_uniform_ind_pb, bias_strength=effective_bias_strength,
                      mutation_scope=config.unit_mutation_scope, target_unit=ext.bundle.target_unit,
                      gene_linker=config.gene_linker, pb=1)

    toolbox.register('mut_invert', gep.invert, pb=config.mut_invert_pb)
    toolbox.register('mut_is_transpose', gep.is_transpose, pb=config.mut_is_transpose_pb)
    toolbox.register('mut_ris_transpose', gep.ris_transpose, pb=config.mut_ris_transpose_pb)
    toolbox.register('mut_gene_transpose', gep.gene_transpose, pb=config.mut_gene_transpose_pb)
    toolbox.register('cx_1p', gep.crossover_one_point, pb=config.cx_1p_pb)
    toolbox.register('cx_2p', gep.crossover_two_point, pb=config.cx_2p_pb)
    toolbox.register('cx_gene', gep.crossover_gene, pb=config.cx_gene_pb)

    return ToolboxBundle(pset=pset, toolbox=toolbox)


def link_sum(*gene_outputs):
    """Additive multi-gene linker: sums every gene's compiled output. geppy calls this once
    with all n_genes outputs unpacked as positional args (not a pairwise reduce). Works
    unchanged for both numeric evaluation (floats, inside toolbox.compile) and symbolic
    simplification (sympy expressions, inside gep.simplify) since both support Python's
    built-in sum(). Revives the intent of the original script's dead-code Link_sum_N
    functions, generalized to any gene count instead of one hardcoded function per N."""
    return sum(gene_outputs)


def link_prod(*gene_outputs):
    """Multiplicative multi-gene linker: multiplies every gene's compiled output together.
    Same calling convention as link_sum (geppy unpacks all n_genes outputs as positional args).
    Works unchanged for numeric evaluation (floats) and symbolic simplification (sympy
    expressions) since both overload '*'. Unlike link_sum, this does NOT require every gene to
    resolve to the same unit -- units.py's dimensional-analysis walker already handles Mul
    nodes by combining (multiplying) each factor's unit, so a chromosome linked this way is
    checked against that combined unit automatically, with no changes needed elsewhere."""
    return functools.reduce(operator.mul, gene_outputs)


_GENE_LINKERS = {'sum': link_sum, 'product': link_prod}


def configure_round_genes(tb: ToolboxBundle, head_length: int, config: PipelineConfig):
    tb.toolbox.register('gene_gen', gep.GeneDc, pset=tb.pset, head_length=head_length,
                         rnc_gen=tb.toolbox.rnc_gen, rnc_array_length=config.rnc_array_length)
    if config.n_genes > 1:
        try:
            linker = _GENE_LINKERS[config.gene_linker]
        except KeyError:
            raise ValueError(f"Unknown gene_linker {config.gene_linker!r}. "
                              f"Must be one of {list(_GENE_LINKERS)}.")
    else:
        linker = None
    tb.toolbox.register('individual', creator.Individual, gene_gen=tb.toolbox.gene_gen,
                         n_genes=config.n_genes, linker=linker)
    tb.toolbox.register('population', tools.initRepeat, list, tb.toolbox.individual)


# =====================================================================================
# Unit-penalty machinery (cache passed explicitly -- no module-level global)
# =====================================================================================
def get_unit_penalty_cached(individual, cache: dict, unit_map: dict, target_unit) -> float:
    key = repr(individual)
    cached = cache.get(key)
    if cached is not None:
        return cached
    try:
        symbolic_expression = gep.simplify(individual, symbolic_function_map=GEP_SYMBOLIC_FUNCTION_MAP)
        try:
            symb_units, internal_cost = get_units_graded(str(symbolic_expression), unit_map)
            final_penalty = compute_unit_penalty(symb_units, target_unit)
            unit_penalty = final_penalty + internal_cost
        except (UnitError, ValueError, ZeroDivisionError):
            unit_penalty = 10.0
    except (ZeroDivisionError, KeyError):
        unit_penalty = 10.0
    cache[key] = unit_penalty
    return unit_penalty


def get_unit_penalty_per_gene_cached(individual, cache: dict, unit_map: dict, target_unit) -> float:
    """Like get_unit_penalty_cached, but scores EACH gene's own derived unit against
    target_unit independently, then averages (mean) across genes -- see
    PipelineConfig.unit_penalty_granularity for the full rationale. Caller is responsible for
    only invoking this when it's actually meaningful (gene_linker='sum'); see
    get_unit_penalty_for_config, which is what every call site in this module actually uses."""
    key = ('per_gene', repr(individual))
    cached = cache.get(key)
    if cached is not None:
        return cached
    penalties = []
    for gene in individual:
        try:
            gene_expr = gep.simplify(gene, symbolic_function_map=GEP_SYMBOLIC_FUNCTION_MAP)
            try:
                gene_units, internal_cost = get_units_graded(str(gene_expr), unit_map)
                gene_penalty = compute_unit_penalty(gene_units, target_unit) + internal_cost
            except (UnitError, ValueError, ZeroDivisionError):
                gene_penalty = 10.0
        except (ZeroDivisionError, KeyError):
            gene_penalty = 10.0
        penalties.append(gene_penalty)
    unit_penalty = float(np.mean(penalties)) if penalties else 10.0
    cache[key] = unit_penalty
    return unit_penalty


def get_unit_penalty_for_config(individual, cache: dict, unit_map: dict, target_unit,
                                 config: "PipelineConfig") -> float:
    """Dispatches to the whole-chromosome or per-gene unit penalty depending on
    config.unit_penalty_granularity -- the single entry point every call site in this module
    uses, so the granularity choice is applied consistently everywhere a unit penalty is
    computed (mutation-time fitness, unit-exactness filtering, and final reporting alike)."""
    if config.unit_penalty_granularity == 'per_gene' and config.gene_linker == 'sum' and config.n_genes > 1:
        return get_unit_penalty_per_gene_cached(individual, cache, unit_map, target_unit)
    return get_unit_penalty_cached(individual, cache, unit_map, target_unit)


def make_round_evaluator(residual_train_scaled, S_train_list, toolbox, max_gen_local, require_units,
                          pop_size_local, cache, unit_map, target_unit, config):
    _state = {"count": 0}

    def evaluate(individual):
        _state["count"] += 1
        func = toolbox.compile(individual)
        Yp = np.array(list(map(func, *S_train_list)))
        mae = mean_absolute_error(residual_train_scaled, Yp)
        if require_units:
            current_gen = _state["count"] // pop_size_local
            penalty_weight = min(1.0, current_gen / (max_gen_local * 0.3))
            unit_penalty = get_unit_penalty_for_config(individual, cache, unit_map, target_unit, config)
            mae = mae * (1 + penalty_weight * (unit_penalty - 1))
        return (mae,)

    return evaluate


# =====================================================================================
# Thread-safe progress/log object + stdout capture for gep_simple's verbose printing
# =====================================================================================
class LogRedirector:
    """File-like object forwarding each completed line written to it to *log_fn*. Used to
    capture gep.gep_simple's built-in per-generation stats table (printed via plain `print`)
    without reimplementing gep_simple internals."""

    def __init__(self, log_fn: Callable[[str], None]):
        self.log_fn = log_fn
        self._buf = ''

    def write(self, s):
        self._buf += s
        while '\n' in self._buf:
            line, self._buf = self._buf.split('\n', 1)
            if line.strip():
                self.log_fn(line)

    def flush(self):
        pass


class RunState:
    """Plain thread-safe container for a background pipeline run's progress -- deliberately
    NOT Streamlit-specific (never calls st.* itself) so it can be safely mutated from a
    background thread; the Streamlit script polls it from the main thread and renders."""

    def __init__(self):
        self._lock = threading.Lock()
        self.logs: List[str] = []
        self.progress: dict = {}
        self.done: bool = False
        self.result = None
        self.error: Optional[str] = None

    def log(self, msg):
        with self._lock:
            self.logs.append(str(msg))

    def get_logs(self, start: int = 0) -> List[str]:
        with self._lock:
            return list(self.logs[start:])

    def set_progress(self, **kwargs):
        with self._lock:
            self.progress.update(kwargs)

    def get_progress(self) -> dict:
        with self._lock:
            return dict(self.progress)

    def mark_done(self, result):
        with self._lock:
            self.result = result
            self.done = True

    def mark_error(self, err):
        with self._lock:
            self.error = str(err)
            self.done = True


# =====================================================================================
# Main per-seed mass-extinction GEP loop
# =====================================================================================
def run_mass_extinction_gep(seed: int, config: PipelineConfig, ext: ExtendedData, tb: ToolboxBundle,
                             cache: dict, log_fn: Optional[Callable[[str], None]] = None,
                             progress_fn: Optional[Callable[..., None]] = None) -> dict:
    log = log_fn or (lambda *a, **k: None)
    progress = progress_fn or (lambda **k: None)
    bundle = ext.bundle
    toolbox = tb.toolbox

    ensemble = []
    ensemble_pred_train = np.zeros_like(bundle.Y_train_real, dtype=float)
    ensemble_pred_val = np.zeros_like(bundle.Y_val_real, dtype=float)

    t0 = time.time()
    for round_num in range(1, config.n_rounds + 1):
        progress(round=round_num, n_rounds=config.n_rounds, stage='round_start')

        # fine_tune_this_round: round 1 always behaves as 'add_terms' (there's nothing yet to
        # fine-tune); from round 2 on, 'fine_tune_last' instead refines the most recently
        # accepted term in place -- see PipelineConfig.round_mode.
        fine_tune_this_round = (config.round_mode == 'fine_tune_last' and round_num > 1 and bool(ensemble))

        if fine_tune_this_round:
            last_term = ensemble[-1]
            last_contrib_train = (last_term['coeff']
                                   * np.array(list(map(last_term['func'], *ext.S_train_list)))
                                   * bundle.Y_scale)
            last_contrib_val = (last_term['coeff']
                                 * np.array(list(map(last_term['func'], *ext.S_val_list)))
                                 * bundle.Y_scale)
            base_pred_train = ensemble_pred_train - last_contrib_train
            base_pred_val = ensemble_pred_val - last_contrib_val
            log(f'\n{"="*80}\n[seed {seed}][round {round_num}] fine-tuning the last accepted term '
                f'(replacing it in place, not appending a new one)\n{"="*80}')
        else:
            base_pred_train = ensemble_pred_train
            base_pred_val = ensemble_pred_val
            log(f'\n{"="*80}\n[seed {seed}][round {round_num}] mass extinction: fresh population hunting the residual\n{"="*80}')

        residual_train_real = bundle.Y_train_real - base_pred_train
        residual_train_scaled = residual_train_real / bundle.Y_scale
        residual_val_real = bundle.Y_val_real - base_pred_val
        residual_val_scaled = residual_val_real / bundle.Y_scale

        require_units = round_requires_units(round_num, config)
        # Fine-tune rounds reuse round 1's head length (not the normal round-2+ head length)
        # regardless of round_num -- the seed individual we're about to inject was itself built
        # with round1_head_length (directly in round 2, or carried forward from an earlier
        # fine-tune round), and crossover/transposition operators assume a uniform gene length
        # across the population, so every fresh individual generated this round must match it.
        head_length_round = config.round1_head_length if fine_tune_this_round else round_head_length(round_num, config)
        configure_round_genes(tb, head_length_round, config)

        subpop_size = max(config.pop_size // config.n_subpops, 10)
        subpop_hof_size = max(30 // config.n_subpops, 5)
        log(f'[seed {seed}][round {round_num}] gene config: head_length={head_length_round}  '
            f'n_genes={config.n_genes}  require_units={require_units}')
        log(f'[seed {seed}][round {round_num}] partitioning budget into {config.n_subpops} partitioned '
            f'populations of size {subpop_size}')

        random.seed(seed * 1000 + round_num)

        candidates_by_repr = {}
        for sub_idx in range(config.n_subpops):
            progress(round=round_num, n_rounds=config.n_rounds, sub_idx=sub_idx + 1,
                     n_subpops=config.n_subpops, stage='subpop_running')
            toolbox.register('evaluate', make_round_evaluator(
                residual_train_scaled, ext.S_train_list, toolbox, config.max_gen, require_units,
                subpop_size, cache, ext.unit_map, bundle.target_unit, config))
            pop = toolbox.population(n=subpop_size)
            if fine_tune_this_round:
                # Warm-start: inject a copy of the term being refined into this partitioned
                # population's initial generation (replacing one random individual). Its
                # fitness must be invalidated -- it was last evaluated against a different
                # round's residual/evaluator, so gep_simple must re-score it under this one.
                seed_ind = copy.deepcopy(last_term['individual'])
                if seed_ind.fitness.valid:
                    del seed_ind.fitness.values
                pop[0] = seed_ind
            hof = tools.HallOfFame(subpop_hof_size)
            stats = tools.Statistics(key=lambda ind: ind.fitness.values[0])
            stats.register('min', np.min)
            stats.register('avg', np.mean)

            sub_verbose = sub_idx == 0
            if sub_verbose and log_fn is not None:
                with contextlib.redirect_stdout(LogRedirector(log)):
                    pop, _log = gep.gep_simple(pop, toolbox, n_generations=config.max_gen,
                                                n_elites=config.n_elites, stats=stats, hall_of_fame=hof,
                                                verbose=True)
            else:
                pop, _log = gep.gep_simple(pop, toolbox, n_generations=config.max_gen,
                                            n_elites=config.n_elites, stats=stats, hall_of_fame=hof,
                                            verbose=False)

            final_record = stats.compile(pop)
            log(f'[seed {seed}][round {round_num}] sub-population {sub_idx+1}/{config.n_subpops} '
                f'done: final min={final_record["min"]:.6g} avg={final_record["avg"]:.6g}')

            for ind in list(hof) + list(pop):
                candidates_by_repr[repr(ind)] = ind

        scored_candidates = []
        for ind in candidates_by_repr.values():
            if require_units:
                pen = get_unit_penalty_for_config(ind, cache, ext.unit_map, bundle.target_unit, config)
                if abs(pen - 1.0) > config.unit_tol:
                    continue
            func_c = toolbox.compile(ind)
            term_train_scaled_c = np.array(list(map(func_c, *ext.S_train_list)))
            term_val_scaled_c = np.array(list(map(func_c, *ext.S_val_list)))
            # Combined train+val score (equal-weighted average across the two splits, not a
            # pooled/concatenated metric -- that would let val dominate whenever
            # len(val) >> len(train), e.g. 15 train vs 300 val points). This
            # is what actually picks the round's winning candidate -- so a candidate that fits
            # the training residual well but is catastrophically wrong on validation (e.g. a
            # near-singular expression whose denominator happens to be ~0 for some val rows) no
            # longer wins just because its train error was lowest.
            #
            # 'mae' (default): lower is better, used directly as the ascending sort key below.
            # 'r2' (matches 2M2P's Source-model selection): higher is better, so negated to fit
            # the same ascending-sort-key convention.
            if config.round_selection_metric == 'r2':
                r2_train_c = r2_score(residual_train_scaled, term_train_scaled_c)
                r2_val_c = r2_score(residual_val_scaled, term_val_scaled_c)
                combined_score_c = -0.5 * (r2_train_c + r2_val_c)
            else:
                mae_train_c = mean_absolute_error(residual_train_scaled, term_train_scaled_c)
                mae_val_c = mean_absolute_error(residual_val_scaled, term_val_scaled_c)
                combined_score_c = 0.5 * (mae_train_c + mae_val_c)
            scored_candidates.append((combined_score_c, ind, func_c))

        if require_units:
            log(f'[seed {seed}][round {round_num}] {len(candidates_by_repr)} unique individuals scanned, '
                f'{len(scored_candidates)} exactly unit-valid (unit_penalty==1.0)')
        else:
            log(f'[seed {seed}][round {round_num}] {len(candidates_by_repr)} unique individuals scanned, '
                f'units unconstrained (any units accepted)')

        if not scored_candidates:
            log(f'[seed {seed}][round {round_num}] NO candidate found in hof+population. STOPPING.')
            break

        scored_candidates.sort(key=lambda t: t[0])
        _, best, func = scored_candidates[0]

        term_train_scaled = np.array(list(map(func, *ext.S_train_list)))
        term_train_real = term_train_scaled * bundle.Y_scale
        term_val_real = np.array(list(map(func, *ext.S_val_list))) * bundle.Y_scale

        denom = float(np.sum(term_train_real ** 2))
        c = float(np.sum(residual_train_real * term_train_real) / denom) if denom > 0 else 0.0

        # base_pred_train/val equals ensemble_pred_train/val in 'add_terms' mode (or round 1),
        # and equals the ensemble prediction with the term-being-refined already subtracted out
        # in a fine-tune round -- see its computation at the top of this round.
        candidate_pred_train = base_pred_train + c * term_train_real
        candidate_pred_val = base_pred_val + c * term_val_real

        prev_train_r2 = r2_score(bundle.Y_train_real, ensemble_pred_train) if ensemble else -np.inf
        prev_val_r2 = r2_score(bundle.Y_val_real, ensemble_pred_val) if ensemble else -np.inf
        new_train_r2 = r2_score(bundle.Y_train_real, candidate_pred_train)
        new_val_r2 = r2_score(bundle.Y_val_real, candidate_pred_val)
        # Equal-weighted combined R2 -- same 0.5/0.5 train+val weighting as combined_score_c
        # above, so the "did this help?" gate uses the same anti-overfitting philosophy as the
        # candidate-selection step itself, rather than mixing a combined-selection metric with
        # a val-only acceptance threshold.
        prev_combined_r2 = 0.5 * (prev_train_r2 + prev_val_r2) if ensemble else -np.inf
        new_combined_r2 = 0.5 * (new_train_r2 + new_val_r2)

        simplified = gep.simplify(best, symbolic_function_map=GEP_SYMBOLIC_FUNCTION_MAP)
        # The terminals are the raw input variables, so the "expanded to raw variables" form
        # (expr_expanded, which app.py reports) is identical to the simplified form.
        expanded = simplified
        try:
            eq_units = get_units(str(simplified), ext.unit_map)
        except Exception as e:
            eq_units = f'ERROR: {e}'
        penalty = get_unit_penalty_for_config(best, cache, ext.unit_map, bundle.target_unit, config)

        log(f'[seed {seed}][round {round_num}] elapsed so far: {time.time()-t0:.1f}s')
        log(f'[seed {seed}][round {round_num}] best term (scaled vars): {simplified}')
        log(f'[seed {seed}][round {round_num}] derived units: {eq_units}  (target: {bundle.target_unit})  '
            f'unit_penalty: {penalty}')
        log(f'[seed {seed}][round {round_num}] refit coefficient c = {c:.6g}')
        log(f'[seed {seed}][round {round_num}] train R2 before={prev_train_r2:.4f}  after={new_train_r2:.4f}')
        log(f'[seed {seed}][round {round_num}] val   R2 before={prev_val_r2:.4f}  after={new_val_r2:.4f}')
        log(f'[seed {seed}][round {round_num}] combined (train+val)/2 R2 before={prev_combined_r2:.4f}  '
            f'after={new_combined_r2:.4f}  delta={new_combined_r2-prev_combined_r2:.4f}')

        if new_combined_r2 - prev_combined_r2 > config.min_r2_improvement or not ensemble:
            term_entry = {'round': round_num, 'expr': simplified, 'expr_expanded': expanded,
                          'coeff': c, 'units': eq_units, 'penalty': penalty, 'func': func,
                          'individual': best}
            if fine_tune_this_round:
                ensemble[-1] = term_entry
                log(f'[seed {seed}][round {round_num}] REFINED last term in place (replacing the '
                    f'previous version, ensemble still has {len(ensemble)} term(s)).')
            else:
                ensemble.append(term_entry)
                log(f'[seed {seed}][round {round_num}] ACCEPTED into ensemble (term #{len(ensemble)}).')
            ensemble_pred_train = candidate_pred_train
            ensemble_pred_val = candidate_pred_val
        else:
            verb = 'improve the refined term' if fine_tune_this_round else 'improve'
            log(f'[seed {seed}][round {round_num}] REJECTED (combined train+val R2 did not {verb} by > '
                f'{config.min_r2_improvement}). STOPPING.')
            break

    log(f'\n{"="*80}\n[seed {seed}] FINAL ENSEMBLE ({len(ensemble)} term(s)), elapsed {time.time()-t0:.1f}s\n{"="*80}')
    for term in ensemble:
        log(f"  round {term['round']}: {term['coeff']:.6g} * ({term['expr_expanded']})   "
            f"units={term['units']}  unit_penalty={term['penalty']}")

    ensemble_pred_test = np.zeros_like(bundle.Y_test_real, dtype=float)
    for term in ensemble:
        ensemble_pred_test += term['coeff'] * np.array(list(map(term['func'], *ext.S_test_list))) * bundle.Y_scale

    result = {
        'seed': seed,
        'ensemble': ensemble,
        'elapsed_s': time.time() - t0,
        'train_r2': r2_score(bundle.Y_train_real, ensemble_pred_train),
        'train_mae': mean_absolute_error(bundle.Y_train_real, ensemble_pred_train),
        'train_rmse': mean_squared_error(bundle.Y_train_real, ensemble_pred_train) ** 0.5,
        'val_r2': r2_score(bundle.Y_val_real, ensemble_pred_val),
        'val_mae': mean_absolute_error(bundle.Y_val_real, ensemble_pred_val),
        'val_rmse': mean_squared_error(bundle.Y_val_real, ensemble_pred_val) ** 0.5,
        'test_r2': r2_score(bundle.Y_test_real, ensemble_pred_test),
        'test_mae': mean_absolute_error(bundle.Y_test_real, ensemble_pred_test),
        'test_rmse': mean_squared_error(bundle.Y_test_real, ensemble_pred_test) ** 0.5,
        # NEW vs the original script -- needed for true-vs-predicted plots in the app.
        'pred_train': ensemble_pred_train,
        'pred_val': ensemble_pred_val,
        'pred_test': ensemble_pred_test,
    }

    log('\n--- FINAL ensemble performance ---')
    log('train  R2 %.4f  MAE %.4g  RMSE %.4g' % (result['train_r2'], result['train_mae'], result['train_rmse']))
    log('val    R2 %.4f  MAE %.4g  RMSE %.4g' % (result['val_r2'], result['val_mae'], result['val_rmse']))
    log('test   R2 %.4f  MAE %.4g  RMSE %.4g' % (result['test_r2'], result['test_mae'], result['test_rmse']))

    return result


def run_all_seeds(config: PipelineConfig, bundle: DataBundle, run_state: RunState):
    """Top-level orchestrator meant to be run in a background thread. Builds the toolbox ONCE
    (shared across all seeds, matching the original script's single-build-many-seeds
    structure), then runs run_mass_extinction_gep per seed. Never calls st.* -- only mutates
    *run_state*, which the Streamlit script polls and renders."""
    try:
        ext = build_extended_data(bundle, config, log_fn=run_state.log)
        run_state.log(f'Terminal alphabet: {len(ext.variable_names)} terminals (raw input variables).')

        tb = build_pset_and_toolbox(ext, config)
        cache: dict = {}

        all_results = []
        n_seeds = len(config.seeds)
        for i, seed in enumerate(config.seeds):
            run_state.set_progress(seed_index=i, n_seeds=n_seeds, seed=seed, round=0, n_rounds=config.n_rounds)
            res = run_mass_extinction_gep(
                seed, config, ext, tb, cache, log_fn=run_state.log,
                progress_fn=lambda **kw: run_state.set_progress(seed_index=i, n_seeds=n_seeds, seed=seed, **kw),
            )
            all_results.append(res)

        run_state.log(f'\n{"="*80}\nSUMMARY ACROSS {n_seeds} SEED(S)\n{"="*80}')
        for r in all_results:
            run_state.log(f"seed {r['seed']}: #terms={len(r['ensemble'])}  train R2={r['train_r2']:.4f}  "
                           f"val R2={r['val_r2']:.4f}  test R2={r['test_r2']:.4f}  elapsed={r['elapsed_s']:.1f}s")

        run_state.mark_done({'per_seed': all_results, 'ext': ext, 'bundle': bundle, 'config': config})
    except Exception as e:  # noqa: BLE001 -- surfaced to the UI, not swallowed
        run_state.log(f'ERROR: {e}')
        run_state.log(traceback.format_exc())
        run_state.mark_error(e)
