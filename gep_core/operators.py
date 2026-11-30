# coding=utf-8
"""
GEP primitive functions (protected arithmetic), the symbolic-function map used by
gep.simplify(), and the whole unit-aware mutation machinery. Every function here
takes its unit map / terminal pool / pset as explicit parameters rather than
closing over module globals.
"""
import copy as _copy
import math
import operator
import random

import sympy as sp
from geppy.core.symbol import RNCTerminal, EphemeralTerminal

from .units import DIMENSIONLESS, Unit, UnitResolver, unit_distance


def protected_div(x1, x2):
    if abs(x2) < 1e-6:
        return 1
    return x1 / x2


def Square_root(x15):
    if x15 <= 0:
        return 1
    else:
        return math.sqrt(x15)


# gep.simplify()'s default map only knows plain arithmetic + protected_div; it raises
# KeyError on any other function name. Map Square_root -> sp.sqrt (symbolic) so simplify()
# can walk sqrt nodes, and so the Unit Analyzer (which understands sp.sqrt) can resolve them.
GEP_SYMBOLIC_FUNCTION_MAP = {
    operator.add.__name__: operator.add,
    operator.sub.__name__: operator.sub,
    operator.mul.__name__: operator.mul,
    'protected_div': operator.truediv,
    'Square_root': sp.sqrt,
}


# =====================================================================================
# Unit-aware uniform point-mutation -- a drop-in replacement for gep.mutate_uniform.
# See the module docstring in the original script for full rationale; behavior is
# unchanged here, just relocated.
# =====================================================================================
def _kexpr_children_map(kexpr):
    """idx -> list of child indices, built the same level-order way geppy's
    ExpressionTree._from_kexpression does it."""
    children = {}
    i, j = 0, 1
    while i < len(kexpr):
        arity = kexpr[i].arity
        if arity:
            children[i] = list(range(j, j + arity))
            j += arity
        i += 1
    return children


def _subtree_str(kexpr, children, idx):
    """Reconstruct a sympy-parseable string for the subtree rooted at *idx*."""
    node = kexpr[idx]
    if node.arity == 0:
        return node.format()
    args = [_subtree_str(kexpr, children, k) for k in children[idx]]
    return node.format(*args)


def _sibling_unit(kexpr, children, parent, idx, unit_map_local):
    """If idx's parent is add/sub, resolve the *other* child's unit (graded, never raises
    -- worst case it just returns None and we fall back to the plain uniform draw)."""
    p = parent.get(idx)
    if p is None or kexpr[p].name not in ('add', 'sub'):
        return None
    sib_candidates = [k for k in children[p] if k != idx]
    if not sib_candidates:
        return None
    sib_idx = sib_candidates[0]
    try:
        sib_str = _subtree_str(kexpr, children, sib_idx).replace('^', '**')
        resolver = UnitResolver(unit_map_local)
        sib_unit, _cost = resolver.resolve_graded(sib_str)
        return sib_unit
    except Exception:
        return None


_INFIX_FORMAT = {
    'add': lambda a, b: f'({a} + {b})',
    'sub': lambda a, b: f'({a} - {b})',
    'mul': lambda a, b: f'({a} * {b})',
    'protected_div': lambda a, b: f'({a} / {b})',
    'Square_root': lambda a: f'sqrt({a})',
}


def _subtree_infix_str(kexpr, children, idx):
    """Like _subtree_str, but reconstructs real infix/standard math notation ('(a + b)',
    '(a * b)', 'sqrt(a)', ...) instead of raw function-call notation ('add(a, b)'). This
    matters here because sp.sympify('add(a, b)') does NOT parse into a sympy Add node -- it
    creates an opaque *undefined* applied function named 'add' that UnitResolver's walker
    can't see through (it only recognizes real Add/Mul/Pow/sqrt node types), so it would fail
    to resolve the unit of any sibling subtree deeper than a single bare terminal. Only used
    by the new whole-gene mutation-bias machinery below, which needs to resolve the actual
    unit of arbitrary (possibly deep) subtrees, not just bare terminals -- _subtree_str /
    _sibling_unit are left untouched so the original 'sibling' mutation mode's behavior is
    unchanged."""
    node = kexpr[idx]
    if node.arity == 0:
        return node.format()
    args = [_subtree_infix_str(kexpr, children, k) for k in children[idx]]
    fmt = _INFIX_FORMAT.get(node.name)
    if fmt is not None:
        return fmt(*args)
    return node.format(*args)  # defensive fallback; every function in this pset is covered above


def _resolve_unit_best_effort(expr_str, unit_map_local):
    """Resolve a sympy-parseable expression string's unit via resolve_graded, swallowing any
    failure (unknown symbol, internal add/sub mismatch, etc.) and returning None instead.
    Used whenever we need "whatever unit this already-evolved subtree currently happens to
    carry" purely as an input to steer mutation elsewhere -- we want a best-effort number to
    bias toward, not a hard failure, even if that subtree is itself not yet dimensionally
    clean."""
    try:
        resolver = UnitResolver(unit_map_local)
        unit, _cost = resolver.resolve_graded(expr_str.replace('^', '**'))
        return unit
    except Exception:
        return None


def _gene_to_str(gene):
    """Full sympy-parseable (infix) string for gene's expressed k-expression, rooted at
    index 0 -- same reconstruction _subtree_infix_str does for any subtree, just applied to
    the whole gene."""
    kexpr = gene.kexpression
    children = _kexpr_children_map(kexpr)
    return _subtree_infix_str(kexpr, children, 0)


def _gene_root_target_unit(individual, gene_idx, unit_map_local, target_unit, gene_linker):
    """The unit THIS gene's root node is supposed to resolve to, given how the chromosome's
    genes are combined (see PipelineConfig.gene_linker). For 'sum' linking (or a monogenic
    chromosome) every gene is an independent additive term, so each one must equal
    target_unit directly -- the same reasoning as the per-gene unit-penalty granularity
    option. For 'product' linking, units COMBINE multiplicatively across genes
    (chromosome_unit = gene_1_unit * gene_2_unit * ... ), so THIS gene's required unit is
    target_unit divided by whatever the OTHER genes currently (actually) resolve to --
    best-effort, since those other genes aren't being touched by this mutation call and may
    themselves not be unit-clean yet. Returns None (caller falls back to a plain/sibling-based
    draw) if target_unit or any other gene's unit can't be resolved."""
    if target_unit is None:
        return None
    target = target_unit if isinstance(target_unit, Unit) else UnitResolver._parse_unit_string(target_unit)
    if gene_linker != 'product' or len(individual) == 1:
        return target
    other_product = DIMENSIONLESS
    for g_idx, g in enumerate(individual):
        if g_idx == gene_idx:
            continue
        g_unit = _resolve_unit_best_effort(_gene_to_str(g), unit_map_local)
        if g_unit is None:
            return None
        other_product = other_product * g_unit
    return target / other_product


def _required_unit_at_locus(kexpr, children, parent, idx, unit_map_local, gene_root_target):
    """Unit back-propagation down the WHOLE gene, not just the immediate sibling: starting
    from gene_root_target (the unit idx's own gene is supposed to resolve to overall), walk
    DOWN the ancestor chain from the gene's root (index 0) to idx, inverting each operator
    along the way using the ACTUAL current unit of whichever sibling subtree isn't on that
    path. The result is the unit that would need to sit at idx for the WHOLE GENE to come out
    dimensionally correct -- not merely to match whatever single sibling idx happens to be
    paired under its immediate parent (the older, more local 'sibling' heuristic). This also
    naturally covers mul/protected_div/Square_root parents, which the sibling-only heuristic
    never looked at (it only ever fired under an add/sub parent).

    Returns None (caller falls back to a plain/sibling-based draw) if gene_root_target is
    None or any step along the path can't be resolved (e.g. an untouched sibling subtree
    references something unresolvable)."""
    if gene_root_target is None:
        return None
    path = [idx]
    while path[-1] != 0:
        path.append(parent[path[-1]])
    path.reverse()  # path[0] == gene root (0) ... path[-1] == idx

    required = gene_root_target
    for anc, nxt in zip(path[:-1], path[1:]):
        node = kexpr[anc]
        kids = children[anc]
        if node.name in ('add', 'sub'):
            continue  # every child of +/- must carry the SAME unit as the node itself
        if node.name == 'mul':
            other = [k for k in kids if k != nxt]
            if not other:
                return None
            other_unit = _resolve_unit_best_effort(_subtree_infix_str(kexpr, children, other[0]), unit_map_local)
            if other_unit is None:
                return None
            required = required / other_unit
            continue
        if node.name == 'protected_div':
            left_idx, right_idx = kids
            if nxt == left_idx:
                other_unit = _resolve_unit_best_effort(_subtree_infix_str(kexpr, children, right_idx), unit_map_local)
                if other_unit is None:
                    return None
                required = required * other_unit  # required(left) = required(node) * unit(right)
            else:
                other_unit = _resolve_unit_best_effort(_subtree_infix_str(kexpr, children, left_idx), unit_map_local)
                if other_unit is None:
                    return None
                required = other_unit / required  # required(right) = unit(left) / required(node)
            continue
        if node.name == 'Square_root':
            required = required ** 2  # required(child) = required(node)^2, since sqrt halves exponents
            continue
        return None  # unknown operator along the path -- bail out safely
    return required


def _terminal_unit(term, unit_map_local):
    """Best-effort unit of a terminal for biasing purposes. RNC (and any terminal not in
    unit_map) is treated as dimensionless, matching how the Unit Analyzer treats bare
    numeric literals everywhere else."""
    if isinstance(term, RNCTerminal):
        return DIMENSIONLESS
    unit_str = unit_map_local.get(term.name)
    if unit_str is None:
        return DIMENSIONLESS
    return UnitResolver._parse_unit_string(unit_str)


def _choose_terminal_plain(term_pool):
    """Exact reproduction of geppy's private _choose_terminal (uniform draw, with the
    ephemeral deep-copy/update-value special case)."""
    terminal = random.choice(term_pool)
    if isinstance(terminal, EphemeralTerminal):
        terminal = _copy.deepcopy(terminal)
        terminal.update_value()
    return terminal


def _choose_terminal_unit_aware(term_pool, unit_map_local, sib_unit, bias_strength):
    """Like _choose_terminal_plain, but when *sib_unit* is known, softly reweight the draw
    (within *term_pool*) toward terminals whose own unit matches it. Never fully excludes
    any terminal in the pool."""
    if sib_unit is None or bias_strength <= 0:
        return _choose_terminal_plain(term_pool)
    weights = [math.exp(-bias_strength * unit_distance(_terminal_unit(t, unit_map_local), sib_unit))
               for t in term_pool]
    total = sum(weights)
    if total <= 0:
        return _choose_terminal_plain(term_pool)
    r = random.random() * total
    upto = 0.0
    chosen = term_pool[-1]
    for t, w in zip(term_pool, weights):
        upto += w
        if upto >= r:
            chosen = t
            break
    if isinstance(chosen, EphemeralTerminal):
        chosen = _copy.deepcopy(chosen)
        chosen.update_value()
    return chosen


def _choose_function_plain(pset_local):
    return random.choice(pset_local.functions)


def _mutate_uniform_from_pool(individual, pset_local, unit_map_local, terminal_pool, ind_pb='2p',
                               bias_strength=0.0, mutation_scope='sibling', target_unit=None,
                               gene_linker='sum'):
    """Generic engine behind every mutate_uniform variant. Function-node mutation and the
    head's function-vs-terminal coin flip are always drawn from the FULL pset. Only TERMINAL
    replacement is restricted to *terminal_pool* (the full pset.terminals, or any subset of
    it). bias_strength > 0 additionally reweights that restricted draw
    toward unit-matching terminals within the pool; bias_strength == 0 is a plain uniform draw
    within the pool.

    *mutation_scope* picks WHAT that bias is computed against:
      'sibling' (default): the older, local heuristic -- only fires at add/sub-parented loci,
      biasing toward whatever unit the immediate OTHER child of that add/sub currently has.
      'whole_gene': biases toward the unit back-propagated from the gene's root all the way
      down to this locus (see _required_unit_at_locus) -- i.e. whatever unit this exact slot
      needs to carry for the WHOLE GENE to resolve to its target unit, given everything else
      in the gene as currently evolved. Fires at every locus whose root-to-here path is built
      entirely from add/sub/mul/protected_div/Square_root (the tool's whole primitive set), not
      just add/sub-parented ones, and reflects the gene's actual target rather than a
      possibly-already-wrong sibling."""
    if isinstance(ind_pb, str):
        assert ind_pb.endswith('p'), "ind_pb must end with 'p' if given in a string form"
        length = individual[0].head_length + individual[0].tail_length
        ind_pb = float(ind_pb.rstrip('p')) / (len(individual) * length)

    for gene_idx, gene in enumerate(individual):
        kexpr = gene.kexpression
        children = _kexpr_children_map(kexpr)
        parent = {c: p for p, kids in children.items() for c in kids}
        n_expressed = len(kexpr)

        if mutation_scope == 'whole_gene' and bias_strength > 0:
            gene_root_target = _gene_root_target_unit(individual, gene_idx, unit_map_local,
                                                        target_unit, gene_linker)
        else:
            gene_root_target = None

        def pick_terminal(locus):
            if bias_strength > 0 and locus < n_expressed:
                if mutation_scope == 'whole_gene':
                    req_unit = _required_unit_at_locus(kexpr, children, parent, locus, unit_map_local,
                                                        gene_root_target)
                    if req_unit is not None:
                        return _choose_terminal_unit_aware(terminal_pool, unit_map_local, req_unit, bias_strength)
                    return _choose_terminal_plain(terminal_pool)
                sib_unit = _sibling_unit(kexpr, children, parent, locus, unit_map_local)
                if sib_unit is not None:
                    return _choose_terminal_unit_aware(terminal_pool, unit_map_local, sib_unit, bias_strength)
            return _choose_terminal_plain(terminal_pool)

        for i in range(gene.head_length):
            if random.random() < ind_pb:
                if random.random() < 0.5:  # to a function
                    gene[i] = _choose_function_plain(pset_local)
                else:
                    gene[i] = pick_terminal(i)
        # tail: only ever changes to another terminal
        for i in range(gene.head_length, gene.head_length + gene.tail_length):
            if random.random() < ind_pb:
                gene[i] = pick_terminal(i)
    return individual,


def mutate_uniform_unit_aware(individual, pset_local, unit_map_local, ind_pb='2p', bias_strength=3.0,
                               mutation_scope='sibling', target_unit=None, gene_linker='sum'):
    """Drop-in replacement for gep.mutate_uniform. Draws terminal replacements from the FULL
    alphabet (pset_local.terminals, i.e. all raw input variables); see
    _mutate_uniform_from_pool for what *mutation_scope* controls."""
    return _mutate_uniform_from_pool(individual, pset_local, unit_map_local, pset_local.terminals,
                                      ind_pb=ind_pb, bias_strength=bias_strength,
                                      mutation_scope=mutation_scope, target_unit=target_unit,
                                      gene_linker=gene_linker)
