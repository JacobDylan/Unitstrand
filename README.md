# Unitstrand

<p align="center"><img src="assets/logo_unitstrand.png" alt="Unitstrand" width="460"></p>

**Unit-aware symbolic regression: evolve closed-form equations whose
physical units actually work out.**

## The idea in one sentence

Unitstrand uses Gene Expression Programming (GEP) to evolve readable
equations `Y = f(x1, ..., xn)` for your data, and because you give every
column a unit (`m`, `N/m^2`, `kg*m/s^2`, `1` for dimensionless, ...), it can
check every candidate equation's units and steer the search toward
equations that are dimensionally consistent with the response.

```
inputs:    bw [m], d [m], fc [N/m^2], pw [1], ...        response: Vu [N]

unit-true: Vu ≈ c · fc · bw · d · g(pw, d/ag, ...)         [N/m^2 · m · m] = [N]   ✓
unit-free: Vu ≈ c · fc + bw · d                            [N/m^2] + [m^2]         ✗
```

Plain symbolic regression only scores how well an equation fits, so it
happily returns equations that add a stress to an area. Such an equation
may fit the training data, but it can't be checked against physics or
trusted to extrapolate. Unitstrand propagates units through every
candidate and makes dimensional consistency part of what the search
optimizes.

## How the unit side works

A built-in dimensional-analysis engine (`gep_core/units.py`) walks each
candidate equation and propagates units through `+`, `-`, `*`, `/` and
`sqrt`. Adding or subtracting mismatched units doesn't crash the walk; it
adds a graded mismatch cost, so an equation that is "nearly right" scores
better than one that is badly wrong. Unit consistency is then enforced in
two independent ways, both set in sidebar section 5:

1. **Unit-aware mutation (soft steering, while evolving).** When point
   mutation replaces a terminal, the draw is reweighted toward terminals
   with the right unit (`weight = exp(-strength · unit_distance)`), so the
   search keeps producing unit-sensible candidates instead of relying on
   selection alone. You choose what "the right unit" means:
   - **Sibling (local)**: match the unit of the other operand of the
     `+`/`-` directly above the mutated position. Cheap, but it only fires
     under `+`/`-`, and it trusts that the neighbor is already correct.
   - **Whole gene (back-propagated)**: work out, from the gene's root down
     to the mutated position, which unit has to sit there for the *whole
     gene* to resolve to the response unit. `+`/`-` pass the requirement
     through; `*` and `/` divide or multiply by the actual unit of the
     other operand; `sqrt` squares it. This covers every operator, and with
     product-linked genes it also accounts for what the other genes
     currently resolve to.
2. **Unit-constraint schedule (penalty, then hard filter, per round).** In
   rounds that require units, fitness is `MAE · (1 + w · (penalty − 1))`,
   where `penalty` is 1.0 for an exactly unit-correct equation and grows as
   its derived unit drifts from the response unit, and `w` ramps from 0 to
   1 over the first 30% of generations so early exploration isn't choked
   off. When the round ends, only candidates whose penalty is exactly 1.0
   (within the unit tolerance) are eligible to win. Choose which rounds
   this applies to: only round 1 (default), all rounds, none (an
   unconstrained baseline), or a custom list.

   The penalty can be scored on the **whole chromosome** (default: all
   genes combined into one expression, one unit check) or **per gene**
   (each sum-linked gene checked against the response unit on its own,
   then averaged), which gives a more granular signal about which gene is
   wrong.

## How the search works

The search is a residual-boosting ("mass extinction") loop:

- **Round 1** evolves a population from scratch against the response.
- Each **later round** starts a fresh population against whatever the
  current ensemble still gets wrong (the residual), and either adds a new
  term to the ensemble (default) or fine-tunes the most recently accepted
  term in place. Round 1 can use a longer gene head than later rounds.
- Each round's budget is split into **partitioned populations** that
  evolve independently; their hall-of-fame and final populations are
  pooled and the single best candidate is picked by the equal-weighted
  average of training and validation MAE (or R²).
- A round's winner is scaled by a least-squares coefficient and is only
  kept if it improves the equal-weighted train + validation R² by more than
  a set minimum. Otherwise the search stops. The test split is used only
  for the final report, never for selection.

Chromosomes can have several genes, linked by **addition** (every gene is
an additive term, so every gene must carry the response unit) or
**multiplication** (genes multiply, so their units combine, e.g. a length
gene times an area gene gives a volume). The dimensional-analysis engine
handles both.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

or just run `./run_app.sh` (Linux/macOS) / double-click `run_app.bat`
(Windows) after installing the requirements once.

Then, in the sidebar:

1. **Dataset**: pick the bundled synthetic beam example (its columns and
   units are filled in for you), or upload your own `.csv`/`.xlsx`/`.xls`
   file.
2. **Response & feature variables**: pick the response column and the
   feature columns. Column names that aren't valid Python identifiers are
   mapped to safe names automatically.
3. **Units & split**: type a unit for every feature and for the response
   (validated as you type), pick a scaling method per feature (or apply one
   to all), and set the train / validation / test split and the seed.
4. **Build dataset**: cleans, splits and scales the data.
5. **Unit-constraint method**: unit-aware mutation on/off, its bias
   strength and what it targets, the unit-constraint schedule, the unit
   tolerance, and the unit-penalty granularity.
6. **GEP hyperparameters**: boosting rounds, population size, generations,
   partitioned populations, the minimum R² improvement to keep a term and
   the round-winner metric. An **Advanced** section has head lengths, gene
   count and linking operator, round behavior, random-constant range,
   tournament size, elitism, and every mutation and crossover probability.
7. **Run**: runs in the background with live progress and a log.

## Built-in demo dataset

`examples/synthetic_beam_shear_SI.xlsx` (600 rows) is **entirely
synthetic**, generated by `make_synthetic_beams.py`. No experimental
records are included or resampled.

| Column | Meaning | Unit |
|---|---|---|
| `bw`, `b` | web width and flange/overall width | `m` |
| `h`, `d` | total and effective depth | `m` |
| `a_d` | shear span-to-depth ratio | `1` |
| `pw` | longitudinal reinforcement ratio (%) | `1` |
| `fc` | concrete compressive strength | `N/m^2` |
| `ag` | maximum aggregate size | `m` |
| `fy` | reinforcement yield strength | `N/m^2` |
| `Vu` | shear capacity, the response | `N` |

`Vu` is generated by

```
Vu = 0.031 * fc * bw * d
     * sqrt((1 + 300/(25*19)) / (1 + d/(25*ag)))   # size effect
     * (pw/1.5)**0.3                               # reinforcement
     * (2.5/a_d)**0.33                             # beam action
     * eps,       ln(eps) ~ N(0, 0.12**2)
```

The sampling ranges and the dimensionless factors are the same as the
slender-beam demo data in [2M2P](https://github.com/JacobDylan/2M2P),
[OpenFormula](https://github.com/JacobDylan/OpenFormula) and
[ChiralCode](https://github.com/JacobDylan/ChiralCode), with one deliberate
difference. Those tools use the ACI 318 form `0.17*sqrt(fc)*bw*d`, which
is not dimensionally homogeneous: it only gives a force when `fc` is in MPa
and the lengths are in mm. Here the strength term is linear in `fc`
(`0.031*fc` is roughly `0.17*sqrt(fc)` at 30 MPa), so the generating model
is dimensionally homogeneous in SI and a unit-true answer exists. Every
other factor is a ratio of like quantities.

Two features are there to test the unit side. `fy` has no effect on `Vu`,
and it has the same unit as `fc`, so units alone can't tell the two apart;
the data has to. The size-effect factor depends on `d/ag`, a ratio of two
lengths, which a unit-aware search can use freely because it is
dimensionless.

Regenerate or resize the file with
`python make_synthetic_beams.py --n 1000 --seed 7`.

## What you get out of it

- A summary table with train, validation and test R², and test MAE and
  RMSE, downloadable as CSV.
- The accepted terms of the ensemble, each with its coefficient, its
  derived unit and its unit penalty, downloadable as a text report.
- True-vs-predicted plots for the training, validation and test splits.

## Files

- `app.py`: the Streamlit UI.
- `gep_core/units.py`: the dimensional-analysis engine and the unit
  penalty.
- `gep_core/operators.py`: the GEP primitives and unit-aware mutation
  (sibling and whole-gene).
- `gep_core/pipeline.py`: every setting (`PipelineConfig`, with its
  default and what it does), the toolbox, the unit-constraint schedule and
  the residual-boosting loop.
- `gep_core/data_prep.py`: reading, cleaning, splitting and scaling.
- `examples/`: the synthetic demo dataset and the preset that fills in
  its columns and units.
- `make_synthetic_beams.py`: the script that generates the demo dataset.

## Practical notes

- **Runs entirely on your own machine.** Nothing is uploaded anywhere.
- **Runtime depends on your settings.** Each partitioned population gets
  `population size / partitioned populations` individuals and runs for the
  full number of generations, and every extra boosting round repeats the
  whole budget. Lower the generations or the partitioned populations for a
  quick first look.
- **Scaling.** Features can be mean-ratio scaled (the default), min-max
  scaled, log transformed or left raw. The response is always mean-ratio
  scaled, because the boosting and unit checks need a pure scale factor
  with no offset. Choosing **Log** for a feature forces its unit to `1`,
  since `ln(x)` of a dimensional quantity has no meaningful unit.

## Caveats

- Unit strings are not reduced to SI base units: `N` and `kg*m/s^2` are
  treated as different units. Type every column in the same family of
  units so they can cancel.
- The operator set is `+`, `-`, `*`, `/` (protected against division by
  zero) and `sqrt`. Numeric constants are dimensionless, so an equation
  can't hide a unit inside a constant.
- With a unit constraint on, a round with no exactly unit-correct
  candidate stops the search. Raise the population, generations or bias
  strength, or relax the schedule, if that happens on round 1.
- Unit-aware mutation's whole-gene mode does more symbolic work per
  mutation than sibling mode. It has only been compared against sibling
  mode in a handful of runs, so treat it as an option to try rather than a
  proven improvement.
