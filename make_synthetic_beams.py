"""
Generate Unitstrand's bundled synthetic demo dataset:

    examples/synthetic_beam_shear_SI.xlsx      600 slender RC beams, SI units

Every value is artificial. The inputs are drawn at random from typical
engineering ranges for slender reinforced concrete beams without shear
reinforcement (no experimental records are copied or resampled), and the
shear capacity Vu is computed from the closed-form model below plus random
scatter.

The sampling ranges and the dimensionless factors (size effect,
reinforcement, shear span) are the same as the slender-beam demo data in
2M2P, OpenFormula and ChiralCode. The one deliberate difference is the
strength term. Those tools use the ACI 318 form 0.17*sqrt(fc)*bw*d, which is
not dimensionally homogeneous: it only gives a force when fc is in MPa and
the lengths are in mm. Unitstrand's whole job is finding equations whose
units work out, so here the strength term is linear in fc (0.031*fc is
roughly 0.17*sqrt(fc) at fc = 30 MPa), which makes the generating model
dimensionally homogeneous in SI:

    [fc * bw * d] = N/m^2 * m * m = N

Every other factor is a ratio of like quantities, so it is dimensionless.
A unit-true equation therefore exists, and the search can be checked
against it.

Columns (units), as typed into the app's unit table:
    bw     web width (m)
    b      flange / overall width (m), equal to bw for rectangular beams
    h      total depth (m)
    d      effective depth (m)
    a_d    shear span-to-depth ratio (1)
    pw     longitudinal reinforcement ratio, in percent (1)
    fc     concrete compressive strength (N/m^2)
    ag     maximum aggregate size (m)
    fy     longitudinal reinforcement yield strength (N/m^2); has no effect
           on Vu, so it is an uninformative feature. It also has the same
           unit as fc, so units alone cannot tell the two apart: the data
           has to.
    Vu     shear capacity (N), the response (last column)

Model:
    Vu = 0.031 * fc * bw * d
         * sqrt((1 + 300/(25*19)) / (1 + d/(25*ag)))   size effect
         * (pw / 1.5) ** 0.3                           reinforcement
         * (2.5 / a_d) ** 0.33                         beam action
         * eps,          ln(eps) ~ N(0, 0.12^2)

Usage:
    python make_synthetic_beams.py                   # writes the default file
    python make_synthetic_beams.py --n 1000 --seed 7
"""
import argparse
import os

import numpy as np
import pandas as pd

COLUMNS = ["bw", "b", "h", "d", "a_d", "pw", "fc", "ag", "fy", "Vu"]
HERE = os.path.dirname(os.path.abspath(__file__))


def make_slender(n=600, seed=2026):
    rng = np.random.default_rng(seed)

    # Same sampling as the sibling tools' slender-beam generator, in mm / MPa ...
    d_mm = np.clip(rng.lognormal(np.log(330), 0.45, n), 130, 1100).round()
    h_mm = (d_mm * rng.uniform(1.08, 1.22, n)).round()
    bw_mm = rng.choice([100, 125, 150, 160, 180, 200, 250, 300, 400, 500],
                       size=n, p=[.05, .08, .25, .12, .08, .2, .08, .07, .04, .03]).astype(float)
    flanged = rng.random(n) < 0.06
    b_mm = np.where(flanged, (bw_mm * rng.uniform(1.3, 3.0, n)).round(), bw_mm)
    a_d = rng.uniform(2.5, 6.0, n).round(2)
    pw = np.clip(rng.lognormal(np.log(1.8), 0.5, n), 0.3, 6.0).round(2)
    fc_mpa = np.clip(rng.lognormal(np.log(30), 0.35, n), 15, 100).round(1)
    ag_mm = rng.choice([10, 13, 16, 19, 20, 25, 32], size=n,
                       p=[.08, .1, .17, .3, .15, .15, .05]).astype(float)
    fy_mpa = (rng.normal(460, 45, n) / 5).round() * 5

    # ... then converted to SI before computing the response.
    bw, b, h, d, ag = bw_mm / 1000, b_mm / 1000, h_mm / 1000, d_mm / 1000, ag_mm / 1000
    fc, fy = fc_mpa * 1e6, fy_mpa * 1e6

    k_size = np.sqrt((1 + 300 / (25 * 19)) / (1 + d / (25 * ag)))
    k_rho = (pw / 1.5) ** 0.3
    k_span = (2.5 / a_d) ** 0.33
    eps = rng.lognormal(0.0, 0.12, n)
    vu = 0.031 * fc * bw * d * k_size * k_rho * k_span * eps

    df = pd.DataFrame({"bw": bw, "b": b, "h": h, "d": d, "a_d": a_d, "pw": pw,
                       "fc": fc, "ag": ag, "fy": fy, "Vu": vu.round(0)})
    return df[COLUMNS]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=600, help="number of synthetic beams")
    ap.add_argument("--seed", type=int, default=2026, help="random seed")
    ap.add_argument("--out", default=os.path.join(HERE, "examples", "synthetic_beam_shear_SI.xlsx"),
                    help="output .xlsx path")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df = make_slender(args.n, args.seed)
    df.to_excel(args.out, index=False)
    print(f"Wrote {len(df)} synthetic beams to {args.out}")


if __name__ == "__main__":
    main()
