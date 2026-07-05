"""
Cluster-bootstrap 95% confidence intervals for the separability census.

Resamples DISTINCT isomer pairs (not pair-condition observations), so repeated
measurements of one pair at several matched conditions are not treated as
independent. Reproduces the confidence intervals reported in the manuscript.
"""
import os
import numpy as np
import pandas as pd

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
SL, XL = 0.109, 0.252   # same-lab / cross-lab floor levels (see floors_and_gap.py)
B = 2000
SEED = 42


def cluster_ci(groups, thr, rng):
    idx = np.arange(len(groups))
    pts = np.empty(B)
    for b in range(B):
        samp = rng.choice(idx, size=len(groups), replace=True)
        vals = np.concatenate([groups[i] for i in samp])
        pts[b] = np.mean(vals <= thr)
    return np.percentile(pts, [2.5, 97.5]) * 100


def main():
    iso = pd.read_parquet(os.path.join(RESULTS, "isomer_census_tagged.parquet"))
    iso["pair"] = iso.formula + "|" + iso.skelA + "|" + iso.skelB
    rng = np.random.default_rng(SEED)
    rows = []
    scopes = [("all clean pairs", np.ones(len(iso), bool)),
              ("≥ 1 drug", (iso.A_drug | iso.B_drug).values),
              ("both drugs", (iso.A_drug & iso.B_drug).values)]
    for name, mask in scopes:
        sub = iso[mask]
        groups = [g["iso_med"].values for _, g in sub.groupby("pair")]
        sl_ci = cluster_ci(groups, SL, rng)
        xl_ci = cluster_ci(groups, XL, rng)
        rows.append(dict(scope=name, pairs=sub.pair.nunique(),
                         same_lab=round((sub.iso_med <= SL).mean()*100, 1),
                         same_lab_ci=f"[{sl_ci[0]:.1f}, {sl_ci[1]:.1f}]",
                         cross_lab=round((sub.iso_med <= XL).mean()*100, 1),
                         cross_lab_ci=f"[{xl_ci[0]:.1f}, {xl_ci[1]:.1f}]"))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(os.path.join(RESULTS, "census_ci.csv"), index=False)


if __name__ == "__main__":
    main()
