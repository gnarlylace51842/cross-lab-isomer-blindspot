"""
Metric robustness: recompute the floor gap + isomer census under an INDEPENDENT
similarity metric (modified cosine, matchms) and compare to entropy similarity.
Same clean subset, same grouping, same matched-condition logic -- only the
distance function changes. The headline gap should survive.
"""
import os
import pickle
import warnings
import numpy as np
import pandas as pd
from itertools import combinations
warnings.filterwarnings("ignore")

import ms_entropy as me
from matchms import Spectrum
from matchms.similarity import CosineGreedy

from dataset import load_analysis_records
from floors_and_gap import clean_subset

# Independent metric = cosine. All comparisons here are at EQUAL precursor mass
# (isomers/replicates share formula+adduct), so modified cosine (which only
# differs by allowing precursor-mass-shifted matches) reduces exactly to cosine.
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
TOL = 0.05
CAP = 4
_peaks = pickle.load(open(os.path.join(RESULTS, "peaks.pkl"), "rb"))
_prec = None
_spec_cache = {}
_mc = CosineGreedy(tolerance=TOL)


def _raw(rid):
    mz, it = _peaks[rid]
    return np.column_stack([mz.astype(np.float64), it.astype(np.float64)])


def dist_entropy(a, b):
    return 1.0 - float(me.calculate_entropy_similarity(
        _raw(a), _raw(b), ms2_tolerance_in_da=TOL, clean_spectra=True))


def _spec(rid):
    if rid in _spec_cache:
        return _spec_cache[rid]
    mz, it = _peaks[rid]
    mz = mz.astype(np.float64); it = it.astype(np.float64)
    o = np.argsort(mz); mz, it = mz[o], it[o]
    it = it / max(it.max(), 1e-9)
    keep = it >= 0.01                       # 1% noise removal (match entropy cleaning)
    mz, it = mz[keep], it[keep]
    s = Spectrum(mz=mz, intensities=it, metadata_harmonization=False)
    _spec_cache[rid] = s
    return s


def dist_mc(a, b):
    if _peaks[a][0].size == 0 or _peaks[b][0].size == 0:
        return 1.0
    sa, sb = _spec(a), _spec(b)
    if sa.peaks.mz.size == 0 or sb.peaks.mz.size == 0:
        return 1.0
    r = _mc.pair(sa, sb)
    return 1.0 - float(r["score"])


def per_compound_floors(df, dist):
    wl_med, xl_med = {}, {}
    for (skel, cond), g in df.groupby(["skeleton", "cond"]):
        by_lab = {l: sorted(gg["rid"].tolist())[:CAP] for l, gg in g.groupby("lab_n")}
        wl = [dist(a, b) for rids in by_lab.values() for a, b in combinations(rids, 2)]
        labs = sorted(by_lab)
        xl = [dist(a, b) for la, lb in combinations(labs, 2)
              for a in by_lab[la][:2] for b in by_lab[lb][:2]] if len(labs) >= 2 else []
        if wl:
            wl_med[(skel, cond)] = float(np.median(wl))
        if xl:
            xl_med[(skel, cond)] = float(np.median(xl))
    return wl_med, xl_med


def isomer_distances(df, dist):
    iso = []
    for (formula, cond), g in df.groupby(["neutral_formula", "cond"]):
        by = {s: sorted(gg["rid"].tolist())[:5] for s, gg in g.groupby("skeleton")}
        skels = sorted(by)
        if len(skels) < 2:
            continue
        for A, B in combinations(skels, 2):
            ds = [dist(a, b) for a in by[A] for b in by[B]]
            iso.append(float(np.median(ds)))
    return np.array(iso)


def run(df, dist, name):
    wl_med, xl_med = per_compound_floors(df, dist)
    both = [k for k in wl_med if k in xl_med]
    sl = np.array([wl_med[k] for k in both]); xl = np.array([xl_med[k] for k in both])
    from scipy.stats import wilcoxon
    _, p = wilcoxon(xl, sl)
    tau_sl = float(np.median(list(wl_med.values())))
    tau_xl = float(np.median(list(xl_med.values())))
    iso = isomer_distances(df, dist)
    within = float(np.mean(iso <= tau_sl))
    cross = float(np.mean(iso <= tau_xl))
    gap = float(np.mean((iso > tau_sl) & (iso <= tau_xl)))
    print(f"\n=== {name} ===")
    print(f"  paired floor: same-lab={np.median(sl):.3f}  cross-lab={np.median(xl):.3f}  "
          f"looser {100*np.mean(xl>sl):.0f}%  p={p:.1e}  (n={len(both)})")
    print(f"  thresholds:   tau_SL={tau_sl:.3f}  tau_XL={tau_xl:.3f}")
    print(f"  census ({len(iso)} pairs): within-lab {within:.1%}  cross-lab {cross:.1%}  "
          f"GAP {gap:.1%}  ratio {cross/max(within,1e-9):.1f}x")
    return dict(metric=name, samelab=np.median(sl), crosslab=np.median(xl),
                within=within, cross=cross, gap=gap, ratio=cross/max(within, 1e-9))


def main():
    global _prec
    rec = load_analysis_records()
    _prec = dict(zip(rec["rid"], pd.to_numeric(rec["precursor_mz"], errors="coerce")))
    df = clean_subset()
    print(f"clean subset: {len(df)} spectra, {df['skeleton'].nunique()} compounds")
    rows = [run(df, dist_entropy, "entropy similarity"),
            run(df, dist_mc, "modified cosine")]
    print("\n\n== ROBUSTNESS SUMMARY ==")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
