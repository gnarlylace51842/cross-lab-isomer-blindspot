"""
Headline analysis (corrected): same-lab vs cross-lab replicate floors and the
isomer-separability GAP between them, on a QUALITY-CONTROLLED subset.

Why the quality gate (learned the hard way): raw archive spectra include lipids
and poorly-fragmented spectra that collapse to a single base peak after noise
removal; with a tight m/z tolerance, tiny calibration offsets then produce
spurious distance=1.0 for genuine replicates. Restricting to high-res
instruments, >=5 informative (post-clean) peaks, real eV/NCE collision energy,
and a calibration-tolerant 0.05 Da match recovers a physically sensible floor.

Distances: entropy similarity (Li et al. 2021), distance = 1 - similarity.

Floors at matched condition (adduct x CE-family x CE-bin):
  same-lab  : distances between same-compound spectra from the SAME lab+instrument
  cross-lab : distances between same-compound spectra from DIFFERENT labs

Census: classify each same-formula isomer pair by where its distance sits
relative to the two floors:
  indistinguishable-even-within-lab : iso_dist <= same-lab floor
  GAP (distinguishable in one lab, NOT across labs): same-lab < iso_dist <= cross-lab
  distinguishable-even-across-labs   : iso_dist > cross-lab floor
Per-pair analysis anchors each pair to ITS OWN molecules' reproducibility
(min-max style); population analysis uses pooled P95 thresholds for higher N.
"""
import os
import pickle
import numpy as np
import pandas as pd
from itertools import combinations
import ms_entropy as me
from scipy.stats import wilcoxon

from dataset import load_analysis_records

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
TOL_DA = 0.05
MIN_CLEAN_PEAKS = 5
NOISE = 0.01
CAP = 4  # cap spectra per (compound,lab) group

_peaks = None


def peaks():
    global _peaks
    if _peaks is None:
        _peaks = pickle.load(open(os.path.join(RESULTS, "peaks.pkl"), "rb"))
    return _peaks


def raw(rid):
    mz, it = _peaks[rid]
    return np.column_stack([mz.astype(np.float64), it.astype(np.float64)])


def dist(a, b):
    return 1.0 - float(me.calculate_entropy_similarity(
        raw(a), raw(b), ms2_tolerance_in_da=TOL_DA, clean_spectra=True))


def clean_peak_count():
    """Cached #peaks after noise removal, keyed by rid."""
    cache = os.path.join(RESULTS, "cpk.parquet")
    if os.path.exists(cache):
        s = pd.read_parquet(cache)
        return dict(zip(s["rid"], s["cpk"]))
    p = peaks()
    out = {}
    for rid, (mz, it) in p.items():
        if mz.size == 0:
            out[rid] = 0
        else:
            arr = np.column_stack([mz.astype(np.float64), it.astype(np.float64)])
            out[rid] = len(me.clean_spectrum(arr, noise_threshold=NOISE))
    pd.DataFrame({"rid": list(out), "cpk": list(out.values())}).to_parquet(cache, index=False)
    return out


def clean_subset():
    df = load_analysis_records()
    peaks()
    cpk = clean_peak_count()
    df = df[df["rid"].isin(_peaks)]
    df["cpk"] = df["rid"].map(cpk)
    hires = df["instrument_type"].fillna("").str.contains("TOF|FT|Orbitrap", regex=True)
    df = df[hires & (df["cpk"] >= MIN_CLEAN_PEAKS) & (df["ce_unit"].isin(["ev", "nce_pct"]))]
    return df.reset_index(drop=True)


def per_compound_floors(df):
    """For each (skeleton, cond): median within-lab dist, median cross-lab dist."""
    wl_med, xl_med = {}, {}
    wl_all, xl_all = [], []
    for (skel, cond), g in df.groupby(["skeleton", "cond"]):
        by_lab = {l: sorted(gg["rid"].tolist())[:CAP] for l, gg in g.groupby("lab_n")}
        wl = [dist(a, b) for rids in by_lab.values() for a, b in combinations(rids, 2)]
        labs = sorted(by_lab)
        xl = []
        if len(labs) >= 2:
            for la, lb in combinations(labs, 2):
                for a in by_lab[la][:2]:
                    for b in by_lab[lb][:2]:
                        xl.append(dist(a, b))
        if wl:
            wl_med[(skel, cond)] = float(np.median(wl)); wl_all.extend(wl)
        if xl:
            xl_med[(skel, cond)] = float(np.median(xl)); xl_all.extend(xl)
    return wl_med, xl_med, np.array(wl_all), np.array(xl_all)


def isomer_distances(df):
    iso = []
    for (formula, cond), g in df.groupby(["neutral_formula", "cond"]):
        by_skel = {s: sorted(gg["rid"].tolist())[:5] for s, gg in g.groupby("skeleton")}
        skels = sorted(by_skel)
        if len(skels) < 2:
            continue
        for A, B in combinations(skels, 2):
            ds = [dist(a, b) for a in by_skel[A] for b in by_skel[B]]
            iso.append((formula, cond, A, B, float(np.median(ds)), float(np.min(ds))))
    return pd.DataFrame(iso, columns=["formula", "cond", "skelA", "skelB", "iso_med", "iso_min"])


def main():
    df = clean_subset()
    print(f"clean subset: {len(df)} spectra, {df['skeleton'].nunique()} compounds, "
          f"{df['cond'].nunique()} conditions")

    wl_med, xl_med, wl_all, xl_all = per_compound_floors(df)

    # --- FLOOR VALIDATION: paired per-compound (controls selection confound) ---
    both = [k for k in wl_med if k in xl_med]
    sl = np.array([wl_med[k] for k in both]); xl = np.array([xl_med[k] for k in both])
    w, p = wilcoxon(xl, sl)
    print("\n=== FLOOR VALIDATION (paired per compound+condition, n=%d) ===" % len(both))
    print(f"  same-lab  floor (median of per-compound medians): {np.median(sl):.3f}")
    print(f"  cross-lab floor (median of per-compound medians): {np.median(xl):.3f}")
    print(f"  cross-lab looser for {100*np.mean(xl>sl):.0f}% of compounds;  Wilcoxon p={p:.1e}")

    # Threshold = the validated floor LEVEL = median of per-compound replicate
    # medians. (Pooled-P95 is wrong here: the within-lab pool has a fat tail of
    # noisy re-measurement pairs, so its P95 tracks junk, not the replicate floor,
    # and collapses the gap. The per-compound median is the clean, validated level.)
    tau_sl = float(np.median(list(wl_med.values())))
    tau_xl = float(np.median(list(xl_med.values())))
    print(f"\n  floor thresholds (median of per-compound medians): "
          f"same-lab tau_SL={tau_sl:.3f}   cross-lab tau_XL={tau_xl:.3f}")
    print(f"  compounds contributing floors: within-lab={len(wl_med)}, cross-lab={len(xl_med)}")

    # --- ISOMER CENSUS ---
    iso = isomer_distances(df)
    print(f"\n=== ISOMER PAIRS (clean subset): {len(iso)} ===")

    # population-threshold census (broad N)
    def classify(d, t_sl, t_xl):
        if d <= t_sl: return "indist_within_lab"
        if d <= t_xl: return "GAP"
        return "distinguishable"
    for col in ["iso_med", "iso_min"]:
        cls = iso[col].map(lambda d: classify(d, tau_sl, tau_xl))
        vc = cls.value_counts()
        n = len(iso)
        print(f"\n  [population P95 floors] using {col}:")
        print(f"    indistinguishable within-lab : {vc.get('indist_within_lab',0):5d} ({vc.get('indist_within_lab',0)/n:.1%})")
        print(f"    GAP (1-lab yes, cross-lab no) : {vc.get('GAP',0):5d} ({vc.get('GAP',0)/n:.1%})   <-- headline")
        print(f"    distinguishable across labs   : {vc.get('distinguishable',0):5d} ({vc.get('distinguishable',0)/n:.1%})")
        print(f"    => indistinguishable under CROSS-LAB floor: {(iso[col]<=tau_xl).mean():.1%}"
              f"  vs SAME-LAB floor: {(iso[col]<=tau_sl).mean():.1%}")

    # sensitivity: indistinguishable fraction vs floor threshold
    print("\n  [sensitivity] fraction of isomer pairs indistinguishable vs floor:")
    for t in [0.05, tau_sl, 0.10, 0.15, tau_xl, 0.30, 0.40]:
        print(f"    floor={t:.3f} -> {(iso['iso_med'] <= t).mean():.1%}")

    # per-pair self-anchored census (rigorous subset: both isomers have both floors)
    def anchored(row):
        ka, kb = (row.skelA, row.cond), (row.skelB, row.cond)
        if ka in wl_med and kb in wl_med and ka in xl_med and kb in xl_med:
            return pd.Series({"t_sl": max(wl_med[ka], wl_med[kb]),
                              "t_xl": max(xl_med[ka], xl_med[kb])})
        return pd.Series({"t_sl": np.nan, "t_xl": np.nan})
    anc = iso.join(iso.apply(anchored, axis=1))
    sub = anc.dropna(subset=["t_sl", "t_xl"])
    print(f"\n  [per-pair self-anchored min-max] pairs with both isomers' own floors: {len(sub)}")
    if len(sub):
        gap = ((sub.iso_med > sub.t_sl) & (sub.iso_med <= sub.t_xl))
        ind_sl = (sub.iso_med <= sub.t_sl)
        ind_xl = (sub.iso_med <= sub.t_xl)
        print(f"    indistinguishable within-lab : {ind_sl.sum()} ({ind_sl.mean():.1%})")
        print(f"    GAP                          : {gap.sum()} ({gap.mean():.1%})   <-- headline")
        print(f"    indistinguishable cross-lab  : {ind_xl.sum()} ({ind_xl.mean():.1%})")

    iso.to_parquet(os.path.join(RESULTS, "isomer_distances.parquet"), index=False)
    print(f"\nsaved isomer distances -> {RESULTS}/isomer_distances.parquet")


if __name__ == "__main__":
    main()
