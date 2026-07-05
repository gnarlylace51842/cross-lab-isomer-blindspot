"""
Feasibility gate for the CROSS-LAB vs SAME-LAB floor-GAP framing.

The gap needs BOTH replicate distributions to be empirically buildable at matched
condition (adduct x CE-family x CE-bin):
  - CROSS-LAB replicate pairs: same compound, DIFFERENT lab.
  - SAME-LAB   replicate pairs: same compound, SAME lab (+ same instrument type),
                                >=2 genuinely different spectra (distinct splash).
If same-lab replicates are too rare (archives often deposit 1 spectrum per
compound/lab/condition), the same-lab floor cannot be measured here.

Counts RECORD PAIRS available (not distances yet -- no peaks loaded).
"""
import os
import pandas as pd
from itertools import combinations
from collections import Counter

REC = os.path.join(os.path.dirname(__file__), "..", "results", "records.parquet")
CE_W = {"ev": 5.0, "nce_pct": 5.0, "volt": 5.0, "arbitrary": 5.0}


def load():
    df = pd.read_parquet(REC)
    df = df[df["ok"] & df["skeleton"].notna() & df["neutral_formula"].notna()]
    df = df[df["ms_level"].fillna("").str.contains("MS2")]
    df = df[df["adduct"].notna()]
    df["lab_n"] = df["lab"].str.strip().str.lower()
    df = df[df["lab_n"].notna()]
    df = df.sort_values("source").drop_duplicates("splash", keep="first")
    # matched-condition stratum
    def ceb(f, v):
        if f not in CE_W or pd.isna(v):
            return None
        w = CE_W[f]
        return f"{f}:{round(v/w)*w:g}"
    df["ceb"] = [ceb(f, v) for f, v in zip(df["ce_unit"], df["ce_val"])]
    df = df[df["ceb"].notna()]
    df["cond"] = df["adduct"].astype(str) + "|" + df["ceb"].astype(str)
    return df


def main():
    df = load()
    print(f"usable MS2 records (deduped): {len(df)}")

    samelab_pairs = 0            # same compound, same lab, same instrument-type, same cond
    samelab_compounds = set()    # compounds with >=1 same-lab replicate pair
    crosslab_pairs = 0
    crosslab_compounds = set()
    inst_agnostic_samelab = 0    # same lab, ignoring instrument-type

    # group by (compound, condition)
    for (skel, cond), g in df.groupby(["skeleton", "cond"]):
        if len(g) < 2:
            continue
        # cross-lab: pairs of records from different labs
        labs = g["lab_n"].values
        n = len(g)
        # count cross-lab record pairs
        lab_counts = Counter(labs)
        total_pairs = n * (n - 1) // 2
        same_lab_any = sum(c * (c - 1) // 2 for c in lab_counts.values())
        cl = total_pairs - same_lab_any
        if cl > 0:
            crosslab_pairs += cl
            crosslab_compounds.add(skel)
        # same-lab WITH same instrument type
        for (lab, inst), gg in g.groupby(["lab_n", "instrument_type"], dropna=False):
            k = len(gg)
            if k >= 2:
                samelab_pairs += k * (k - 1) // 2
                samelab_compounds.add(skel)
        # same-lab ignoring instrument type
        inst_agnostic_samelab += same_lab_any

    print("\n--- replicate pair availability at matched condition ---")
    print(f"  CROSS-LAB replicate pairs                 {crosslab_pairs:>7}   (compounds: {len(crosslab_compounds)})")
    print(f"  SAME-LAB replicate pairs (same instr-type){samelab_pairs:>7}   (compounds: {len(samelab_compounds)})")
    print(f"  SAME-LAB replicate pairs (any instr-type) {inst_agnostic_samelab:>7}")

    # how many compounds have BOTH same-lab and cross-lab replicates (needed for
    # a per-pair, per-compound min-max gap analysis)
    both = samelab_compounds & crosslab_compounds
    print(f"  compounds with BOTH same-lab & cross-lab   {len(both)}")

    # isomer pairs: same formula, distinct skeleton, both present at same condition,
    # and how many have the replicate coverage needed for each floor
    iso_any = set()
    iso_pooled_ok = set()      # both isomers just need a spectrum (pooled floor) -> any pair
    iso_percompound_cl = set()  # both isomers have cross-lab replicates
    iso_percompound_sl = set()  # both isomers have same-lab replicates
    for (formula, cond), g in df.groupby(["neutral_formula", "cond"]):
        skels = g["skeleton"].unique()
        if len(skels) < 2:
            continue
        for a, b in combinations(sorted(skels), 2):
            iso_any.add((formula, a, b))
            if a in crosslab_compounds and b in crosslab_compounds:
                iso_percompound_cl.add((formula, a, b))
            if a in samelab_compounds and b in samelab_compounds:
                iso_percompound_sl.add((formula, a, b))

    print("\n--- isomer-pair analyzability ---")
    print(f"  isomer pairs present at a matched condition            {len(iso_any)}")
    print(f"  ... with cross-lab replicates on BOTH isomers          {len(iso_percompound_cl)}")
    print(f"  ... with same-lab  replicates on BOTH isomers          {len(iso_percompound_sl)}")
    print(f"  ... with BOTH floor types on both isomers (per-pair gap){len(iso_percompound_cl & iso_percompound_sl)}")

    print("\n--- DESIGN READ ---")
    print("  POOLED-floor gap (global same-lab vs cross-lab thresholds on ALL isomer")
    print(f"    pairs) is feasible if both pools are large: cross-lab={crosslab_pairs}, same-lab={samelab_pairs}.")
    print(f"  PER-PAIR min-max gap needs the {len(iso_percompound_cl & iso_percompound_sl)} pairs above.")


if __name__ == "__main__":
    main()
