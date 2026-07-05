"""
Week-1 coverage COUNT probe (go/no-go).

For each chemotype class, and for the broad drug-like baseline, count at MATCHED
condition (adduct x CE-unit-family x CE-bin):
  (a) cross-lab replicate coverage  -> the empirical noise floor is measurable
  (b) same-formula, distinct-skeleton isomer pairs -> the thing being separated
  (c) the ANALYZABLE unit: same-formula isomer pairs where BOTH members also
      have >=2 cross-lab replicates (so each isomer's distance can be benchmarked
      against its own reproducibility floor).

Nothing here computes a spectral distance -- this is purely counting records.
"""
import os
import sys
import pandas as pd
from itertools import combinations
from collections import defaultdict

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)

REC = os.path.join(os.path.dirname(__file__), "..", "results", "records.parquet")

CE_BIN = {"ev": 5.0, "nce_pct": 5.0, "volt": 5.0, "arbitrary": 5.0}


def ce_bin(row):
    fam, val = row["ce_unit"], row["ce_val"]
    if fam not in CE_BIN or pd.isna(val):
        return None
    w = CE_BIN[fam]
    return f"{fam}:{round(val / w) * w:g}"


def norm_lab(x):
    if not isinstance(x, str):
        return None
    return x.strip().lower()


def load():
    df = pd.read_parquet(REC)
    n0 = len(df)
    # keep MS2 with parsable structure, formula, skeleton
    df = df[df["ok"] & df["skeleton"].notna() & df["neutral_formula"].notna()]
    df = df[df["ms_level"].fillna("").str.contains("MS2")]
    # need an adduct and a usable (non-ramp/non-missing) CE
    df = df[df["adduct"].notna()]
    df["ce_stratum"] = df.apply(ce_bin, axis=1)
    df = df[df["ce_stratum"].notna()]
    df["lab_n"] = df["lab"].map(norm_lab)
    df = df[df["lab_n"].notna()]
    # dedup exact-identical spectra (same peak-hash) across sources
    before = len(df)
    df = df.sort_values("source").drop_duplicates(subset=["splash"], keep="first")
    print(f"loaded {n0} -> {before} usable (MS2+adduct+CE+lab) -> {len(df)} after splash-dedup")
    df["stratum"] = df["adduct"].astype(str) + " | " + df["ce_stratum"].astype(str)
    return df


def analyze_class(df, label):
    """Report matched-condition replicate + isomer + analyzable-pair counts."""
    n_rec = len(df)
    n_cmpd = df["skeleton"].nunique()
    n_formula = df["neutral_formula"].nunique()

    replic_compounds = 0          # compounds with >=2 cross-lab replicates in some stratum
    replic_pairs = 0              # cross-lab replicate record-pairs (per compound-stratum)
    isomer_pairs = set()          # distinct (formula, skelA, skelB) present in same stratum
    analyzable_pairs = set()      # isomer pairs where BOTH have cross-lab replicate coverage

    # compounds that have cross-lab replicates, keyed by (stratum) -> set of skeletons
    crosslab_by_stratum = defaultdict(set)

    for stratum, g in df.groupby("stratum"):
        # (a) cross-lab replicates per compound
        for skel, gs in g.groupby("skeleton"):
            labs = gs["lab_n"].nunique()
            if labs >= 2:
                replic_compounds += 0  # counted uniquely below
                crosslab_by_stratum[stratum].add(skel)
                # count cross-lab replicate pairs (distinct lab pairs available)
                nl = gs.groupby("lab_n").size().shape[0]
                replic_pairs += nl * (nl - 1) // 2
        # (b) same-formula distinct-skeleton isomer pairs present together in stratum
        for formula, gf in g.groupby("neutral_formula"):
            skels = sorted(gf["skeleton"].unique())
            if len(skels) < 2:
                continue
            for a, b in combinations(skels, 2):
                isomer_pairs.add((formula, a, b))
                # (c) analyzable if both isomers have cross-lab replicates in THIS stratum
                if a in crosslab_by_stratum[stratum] and b in crosslab_by_stratum[stratum]:
                    analyzable_pairs.add((stratum, formula, a, b))

    replic_compounds = len(set().union(*crosslab_by_stratum.values())) if crosslab_by_stratum else 0

    print(f"\n=== {label} ===")
    print(f"  records                         {n_rec}")
    print(f"  distinct compounds (skeleton)   {n_cmpd}")
    print(f"  distinct neutral formulae       {n_formula}")
    print(f"  compounds w/ cross-lab replicate (any matched stratum)   {replic_compounds}")
    print(f"  cross-lab replicate record-pairs (noise-floor samples)   {replic_pairs}")
    print(f"  same-formula isomer pairs at matched condition           {len(isomer_pairs)}")
    print(f"  ANALYZABLE isomer pairs (both isomers replicate-covered) {len(analyzable_pairs)}")
    return {
        "label": label, "records": n_rec, "compounds": n_cmpd, "formulae": n_formula,
        "replicate_compounds": replic_compounds, "replicate_pairs": replic_pairs,
        "isomer_pairs": len(isomer_pairs), "analyzable_pairs": len(analyzable_pairs),
    }


def main():
    df = load()
    summary = []
    # per chemotype class
    for cls in ["phenethylamine", "synthetic_cannabinoid", "cathinone", "fentanyl"]:
        summary.append(analyze_class(df[df.primary_class == cls], cls))
    # broad baselines
    summary.append(analyze_class(df[df.primary_class.notna()], "ALL 4 chemotypes combined"))
    summary.append(analyze_class(df, "BROAD baseline (every MS2 compound)"))

    print("\n\n================ SUMMARY TABLE ================")
    s = pd.DataFrame(summary).set_index("label")
    print(s.to_string())
    s.to_csv(os.path.join(os.path.dirname(REC), "coverage_summary.csv"))

    # show what's actually IN the NPS classes (names) for a reality check
    print("\n\n================ SAMPLE COMPOUND NAMES PER CLASS ================")
    for cls in ["fentanyl", "cathinone", "synthetic_cannabinoid"]:
        names = (df[df.primary_class == cls]
                 .drop_duplicates("skeleton")["name"].dropna().tolist())
        print(f"\n{cls} ({len(names)} compounds): {names[:40]}")


if __name__ == "__main__":
    main()
