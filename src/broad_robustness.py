"""
Robustness + characterization of the BROAD baseline (the one feasible scope).
Tighten the matched-condition definition stepwise and watch the analyzable-pair
count. Also dump example analyzable isomer pairs so we can see WHAT they are.
"""
import os
import pandas as pd
from itertools import combinations
from collections import defaultdict

REC = os.path.join(os.path.dirname(__file__), "..", "results", "records.parquet")
CE_BIN = {"ev": 5.0, "nce_pct": 5.0, "volt": 5.0, "arbitrary": 5.0}


def ce_bin(fam, val, width_mult=1.0):
    if fam not in CE_BIN or pd.isna(val):
        return None
    w = CE_BIN[fam] * width_mult
    return f"{fam}:{round(val / w) * w:g}"


def prep(df, clean_ce=False, main_adducts=False, require_inst=False, width_mult=1.0):
    d = df.copy()
    if clean_ce:
        d = d[d["ce_unit"].isin(["ev", "nce_pct", "volt"])]  # drop 'arbitrary'
    if main_adducts:
        d = d[d["adduct"].isin(["[M+H]+", "[M-H]-"])]
    d["ceb"] = [ce_bin(f, v, width_mult) for f, v in zip(d["ce_unit"], d["ce_val"])]
    d = d[d["ceb"].notna()]
    keys = ["adduct", "ceb"]
    if require_inst:
        keys.append("instrument_type")
    d["stratum"] = [" | ".join(map(str, t)) for t in zip(*[d[k] for k in keys])]
    return d


def count(d):
    isomer_pairs, analyzable = set(), set()
    crosslab = defaultdict(set)
    replicate_pairs = 0
    for stratum, g in d.groupby("stratum"):
        for skel, gs in g.groupby("skeleton"):
            nl = gs["lab_n"].nunique()
            if nl >= 2:
                crosslab[stratum].add(skel)
                replicate_pairs += nl * (nl - 1) // 2
        for formula, gf in g.groupby("neutral_formula"):
            skels = sorted(gf["skeleton"].unique())
            if len(skels) < 2:
                continue
            for a, b in combinations(skels, 2):
                isomer_pairs.add((formula, a, b))
                if a in crosslab[stratum] and b in crosslab[stratum]:
                    analyzable.add((stratum, formula, a, b))
    repl_compounds = len(set().union(*crosslab.values())) if crosslab else 0
    return dict(records=len(d), replicate_compounds=repl_compounds,
                replicate_pairs=replicate_pairs, isomer_pairs=len(isomer_pairs),
                analyzable_pairs=len(analyzable)), analyzable


def main():
    df = pd.read_parquet(REC)
    df = df[df["ok"] & df["skeleton"].notna() & df["neutral_formula"].notna()]
    df = df[df["ms_level"].fillna("").str.contains("MS2")]
    df = df[df["adduct"].notna()]
    df["lab_n"] = df["lab"].str.strip().str.lower()
    df = df[df["lab_n"].notna()]
    df = df.sort_values("source").drop_duplicates(subset=["splash"], keep="first")

    scenarios = [
        ("baseline (all CE fams, all adducts)", dict()),
        ("clean CE only (drop 'arbitrary')", dict(clean_ce=True)),
        ("clean CE + [M+H]/[M-H] only", dict(clean_ce=True, main_adducts=True)),
        ("clean CE + main adduct + SAME instrument-type", dict(clean_ce=True, main_adducts=True, require_inst=True)),
        ("tightest + 2eV/2% bins", dict(clean_ce=True, main_adducts=True, require_inst=True, width_mult=0.4)),
    ]
    rows = []
    last_analyzable = None
    for name, kw in scenarios:
        d = prep(df, **kw)
        res, analyzable = count(d)
        res["scenario"] = name
        rows.append(res)
        last_analyzable = (d, analyzable)
    s = pd.DataFrame(rows).set_index("scenario")[
        ["records", "replicate_compounds", "replicate_pairs", "isomer_pairs", "analyzable_pairs"]]
    print("BROAD baseline robustness (tightening matched-condition):\n")
    print(s.to_string())

    # characterize analyzable pairs from the tightest scenario
    d, analyzable = last_analyzable
    name_by_skel = d.dropna(subset=["name"]).groupby("skeleton")["name"].first().to_dict()
    print(f"\n\nExample ANALYZABLE isomer pairs (tightest scenario, n={len(analyzable)}):")
    for i, (stratum, formula, a, b) in enumerate(sorted(analyzable)[:25]):
        na = name_by_skel.get(a, a)[:30]
        nb = name_by_skel.get(b, b)[:30]
        print(f"  {formula:14s} {na:32s} vs {nb:32s} | {stratum}")


if __name__ == "__main__":
    main()
