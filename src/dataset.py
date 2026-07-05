"""
Canonical analysis-record loader (single source of truth for filtering + strata).

Returns the deduped, usable MS2 record table with a stable `rid` = original
parse-order row index in records.parquet. Because build_table wrote rows in
parse order (massbank then mona, order-preserving imap), `rid` also indexes the
k-th record when the MSP files are re-parsed in the same order -> lets us attach
peaks by position (MoNA accessions are not unique, so position is the safe key).
"""
import os
import pandas as pd

REC = os.path.join(os.path.dirname(__file__), "..", "results", "records.parquet")
CE_W = {"ev": 5.0, "nce_pct": 5.0, "volt": 5.0, "arbitrary": 5.0}


def ce_bin(fam, val, width_mult=1.0):
    if fam not in CE_W or pd.isna(val):
        return None
    w = CE_W[fam] * width_mult
    return f"{fam}:{round(val / w) * w:g}"


def load_analysis_records(width_mult=1.0, clean_ce_only=False):
    df = pd.read_parquet(REC)
    df = df.reset_index(drop=True)
    df["rid"] = df.index                      # stable parse-order id
    df = df[df["ok"] & df["skeleton"].notna() & df["neutral_formula"].notna()]
    df = df[df["ms_level"].fillna("").str.contains("MS2")]
    df = df[df["adduct"].notna()]
    df["lab_n"] = df["lab"].str.strip().str.lower()
    df = df[df["lab_n"].notna()]
    if clean_ce_only:
        df = df[df["ce_unit"].isin(["ev", "nce_pct", "volt"])]
    df["ceb"] = [ce_bin(f, v, width_mult) for f, v in zip(df["ce_unit"], df["ce_val"])]
    df = df[df["ceb"].notna()]
    # dedup exact-identical spectra (peak-hash) across sources; deterministic
    df = df.sort_values(["source", "rid"]).drop_duplicates("splash", keep="first")
    df["cond"] = df["adduct"].astype(str) + "|" + df["ceb"].astype(str)
    df["inst"] = df["instrument_type"].fillna("NA")
    return df.reset_index(drop=True)


if __name__ == "__main__":
    d = load_analysis_records()
    print("analysis records:", len(d))
    print("distinct compounds:", d["skeleton"].nunique())
    print("distinct conditions:", d["cond"].nunique())
    print("rid range:", d["rid"].min(), "-", d["rid"].max())
    print(d[["rid", "source", "name", "adduct", "ceb", "lab_n", "inst"]].head())
