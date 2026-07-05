"""
Build the coverage-probe metadata table:
  parse MassBank + MoNA MSP -> RDKit enrich (neutral formula, InChIKey skeleton,
  chemotype class) -> single parquet.

Peaks are intentionally NOT stored (probe scope = counting only).
"""
import os
import sys
import time
from multiprocessing import Pool

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from parse_msp import parse_file
from classify import enrich

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "records.parquet")

SOURCES = [
    (os.path.join(DATA, "MassBank_NISTformat.msp"), "massbank"),
    (os.path.join(DATA, "MoNA-export-LC-MS-MS_Spectra.msp"), "mona"),
]


def _worker(row):
    e = enrich(row.get("smiles"), row.get("inchi"), row.get("inchikey"))
    row.update(e)
    # drop bulky raw structure strings after enrichment to keep table lean
    row.pop("smiles", None)
    row.pop("inchi", None)
    return row


def main():
    t0 = time.time()
    rows = []
    for path, source in SOURCES:
        n0 = len(rows)
        for r in parse_file(path, source):
            rows.append(r)
        print(f"parsed {source}: {len(rows)-n0} records")
    print(f"total raw records: {len(rows)}  ({time.time()-t0:.0f}s)")

    # Cap workers: each RDKit worker holds ~300 MB, so Pool() over all cores can
    # spike to several GB. 4 workers keeps peak well under ~1.5 GB. imap streams
    # results instead of materializing a second full copy. This is the ONLY
    # memory-heavy step; its output is cached to parquet, so it runs just once.
    N_WORKERS = int(os.environ.get("BUILD_WORKERS", "4"))
    enriched = []
    with Pool(N_WORKERS) as pool:
        for r in pool.imap(_worker, rows, chunksize=1000):
            enriched.append(r)
    print(f"enriched with {N_WORKERS} workers ({time.time()-t0:.0f}s)")

    df = pd.DataFrame(enriched)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"saved {len(df)} rows -> {OUT}")

    # quick summaries
    print("\nparse ok (structure):", f"{df['ok'].mean():.1%}")
    print("\nprimary_class counts (records):")
    print(df["primary_class"].value_counts(dropna=False).to_string())
    print("\nunique compounds (skeleton) per class:")
    print(df[df.primary_class.notna()].groupby("primary_class")["skeleton"].nunique().to_string())


if __name__ == "__main__":
    main()
