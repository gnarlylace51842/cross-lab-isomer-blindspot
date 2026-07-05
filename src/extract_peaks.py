"""
Extract peak lists for the usable analysis records, keyed by parse-order `rid`.
Re-parses the two MSP files in the SAME order build_table used, so the k-th
record here == parquet row k == dataset.rid. Saves {rid: (mz, intensity)} for
only the records the analysis needs.
"""
import os
import pickle
import numpy as np

from dataset import load_analysis_records

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "peaks.pkl")
SOURCES = [  # MUST match build_table.SOURCES order
    (os.path.join(DATA, "MassBank_NISTformat.msp"), "massbank"),
    (os.path.join(DATA, "MoNA-export-LC-MS-MS_Spectra.msp"), "mona"),
]


def iter_peaks(path):
    """Yield (position_within_this_file, mz_array, intensity_array) per record."""
    pos = -1
    mz, it = [], []
    in_peaks = False
    have_record = False
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.rstrip("\n")
            if not s.strip():
                if have_record:
                    yield pos, np.asarray(mz, float), np.asarray(it, float)
                mz, it, in_peaks, have_record = [], [], False, False
                continue
            if not have_record:
                pos += 1
                have_record = True
            if in_peaks:
                toks = s.replace(",", " ").split()
                if len(toks) >= 2:
                    try:
                        mz.append(float(toks[0])); it.append(float(toks[1]))
                    except ValueError:
                        pass
                continue
            if ":" in s and not s[0].isdigit():
                key = s.split(":", 1)[0].strip().lower()
                if key == "num peaks":
                    in_peaks = True
        if have_record:
            yield pos, np.asarray(mz, float), np.asarray(it, float)


def main():
    d = load_analysis_records()
    needed = set(d["rid"].tolist())
    print(f"records needing peaks: {len(needed)}")

    # global rid = file offset: massbank occupies [0, n_mb), mona [n_mb, ...)
    peaks = {}
    global_base = 0
    empty = 0
    for path, source in SOURCES:
        count = 0
        for pos, mz, it in iter_peaks(path):
            rid = global_base + pos
            count += 1
            if rid in needed:
                if mz.size == 0:
                    empty += 1
                peaks[rid] = (mz.astype(np.float32), it.astype(np.float32))
        global_base += count
        print(f"  parsed {source}: {count} records (global_base now {global_base})")

    print(f"captured peaks for {len(peaks)} records; empty peak lists: {empty}")
    with open(OUT, "wb") as f:
        pickle.dump(peaks, f, protocol=5)
    sz = os.path.getsize(OUT) / 1e6
    print(f"saved -> {OUT} ({sz:.0f} MB)")

    # sanity: a couple of peak lists with their names
    import pandas as pd
    for rid in list(peaks)[:3]:
        row = d[d.rid == rid].iloc[0]
        mz, it = peaks[rid]
        print(f"  rid {rid} {row['name'][:30]:30s} npeaks={mz.size} first_mz={mz[:3]}")


if __name__ == "__main__":
    main()
