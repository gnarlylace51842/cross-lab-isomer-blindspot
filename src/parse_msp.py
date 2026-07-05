"""
Streaming metadata parser for MassBank (NIST-format MSP) and MoNA (MSP) dumps.

Coverage-probe scope: extract per-record METADATA only (no peak lists) into a
tidy table. Peaks are re-parsed later only for records that survive the probe.

Handled source quirks
----------------------
MassBank NIST MSP:
  - SMILES / InChI are top-level fields.
  - DB#: "MSBNK-<contributor>-<id>"  -> contributor (lab) is block 2.
  - Ion_mode: POSITIVE / NEGATIVE.
  - Splash: top-level "Splash:".
MoNA MSP:
  - SMILES / InChI live INSIDE the quoted "Comments" blob as key=value pairs.
    Prefer the curated "SMILES=" over "computed SMILES=".
  - Ion_mode: P / N.
  - lab proxy = "author" (fallback "submitter") parsed from Comments.
  - SPLASH: "SPLASH=..." inside Comments.
"""
import re
import sys

# quoted key=value pairs inside a MoNA Comments blob: "key=value"
_KV_RE = re.compile(r'"([^"=]+)=(.*?)"(?=\s|$)')


def _parse_comments_kv(blob: str) -> dict:
    """MoNA Comments -> dict of the quoted key=value pairs (last wins)."""
    out = {}
    for k, v in _KV_RE.findall(blob):
        out[k.strip()] = v.strip()
    return out


def iter_records(path: str):
    """Yield one dict of header key->value per MSP record. Skips peak lines."""
    rec = {}
    in_peaks = False
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                if rec:
                    yield rec
                rec, in_peaks = {}, False
                continue
            if in_peaks:
                continue
            # header line "Key: value"
            if ":" in line and not line[0].isdigit():
                key, val = line.split(":", 1)
                key = key.strip()
                val = val.strip()
                kl = key.lower()
                if kl == "num peaks":
                    in_peaks = True
                    continue
                if kl == "synon":
                    rec.setdefault("_synon", []).append(val)
                    continue
                # keep first occurrence of a repeated header key, except comments
                if key not in rec:
                    rec[key] = val
    if rec:
        yield rec


def norm_ion_mode(v):
    if not v:
        return None
    v = v.strip().upper()
    if v.startswith("P"):
        return "POSITIVE"
    if v.startswith("N"):
        return "NEGATIVE"
    return v


# ---- collision energy parsing --------------------------------------------
# Classify each CE string into a unit-family. NEVER compare across families.
_NUM = r'[-+]?\d+(?:\.\d+)?'


def parse_collision_energy(raw):
    """
    -> (value: float|None, unit_family: str)
    unit_family in {ev, nce_pct, volt, ramp, arbitrary, none}
      ev        : absolute eV                    ("30 eV", "30eV")
      nce_pct   : normalized collision energy %  ("30 % (nominal)", "30%", "30(NCE)", "HCD 30")
      volt      : source/collision voltage       ("30 V", "6V")
      ramp      : ramped / range CE  -> unusable for matched-condition
      arbitrary : bare number, unit unknown      ("30", "40")
      none      : missing / non-numeric
    """
    if raw is None:
        return None, "none"
    s = str(raw).strip()
    if not s:
        return None, "none"
    low = s.lower()

    if "ramp" in low or "-" in re.sub(r'^[-+]', '', s) and re.search(r'\d\s*-\s*\d', s):
        # e.g. "Ramp 20%-70%", "20-40 eV"
        return None, "ramp"

    nums = re.findall(_NUM, s)
    val = float(nums[0]) if nums else None

    if "nce" in low or "%" in low or "nominal" in low or "normalized" in low:
        return val, "nce_pct"
    if re.search(r'\beV\b', s, re.I) or low.endswith("ev"):
        return val, "ev"
    if re.search(r'\bV\b', s) or low.endswith("v"):
        return val, "volt"
    if "hcd" in low or "cid" in low:
        # HCD/CID with a bare number -> commonly NCE% on Orbitraps, but ambiguous
        return val, "nce_pct"
    if val is not None:
        return val, "arbitrary"
    return None, "none"


def extract(rec: dict, source: str) -> dict:
    """Normalize one raw record dict into the probe schema."""
    get = lambda *keys: next((rec[k] for k in keys if k in rec), None)

    smiles = get("SMILES")
    inchi = get("InChI")
    lab = None
    accession = get("DB#", "DB#:")
    comments = get("Comments")

    if source == "mona" and comments:
        kv = _parse_comments_kv(comments)
        # prefer curated SMILES/InChI over the "computed" ones
        smiles = smiles or kv.get("SMILES") or kv.get("computed SMILES")
        inchi = inchi or kv.get("InChI")
        lab = kv.get("author") or kv.get("submitter") or kv.get("origin")
        accession = accession or kv.get("accession")
        splash = kv.get("SPLASH") or get("Splash")
    else:
        splash = get("Splash", "SPLASH")

    # MassBank contributor = 2nd block of MSBNK-<contrib>-<id>
    if source == "massbank" and accession and accession.startswith("MSBNK-"):
        parts = accession.split("-")
        if len(parts) >= 2:
            lab = parts[1]

    ce_raw = get("Collision_energy")
    ce_val, ce_unit = parse_collision_energy(ce_raw)

    return {
        "source": source,
        "accession": accession,
        "lab": (lab or "").strip() or None,
        "name": get("Name"),
        "inchikey": get("InChIKey"),
        "formula_raw": get("Formula"),
        "adduct": get("Precursor_type"),
        "ion_mode": norm_ion_mode(get("Ion_mode")),
        "ms_level": (get("Spectrum_type") or "").upper() or None,
        "precursor_mz": get("PrecursorMZ"),
        "instrument_type": get("Instrument_type"),
        "instrument": get("Instrument"),
        "ce_raw": ce_raw,
        "ce_val": ce_val,
        "ce_unit": ce_unit,
        "splash": splash,
        "smiles": smiles,
        "inchi": inchi,
    }


def parse_file(path: str, source: str):
    for rec in iter_records(path):
        yield extract(rec, source)


if __name__ == "__main__":
    # quick smoke test
    path, source = sys.argv[1], sys.argv[2]
    from collections import Counter
    n = 0
    cu = Counter()
    have_smiles = 0
    for r in parse_file(path, source):
        n += 1
        cu[r["ce_unit"]] += 1
        if r["smiles"]:
            have_smiles += 1
        if n <= 2:
            print(r)
    print(f"\n{source}: {n} records; smiles present {have_smiles} ({have_smiles/n:.1%})")
    print("CE unit families:", dict(cu))
