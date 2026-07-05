# The Cross-Laboratory Isomer Blind-Spot Atlas

A reproducible, confound-controlled census of how often small-molecule **structural
isomers** are physically indistinguishable by tandem mass spectrometry (MS/MS) —
benchmarked against an empirical **cross-laboratory reproducibility floor** built
from public spectral archives (MassBank + MoNA).

**Key finding.** The same molecule is ~3× more spectrally variable *across* labs
than *within* one lab (paired per-compound, Wilcoxon p ≈ 3×10⁻³⁹). Judging isomer
separability against this honest cross-lab floor rather than the optimistic
same-lab floor used by prior work **doubles-to-triples** the fraction of
same-formula isomer pairs that are unresolvable (5.6% → 14.9% under entropy
similarity; ~15% under both entropy and cosine). The blind spots concentrate in
**same-scaffold positional isomers**, and the effect holds among marketed drugs
(e.g. memantine vs rimantadine).

No model is trained; every number is a direct spectral-distance measurement.

## Repository layout

```
src/                    analysis pipeline (run in this order)
  download_data.py      fetch MassBank + MoNA archives into data/
  parse_msp.py          streaming MSP metadata parser (both source dialects)
  classify.py           RDKit SMARTS chemotype matchers + neutral formula / skeleton
  build_table.py        parse + enrich -> results/records.parquet
  dataset.py            canonical analysis-record loader (filters + matched-condition strata)
  extract_peaks.py      attach peak lists by parse-order id -> results/peaks.pkl
  coverage_count.py     Week-1 coverage go/no-go probe
  floors_and_gap.py     same-lab vs cross-lab floors + the separability census
  substitution_atlas.py structural-relationship (Tanimoto/scaffold/MCS) blind-spot atlas
  metric_robustness.py  re-run under cosine (independent metric)
  census_ci.py          cluster-bootstrap 95% CIs for the census fractions
  make_figures.py       paper figures -> results/figures/
data/                   raw archives (git-ignored; regenerate with download_data.py)
results/                derived tables, CSV summaries, figures/
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/download_data.py      # ~1.6 GB of public spectra into data/
python src/build_table.py        # -> results/records.parquet   (one-time; BUILD_WORKERS=4 caps RAM)
python src/extract_peaks.py      # -> results/peaks.pkl
python src/floors_and_gap.py     # the floor gap + separability census
python src/substitution_atlas.py # the blind-spot atlas
python src/metric_robustness.py  # entropy-vs-cosine robustness
python src/make_figures.py       # figures -> results/figures/
```

Runs on a laptop in well under 1 GB of RAM (the one memory-heavy step,
`build_table.py`, is capped to 4 workers via the `BUILD_WORKERS` env var). The
large raw archives and the regenerable `results/peaks.pkl` are excluded from the
repo; `download_data.py` and `extract_peaks.py` recreate them.

## Method in one paragraph

Spectra are grouped by exact chemical identity (InChIKey skeleton) and compared
only at **matched condition** (adduct × collision-energy family × CE bin), on a
quality-controlled subset (high-resolution instruments, ≥5 informative peaks,
real eV/NCE collision energy). Spectral distance = 1 − entropy similarity (Li et
al. 2021), with a 0.05 Da match tolerance that absorbs cross-lab calibration
offsets. The **same-lab floor** is the distribution of distances between spectra
of one compound from one lab; the **cross-lab floor** is the same across
different labs. An isomer pair is "indistinguishable under floor F" when its
spectral distance is at or below F.

## Data sources

- **MassBank** (https://massbank.eu) — release 2026.03.
- **MoNA / MassBank of North America** (https://mona.fiehnlab.ucdavis.edu) —
  experimental LC-MS/MS export (in-silico spectra excluded).
- **ChEMBL** (https://www.ebi.ac.uk/chembl/) — clinical-phase drug set for the
  drug-relevance tagging.

Built with matchms, ms_entropy, RDKit, pandas, and scipy.

## License

Code released under the MIT License. Spectral data are the property of their
respective archives and are subject to those archives' licenses.
