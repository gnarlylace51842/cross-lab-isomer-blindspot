"""
Substitution-type blind-spot atlas.

For each same-formula isomer pair, characterize the STRUCTURAL relationship and
ask which relationships are MS/MS "blind spots" (indistinguishable under the
honest cross-lab floor). For general small molecules we use scope-agnostic axes:
  - Morgan (ECFP4) Tanimoto: overall 2D-structural similarity of the two isomers
  - same Bemis-Murcko scaffold?  (positional/functional variation on one core
    vs a genuinely different skeleton)
  - MCS coverage: fraction of the smaller molecule retained in the maximum
    common substructure (how much structure the isomers share)
Outcome = indistinguishable across labs: iso_med <= cross-lab floor (0.252).
"""
import os
import pandas as pd
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors, rdFMCS
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import DataStructs

RDLogger.DisableLog("rdApp.*")
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
XL_FLOOR = 0.252   # honest cross-lab floor level


def largest(mol):
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    return max(frags, key=lambda m: m.GetNumHeavyAtoms()) if len(frags) > 1 else mol


def features():
    smi = pd.read_parquet(os.path.join(RESULTS, "skeleton_smiles.parquet"))
    mol, fp, scaf, hac = {}, {}, {}, {}
    for sk, s in zip(smi.skeleton, smi.smiles):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        try:
            m = largest(m)
            mol[sk] = m
            fp[sk] = AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)
            scaf[sk] = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
            hac[sk] = m.GetNumHeavyAtoms()
        except Exception:
            pass
    return mol, fp, scaf, hac


def mcs_frac(mA, mB):
    try:
        r = rdFMCS.FindMCS([mA, mB], timeout=2, matchValences=True,
                           ringMatchesRingOnly=True, completeRingsOnly=True)
        if r.canceled or r.numAtoms == 0:
            return np.nan
        return r.numAtoms / min(mA.GetNumHeavyAtoms(), mB.GetNumHeavyAtoms())
    except Exception:
        return np.nan


def main():
    iso = pd.read_parquet(os.path.join(RESULTS, "isomer_census_tagged.parquet"))
    mol, fp, scaf, hac = features()
    print(f"structures with features: {len(fp)}")

    # per-distinct-pair structural features
    pairs = iso.drop_duplicates(["formula", "skelA", "skelB"]).copy()
    tani, samescaf, mcs = [], [], []
    for a, b in zip(pairs.skelA, pairs.skelB):
        if a in fp and b in fp:
            tani.append(DataStructs.TanimotoSimilarity(fp[a], fp[b]))
            samescaf.append(scaf.get(a) is not None and scaf.get(a) == scaf.get(b))
            mcs.append(mcs_frac(mol[a], mol[b]))
        else:
            tani.append(np.nan); samescaf.append(np.nan); mcs.append(np.nan)
    pairs["tanimoto"] = tani
    pairs["same_scaffold"] = samescaf
    pairs["mcs_frac"] = mcs

    # attach structural features back to ALL observations, outcome per observation
    key = ["formula", "skelA", "skelB"]
    obs = iso.merge(pairs[key + ["tanimoto", "same_scaffold", "mcs_frac"]], on=key, how="left")
    obs["indist_xlab"] = obs["iso_med"] <= XL_FLOOR
    obs = obs.dropna(subset=["tanimoto"])

    print(f"\n=== BLIND-SPOT RATE vs structural similarity (Tanimoto of the two isomers) ===")
    print("(indist_xlab = isomer pair indistinguishable under honest cross-lab floor)")
    obs["tbin"] = pd.cut(obs.tanimoto, [0, .3, .5, .7, .85, 1.01],
                         labels=["0-.3", ".3-.5", ".5-.7", ".7-.85", ".85-1"])
    g = obs.groupby("tbin", observed=True)["indist_xlab"].agg(["mean", "count"])
    for b, row in g.iterrows():
        print(f"  Tanimoto {b:8s}: indistinguishable {row['mean']:5.1%}  (n={int(row['count'])})")

    print(f"\n=== BLIND-SPOT RATE by scaffold relationship ===")
    for lbl, mask in [("same Murcko scaffold (positional/functional isomer)", obs.same_scaffold == True),
                      ("different scaffold (skeletal isomer)", obs.same_scaffold == False)]:
        s = obs[mask]["indist_xlab"]
        print(f"  {lbl:52s}: {s.mean():5.1%}  (n={len(s)})")

    print(f"\n=== BLIND-SPOT RATE vs MCS coverage (shared-structure fraction) ===")
    obs["mbin"] = pd.cut(obs.mcs_frac, [0, .5, .7, .85, .95, 1.01],
                         labels=["<.5", ".5-.7", ".7-.85", ".85-.95", ".95-1"])
    g2 = obs.groupby("mbin", observed=True)["indist_xlab"].agg(["mean", "count"])
    for b, row in g2.iterrows():
        print(f"  MCS {b:8s}: indistinguishable {row['mean']:5.1%}  (n={int(row['count'])})")

    # correlation
    from scipy.stats import pointbiserialr
    r, p = pointbiserialr(obs.indist_xlab.astype(int), obs.tanimoto)
    print(f"\npoint-biserial corr(indistinguishable, Tanimoto) = {r:.3f}  (p={p:.1e})")

    pairs.to_parquet(os.path.join(RESULTS, "atlas_pairs.parquet"), index=False)
    obs.to_parquet(os.path.join(RESULTS, "atlas_observations.parquet"), index=False)
    print(f"\nsaved atlas_pairs / atlas_observations to {RESULTS}")


if __name__ == "__main__":
    main()
