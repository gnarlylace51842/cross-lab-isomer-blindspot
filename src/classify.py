"""
Chemotype (drug-class) assignment via RDKit SMARTS, plus neutral-formula and
InChIKey-skeleton derivation for isomer grouping.

Class assignment is by CHEMOTYPE (scaffold), not by any controlled-substance
list. We report "compounds bearing the cathinone scaffold", etc. -- the right
unit for a fragmentation-separability study.

Overlap: several scaffolds share substructures (a fentanyl's N-phenethyl arm is
itself a 2-phenylethylamine). We keep ALL matched labels for transparency and
also pick a single primary_class by precedence (most specific first):
    fentanyl > synthetic_cannabinoid > cathinone > phenethylamine
"""
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

# ---- scaffold SMARTS ------------------------------------------------------
# Each entry: list of SMARTS; class matches if ANY pattern hits.
_CLASS_SMARTS = {
    # beta-keto arylalkylamine: aryl-C(=O)-C(sp3, acyclic)-N(sp3)
    # acyclic alpha-C avoids incidental hits inside fused/polycyclic systems.
    "cathinone": [
        "[c]C(=O)[CX4;!R][NX3]",
    ],
    # 4-anilidopiperidine: piperidine-4-yl on an amide N that also bears a phenyl
    "fentanyl": [
        "C(=O)N(c1ccccc1)C1CCNCC1",
    ],
    # indole-3-carbonyl and indazole-3-carbonyl chemotypes (JWH naphthoylindoles,
    # *INACA/*PINACA carboxamides, indole-3-carboxylates). Does NOT cover classical
    # cannabinoids / cyclohexylphenols -- reported as a scope limit.
    "synthetic_cannabinoid": [
        "c1ccc2c(c1)c(cn2)C(=O)",   # 3-acyl indole
        "c1ccc2c(c1)c(nn2)C(=O)",   # 3-acyl indazole
    ],
    # 2-(benzene)ethylamine / amphetamine core. Benzene ring required so that
    # tryptamines (5-ring indole attachment) fall outside this class; the two
    # chain carbons must be ACYCLIC so embedded arylethylamines in fused
    # alkaloids (morphine, apomorphine, ...) are not swept in.
    "phenethylamine": [
        "c1ccccc1[CX4;!R][CX4;!R][NX3]",
    ],
}

_PRECEDENCE = ["fentanyl", "synthetic_cannabinoid", "cathinone", "phenethylamine"]

_COMPILED = {
    cls: [Chem.MolFromSmarts(s) for s in pats] for cls, pats in _CLASS_SMARTS.items()
}
for cls, pats in _COMPILED.items():
    for i, p in enumerate(pats):
        assert p is not None, f"bad SMARTS for {cls}: {_CLASS_SMARTS[cls][i]}"


def _ensure_rings(mol):
    """Make sure ring info is perceived (needed for [...;!R]/ring SMARTS)."""
    try:
        mol.UpdatePropertyCache(strict=False)
    except Exception:
        pass
    Chem.FastFindRings(mol)
    return mol


def _largest_fragment(mol):
    """Strip salts/counterions: keep the fragment with the most heavy atoms."""
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if len(frags) <= 1:
        return _ensure_rings(mol)
    return _ensure_rings(max(frags, key=lambda m: m.GetNumHeavyAtoms()))


def mol_from_record(smiles, inchi):
    mol = None
    if smiles:
        mol = Chem.MolFromSmiles(smiles)
    if mol is None and inchi:
        try:
            mol = Chem.MolFromInchi(inchi, sanitize=True, removeHs=True)
        except Exception:
            mol = None
    if mol is None:
        return None
    try:
        mol = _largest_fragment(mol)
    except Exception:
        pass
    return mol


def classify_mol(mol):
    """Return (primary_class or None, list_of_all_matched_classes)."""
    matched = []
    for cls in _PRECEDENCE:
        for pat in _COMPILED[cls]:
            if mol.HasSubstructMatch(pat):
                matched.append(cls)
                break
    primary = matched[0] if matched else None  # precedence order preserved
    return primary, matched


def enrich(smiles, inchi, record_inchikey=None):
    """
    -> dict(neutral_formula, skeleton (InChIKey block1), primary_class, all_classes, ok)
    """
    mol = mol_from_record(smiles, inchi)
    if mol is None:
        return {"neutral_formula": None, "skeleton": None,
                "primary_class": None, "all_classes": None, "ok": False}
    try:
        formula = rdMolDescriptors.CalcMolFormula(mol)
    except Exception:
        formula = None
    # skeleton: prefer record InChIKey block1; else compute
    skeleton = None
    if record_inchikey and len(record_inchikey) >= 14:
        skeleton = record_inchikey[:14]
    else:
        try:
            ik = Chem.MolToInchiKey(mol)
            skeleton = ik[:14] if ik else None
        except Exception:
            skeleton = None
    primary, matched = classify_mol(mol)
    return {"neutral_formula": formula, "skeleton": skeleton,
            "primary_class": primary, "all_classes": ",".join(matched) or None,
            "ok": True}


if __name__ == "__main__":
    # validation against known drugs (canonical SMILES from literature/PubChem)
    tests = {
        "cathinone": [
            ("cathinone", "CC(N)C(=O)c1ccccc1"),
            ("methcathinone", "CC(NC)C(=O)c1ccccc1"),
            ("mephedrone", "CC(NC)C(=O)c1ccc(C)cc1"),
            ("methylone", "CC(NC)C(=O)c1ccc2c(c1)OCO2"),
            ("MDPV", "CCCC(C(=O)c1ccc2c(c1)OCO2)N1CCCC1"),
            ("alpha-PVP", "CCCC(C(=O)c1ccccc1)N1CCCC1"),
            ("pentedrone", "CCCC(NC)C(=O)c1ccccc1"),
            ("bupropion", "CC(NC(C)(C)C)C(=O)c1cccc(Cl)c1"),
        ],
        "fentanyl": [
            ("fentanyl", "CCC(=O)N(c1ccccc1)C1CCN(CCc2ccccc2)CC1"),
            ("acetylfentanyl", "CC(=O)N(c1ccccc1)C1CCN(CCc2ccccc2)CC1"),
            ("carfentanil", "CCC(=O)N(c1ccccc1)C1(C(=O)OC)CCN(CCc2ccccc2)CC1"),
            ("sufentanil", "CCC(=O)N(c1ccccc1)C1(COC)CCN(CCc2cccs2)CC1"),
            ("furanylfentanyl", "O=C(c1ccco1)N(c1ccccc1)C1CCN(CCc2ccccc2)CC1"),
        ],
        "synthetic_cannabinoid": [
            ("JWH-018", "O=C(c1cccc2ccccc12)c1cn(CCCCC)c2ccccc12"),
            ("AB-FUBINACA", "CC(C)C(NC(=O)c1nn(Cc2ccc(F)cc2)c2ccccc12)C(N)=O"),
            ("5F-ADB", "COC(=O)C(NC(=O)c1nn(CCCCCF)c2ccccc12)C(C)(C)C"),
            ("APP-BINACA", "O=C(NC(Cc1ccccc1)C(N)=O)c1nn(CCCCC)c2ccccc12"),
            ("RCS-4", "COc1ccc(C(=O)c2cn(CCCCC)c3ccccc23)cc1"),
        ],
        "phenethylamine": [
            ("amphetamine", "CC(N)Cc1ccccc1"),
            ("methamphetamine", "CNC(C)Cc1ccccc1"),
            ("MDMA", "CC(NC)Cc1ccc2c(c1)OCO2"),
            ("mescaline", "NCCc1cc(OC)c(OC)c(OC)c1"),
            ("2C-B", "NCCc1cc(Br)c(OC)cc1OC"),
            ("DOB", "CC(N)Cc1cc(Br)c(OC)cc1OC"),
            ("25I-NBOMe", "COc1cc(CCNCc2ccccc2OC)cc(OC)c1I"),
            ("dopamine", "NCCc1ccc(O)c(O)c1"),       # endogenous, but is a PEA chemotype
            ("6-APB", "CC(N)Cc1ccc2occc2c1"),        # benzofuran, chain acyclic
        ],
        "NEGATIVE_controls": [
            ("caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
            ("glucose", "OCC1OC(O)C(O)C(O)C1O"),
            ("aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
            ("tryptamine", "NCCc1c[nH]c2ccccc12"),        # indole, not benzene
            ("acetophenone", "CC(=O)c1ccccc1"),           # aryl ketone, no beta-amine
            ("cocaine", "COC(=O)C1C(OC(=O)c2ccccc2)CC2CCC1N2C"),
            ("morphine", "CN1CCC23c4c5ccc(O)c4OC2C(O)C=CC3C1C5"),   # embedded PEA in rings
            ("codeine", "COc1ccc2CC3C4C=CC(O)C5Oc1c2C34CCN5C"),
            ("apomorphine", "CN1CCc2cccc3c2C1Cc1ccc(O)c(O)c1-3"),
            ("venlafaxine", "COc1ccc(C(CN(C)C)C2(O)CCCCC2)cc1"),    # PEA-N acyclic? verify
        ],
    }
    total, ok = 0, 0
    for expect, items in tests.items():
        print(f"\n== {expect} ==")
        for name, smi in items:
            mol = mol_from_record(smi, None)
            if mol is None:
                print(f"  PARSE-FAIL {name}"); continue
            prim, matched = classify_mol(mol)
            total += 1
            if expect == "NEGATIVE_controls":
                good = prim is None
            else:
                good = prim == expect
            ok += good
            flag = "OK " if good else "XX "
            print(f"  {flag}{name:16s} primary={prim}  all={matched}")
    print(f"\nSMARTS validation: {ok}/{total} as expected")
