"""
smiles_parser.py
----------------
Parses SMILES strings and extracts polymer-relevant molecular descriptors
using RDKit, then maps them to the feature vector expected by the ML models.

Also builds an atom/bond graph for the GNN.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors, AllChem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False


# ── Atom feature extraction ───────────────────────────────────────────────────

ATOM_SYMBOLS = ["C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "I", "H", "Other"]
HYBRIDIZATION_TYPES = ["SP", "SP2", "SP3", "SP3D", "SP3D2", "OTHER"]


def one_hot(val, choices: list) -> list[int]:
    """One-hot encode val from a list of choices."""
    enc = [0] * len(choices)
    if val in choices:
        enc[choices.index(val)] = 1
    else:
        enc[-1] = 1  # 'Other' bucket
    return enc


def atom_features(atom) -> list[float]:
    """
    Extract a feature vector for a single RDKit atom.
    Feature vector length: 12 + 6 + 1 + 1 + 1 + 1 + 1 = 23
    """
    from rdkit.Chem import rdchem
    symbol   = atom.GetSymbol()
    hyb_map  = {
        rdchem.HybridizationType.SP:    "SP",
        rdchem.HybridizationType.SP2:   "SP2",
        rdchem.HybridizationType.SP3:   "SP3",
        rdchem.HybridizationType.SP3D:  "SP3D",
        rdchem.HybridizationType.SP3D2: "SP3D2",
    }
    hyb = hyb_map.get(atom.GetHybridization(), "OTHER")

    feats = (
        one_hot(symbol, ATOM_SYMBOLS)           # 12 dims
        + one_hot(hyb, HYBRIDIZATION_TYPES)      # 6 dims
        + [float(atom.GetDegree()) / 6]          # normalized degree
        + [float(atom.GetTotalNumHs()) / 4]      # H count
        + [float(atom.GetFormalCharge())]        # formal charge
        + [float(atom.GetIsAromatic())]          # aromaticity flag
        + [float(atom.IsInRing())]               # ring membership
    )
    return feats  # total: 23


# ═════════════════════════════════════════════════════════════════════════════
# SMILES PARSER
# ═════════════════════════════════════════════════════════════════════════════

class SMILESParser:
    """
    Parses a SMILES string and produces:
      1. A feature dict compatible with engineer_features() in app.py
      2. A molecular graph dict for the GNN (node_features, adjacency)
      3. Molecular metadata for display in the UI
    """

    def __init__(self):
        if not RDKIT_AVAILABLE:
            raise ImportError(
                "RDKit is required for SMILES parsing. "
                "Install it with: pip install rdkit"
            )

    def parse(self, smiles: str) -> dict[str, Any]:
        """
        Parse a SMILES string and return a dict with:
          - 'features'  : feature dict for the classical ML models
          - 'graph'     : graph dict for the GNN
          - 'metadata'  : human-readable molecular info
          - 'valid'     : bool, whether SMILES parsed successfully
        """
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return {"valid": False, "error": f"Invalid SMILES: {smiles}"}

        # ── Molecular descriptors ─────────────────────────────────────────
        mw           = Descriptors.MolWt(mol)
        num_aromatic = rdMolDescriptors.CalcNumAromaticRings(mol)
        num_rings    = rdMolDescriptors.CalcNumRings(mol)
        hbd          = rdMolDescriptors.CalcNumHBD(mol)    # H-bond donors
        hba          = rdMolDescriptors.CalcNumHBA(mol)    # H-bond acceptors
        polar_groups = hbd + hba                           # proxy for polar groups
        frac_sp3     = rdMolDescriptors.CalcFractionCSP3(mol)
        tpsa         = Descriptors.TPSA(mol)               # topological polar surface area
        num_rot_bonds = rdMolDescriptors.CalcNumRotatableBonds(mol)
        mol_formula  = rdMolDescriptors.CalcMolFormula(mol)
        logp         = Descriptors.MolLogP(mol)
        num_atoms    = mol.GetNumAtoms()
        num_heavy    = mol.GetNumHeavyAtoms()

        # Estimate chain length from molecular weight (proxy: DPn ≈ MW / 44)
        # 44 is roughly the MW of an ethylene oxide repeat unit as a reference
        estimated_chain_length = max(50, min(400, int(mw / 44 * 10)))

        # Crystallinity proxy from fraction SP3 (more SP3 = more flexible/less crystalline)
        estimated_crystallinity = round(max(0.0, min(0.95, 1.0 - frac_sp3 * 0.8)), 2)

        # Bio-based heuristic: high O content + no S/halogens suggests bio-origin
        o_count = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "O")
        bio_based_score = min(1, o_count / max(1, num_heavy) * 4)
        bio_based = 1 if bio_based_score > 0.3 else 0

        # Map to feature dict
        features = {
            "bio_based":             bio_based,
            "crystallinity":         estimated_crystallinity,
            "chain_length":          estimated_chain_length,
            "polar_groups":          min(4, polar_groups),
            "aromatic_rings":        min(3, num_aromatic),
            "cross_link":            0,      # cannot be inferred from monomer SMILES
            "additive_plasticizer":  0.0,
            "additive_filler":       0.0,
        }

        # ── Molecular graph for GNN ───────────────────────────────────────
        graph = self._build_graph(mol)

        # ── Human-readable metadata ───────────────────────────────────────
        metadata = {
            "smiles":           smiles,
            "molecular_formula": mol_formula,
            "molecular_weight":  round(mw, 2),
            "num_atoms":         num_atoms,
            "num_heavy_atoms":   num_heavy,
            "aromatic_rings":    num_aromatic,
            "total_rings":       num_rings,
            "h_bond_donors":     hbd,
            "h_bond_acceptors":  hba,
            "polar_groups":      polar_groups,
            "fraction_sp3":      round(frac_sp3, 3),
            "tpsa":              round(tpsa, 2),
            "logp":              round(logp, 3),
            "rotatable_bonds":   num_rot_bonds,
            "bio_based_estimate": bool(bio_based),
            "est_crystallinity": estimated_crystallinity,
            "est_chain_length":  estimated_chain_length,
        }

        return {
            "valid":    True,
            "features": features,
            "graph":    graph,
            "metadata": metadata,
        }

    def _build_graph(self, mol) -> dict:
        """
        Build atom/bond graph for GNN message passing.
        Returns:
          - node_features: np.ndarray shape (N, 23)
          - adjacency:     np.ndarray shape (N, N)  (unweighted)
          - edge_features: np.ndarray shape (N, N, 4)  (bond type one-hot)
          - num_atoms:     int
        """
        from rdkit.Chem import rdchem
        n = mol.GetNumAtoms()

        # Node features
        node_feats = np.array([atom_features(mol.GetAtomWithIdx(i)) for i in range(n)], dtype=np.float32)

        # Adjacency & edge features
        adj = np.zeros((n, n), dtype=np.float32)
        bond_types = [
            rdchem.BondType.SINGLE,
            rdchem.BondType.DOUBLE,
            rdchem.BondType.TRIPLE,
            rdchem.BondType.AROMATIC,
        ]
        edge_feats = np.zeros((n, n, 4), dtype=np.float32)

        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            adj[i, j] = 1.0
            adj[j, i] = 1.0
            bt = bond.GetBondType()
            bt_idx = bond_types.index(bt) if bt in bond_types else 0
            edge_feats[i, j, bt_idx] = 1.0
            edge_feats[j, i, bt_idx] = 1.0

        # Self-loops for message passing stability
        np.fill_diagonal(adj, 1.0)

        return {
            "node_features": node_feats,
            "adjacency":     adj,
            "edge_features": edge_feats,
            "num_atoms":     n,
        }

    def validate(self, smiles: str) -> tuple[bool, str]:
        """Returns (is_valid, error_message)."""
        if not smiles or not smiles.strip():
            return False, "Empty SMILES string"
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return False, f"RDKit could not parse: {smiles}"
        return True, ""


# ── Quick test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import json
    p = SMILESParser()

    test_cases = [
        ("CC(=O)OCC",            "Ethyl acetate"),
        ("O=C(O)C1CCCCC1",       "Cyclohexane carboxylic acid"),
        ("C1=CC=CC=C1",          "Benzene"),
        ("OCC(O)CO",             "Glycerol (bio-based)"),
        ("C(C(=O)O)N",           "Alanine (amino acid)"),
    ]

    for smiles, name in test_cases:
        result = p.parse(smiles)
        print(f"\n{name} ({smiles})")
        if result["valid"]:
            print(f"  Features: {result['features']}")
            print(f"  MW: {result['metadata']['molecular_weight']}, Formula: {result['metadata']['molecular_formula']}")
            print(f"  Graph atoms: {result['graph']['num_atoms']}")
        else:
            print(f"  Error: {result['error']}")
