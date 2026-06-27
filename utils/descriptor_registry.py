"""
descriptor_registry.py
----------------------
Central registry of molecular descriptors with chemical metadata.

Each entry describes:
  - name:        Canonical descriptor name
  - aliases:     Alternative names (from different toolkits)
  - category:    Physicochemical, topological, electronic, structural, etc.
  - interpretation:  What high values mean chemically
  - impact_on_biodegradability:  Expected directional effect (+ / - / ambiguous)
  - typical_range: [min, max] expected values
  - source:      Origin (QSAR, RDKit, Mordred, PaDEL, custom)
  - unit:        Measurement unit if applicable
"""

DESCRIPTOR_REGISTRY = {

    # ── Molecular size & weight ────────────────────────────────────────────
    "MolWt": {
        "aliases": ["MW", "molecular_weight", "Weight", "AMW"],
        "category": "size",
        "interpretation": "Molecular weight — larger molecules are harder to transport across membranes",
        "impact_on_biodegradability": "-",
        "typical_range": [16, 1000],
        "source": "rdkit",
        "unit": "g/mol",
    },
    "HeavyAtomCount": {
        "aliases": ["nHM", "NumHeavyAtoms", "heavy_atom_count", "nHeavy"],
        "category": "size",
        "interpretation": "Number of heavy (non-hydrogen) atoms — correlates with molecular size",
        "impact_on_biodegradability": "-",
        "typical_range": [1, 100],
        "source": "rdkit",
        "unit": "count",
    },
    "NumAtoms": {
        "aliases": ["nAtoms", "num_atoms"],
        "category": "size",
        "interpretation": "Total number of atoms including hydrogens",
        "impact_on_biodegradability": "-",
        "typical_range": [1, 200],
        "source": "rdkit",
        "unit": "count",
    },

    # ── Lipophilicity ──────────────────────────────────────────────────────
    "MolLogP": {
        "aliases": ["LogP", "MLOGP", "logP", "ClogP", "ALOGP"],
        "category": "lipophilicity",
        "interpretation": "Octanol-water partition coefficient — higher = more hydrophobic/lipophilic",
        "impact_on_biodegradability": "-",
        "typical_range": [-5, 10],
        "source": "rdkit",
        "unit": "log units",
    },
    "LogS": {
        "aliases": ["Solubility", "logS", "ESOL"],
        "category": "lipophilicity",
        "interpretation": "Log of aqueous solubility — higher = more soluble in water",
        "impact_on_biodegradability": "+",
        "typical_range": [-10, 2],
        "source": "rdkit",
        "unit": "log mol/L",
    },

    # ── Polarity & surface area ────────────────────────────────────────────
    "TPSA": {
        "aliases": ["TopoPSA", "topological_polar_surface_area", "PolarSurfaceArea"],
        "category": "polarity",
        "interpretation": "Topological polar surface area — higher = more polar, more hydrophilic",
        "impact_on_biodegradability": "+",
        "typical_range": [0, 300],
        "source": "rdkit",
        "unit": "Å²",
    },
    "NumHDonors": {
        "aliases": ["nOH", "nNH", "nhdon", "h_bond_donors", "HBondDonors"],
        "category": "polarity",
        "interpretation": "Number of hydrogen bond donors (OH, NH groups) — increases water affinity",
        "impact_on_biodegradability": "+",
        "typical_range": [0, 15],
        "source": "rdkit",
        "unit": "count",
    },
    "NumHAcceptors": {
        "aliases": ["nO", "nN", "nhacc", "h_bond_acceptors", "HBondAcceptors"],
        "category": "polarity",
        "interpretation": "Number of hydrogen bond acceptors (O, N atoms) — increases water affinity",
        "impact_on_biodegradability": "+",
        "typical_range": [0, 20],
        "source": "rdkit",
        "unit": "count",
    },

    # ── Aromaticity & unsaturation ─────────────────────────────────────────
    "NumAromaticRings": {
        "aliases": ["nAromRings", "aromatic_rings", "nAr", "aromatic_ring_count", "nArRing"],
        "category": "aromaticity",
        "interpretation": "Number of aromatic rings — increases persistence, reduces biodegradability",
        "impact_on_biodegradability": "-",
        "typical_range": [0, 10],
        "source": "rdkit",
        "unit": "count",
    },
    "NumAromaticAtoms": {
        "aliases": ["nAromAtoms", "aromatic_atoms"],
        "category": "aromaticity",
        "interpretation": "Number of aromatic atoms — correlates with aromatic ring count",
        "impact_on_biodegradability": "-",
        "typical_range": [0, 50],
        "source": "rdkit",
        "unit": "count",
    },
    "FractionCSP3": {
        "aliases": ["fragC", "frac_sp3", "FractionSP3", "sp3_fraction"],
        "category": "saturation",
        "interpretation": "Fraction of carbon atoms that are sp3 hybridized — higher = more saturated",
        "impact_on_biodegradability": "ambiguous",
        "typical_range": [0, 1],
        "source": "rdkit",
        "unit": "fraction",
    },
    "NumRotatableBonds": {
        "aliases": ["nRotB", "RotBonds", "rotatable_bonds", "nRot"],
        "category": "flexibility",
        "interpretation": "Number of rotatable bonds — higher = more molecular flexibility",
        "impact_on_biodegradability": "+",
        "typical_range": [0, 30],
        "source": "rdkit",
        "unit": "count",
    },
    "NumSaturatedRings": {
        "aliases": ["nSatRings", "saturated_rings", "nSatRing"],
        "category": "structure",
        "interpretation": "Number of saturated (non-aromatic) rings",
        "impact_on_biodegradability": "ambiguous",
        "typical_range": [0, 8],
        "source": "rdkit",
        "unit": "count",
    },

    # ── Electronic descriptors ─────────────────────────────────────────────
    "MaxEigenvalue": {
        "aliases": ["SpMax_L", "SpMax_L1", "lambda_max", "LapMaxEig"],
        "category": "topological",
        "interpretation": "Largest eigenvalue of the Laplace matrix — higher = more branching/complexity",
        "impact_on_biodegradability": "-",
        "typical_range": [0, 10],
        "source": "qsar",
        "unit": "dimensionless",
    },
    "AdjacencyEigenvalue": {
        "aliases": ["SpMax_A", "SpMax_A1", "AdjMaxEig"],
        "category": "topological",
        "interpretation": "Largest eigenvalue of adjacency matrix — higher = more connected structure",
        "impact_on_biodegradability": "-",
        "typical_range": [0, 8],
        "source": "qsar",
        "unit": "dimensionless",
    },
    "BaryszMatrix": {
        "aliases": ["J_Dz", "J_Dz_e", "barysz"],
        "category": "topological",
        "interpretation": "Barysz matrix descriptor — measures molecular branching",
        "impact_on_biodegradability": "ambiguous",
        "typical_range": [0.5, 8],
        "source": "qsar",
        "unit": "dimensionless",
    },

    # ── Ring descriptors ────────────────────────────────────────────────────
    "RingTertiaryC": {
        "aliases": ["nR=Ct", "nRingTertC", "ring_tertiary_carbon"],
        "category": "structural",
        "interpretation": "Number of ring tertiary carbons — indicates branching in rings",
        "impact_on_biodegradability": "-",
        "typical_range": [0, 15],
        "source": "qsar",
        "unit": "count",
    },
    "AromaticNitro": {
        "aliases": ["nArNO2", "aromatic_NO2", "aromatic_nitro_count"],
        "category": "functional_group",
        "interpretation": "Number of aromatic nitro groups — toxic, highly persistent",
        "impact_on_biodegradability": "-",
        "typical_range": [0, 5],
        "source": "qsar",
        "unit": "count",
    },

    # ── Elemental composition ───────────────────────────────────────────────
    "NumOxygen": {
        "aliases": ["nO", "oxygen_count", "OxygenCount", "o_count"],
        "category": "composition",
        "interpretation": "Number of oxygen atoms — higher = more polar, more hydrolysis-prone",
        "impact_on_biodegradability": "+",
        "typical_range": [0, 20],
        "source": "rdkit",
        "unit": "count",
    },
    "NumNitrogen": {
        "aliases": ["nN", "nitrogen_count", "NitrogenCount", "n_count"],
        "category": "composition",
        "interpretation": "Number of nitrogen atoms — can indicate amide/amine groups",
        "impact_on_biodegradability": "+",
        "typical_range": [0, 10],
        "source": "rdkit",
        "unit": "count",
    },
    "NumHalogens": {
        "aliases": ["nX", "NumHalogen", "halogen_count", "nHal"],
        "category": "composition",
        "interpretation": "Number of halogen atoms (F, Cl, Br, I) — increases environmental persistence",
        "impact_on_biodegradability": "-",
        "typical_range": [0, 15],
        "source": "rdkit",
        "unit": "count",
    },
    "NumSulfur": {
        "aliases": ["nS", "sulfur_count", "SulfurCount"],
        "category": "composition",
        "interpretation": "Number of sulfur atoms",
        "impact_on_biodegradability": "ambiguous",
        "typical_range": [0, 8],
        "source": "rdkit",
        "unit": "count",
    },
    "CarbonPct": {
        "aliases": ["C%", "carbon_percentage", "Cpct", "carbon_frac"],
        "category": "composition",
        "interpretation": "Carbon percentage — higher = more hydrocarbon-like",
        "impact_on_biodegradability": "-",
        "typical_range": [0, 100],
        "source": "qsar",
        "unit": "percent",
    },

    # ── Topological indices ─────────────────────────────────────────────────
    "SpectralMoment6": {
        "aliases": ["SM6_L", "SM6", "spectral_moment_6"],
        "category": "topological",
        "interpretation": "6th spectral moment of Laplace matrix — higher = more complex branching",
        "impact_on_biodegradability": "-",
        "typical_range": [0, 10],
        "source": "qsar",
        "unit": "dimensionless",
    },
    "PathCount": {
        "aliases": ["piPC09", "piPC", "molecular_path_count", "path_count"],
        "category": "topological",
        "interpretation": "Molecular multiple path count — measures structural complexity",
        "impact_on_biodegradability": "-",
        "typical_range": [0, 50],
        "source": "qsar",
        "unit": "dimensionless",
    },

    # ── Frequency descriptors (topological distance) ────────────────────────
    "Freq_NN_1": {
        "aliases": ["F01[N-N]", "Freq_N_N_dist1", "f_nn"],
        "category": "topological",
        "interpretation": "Frequency of N-N bonds at topological distance 1",
        "impact_on_biodegradability": "ambiguous",
        "typical_range": [0, 10],
        "source": "qsar",
        "unit": "count",
    },
    "Freq_CN_4": {
        "aliases": ["F04[C-N]", "Freq_C_N_dist4", "f_cn"],
        "category": "topological",
        "interpretation": "Frequency of C-N at topological distance 4 — indicates nitrogen connectivity",
        "impact_on_biodegradability": "+",
        "typical_range": [0, 10],
        "source": "qsar",
        "unit": "count",
    },

    # ── Charge & electronic ─────────────────────────────────────────────────
    "NumChargedAtoms": {
        "aliases": ["nCharged", "charged_atoms", "nCharge"],
        "category": "electronic",
        "interpretation": "Number of formally charged atoms — increases water solubility",
        "impact_on_biodegradability": "+",
        "typical_range": [0, 10],
        "source": "custom",
        "unit": "count",
    },
    "MaxPartialCharge": {
        "aliases": ["MaxPC", "max_partial_charge", "qmax"],
        "category": "electronic",
        "interpretation": "Maximum partial charge — indicates highly polarized regions",
        "impact_on_biodegradability": "ambiguous",
        "typical_range": [-2, 2],
        "source": "rdkit",
        "unit": "electron charge",
    },
    "MinPartialCharge": {
        "aliases": ["MinPC", "min_partial_charge", "qmin"],
        "category": "electronic",
        "interpretation": "Minimum partial charge (most negative)",
        "impact_on_biodegradability": "ambiguous",
        "typical_range": [-2, 2],
        "source": "rdkit",
        "unit": "electron charge",
    },

    # ── Flexibility & rigidity ──────────────────────────────────────────────
    "NumRings": {
        "aliases": ["nRing", "ring_count", "RingCount"],
        "category": "structure",
        "interpretation": "Total number of rings — higher = more rigid structure",
        "impact_on_biodegradability": "-",
        "typical_range": [0, 15],
        "source": "rdkit",
        "unit": "count",
    },
    "NumBridgeheadAtoms": {
        "aliases": ["nBridge", "bridgehead_atoms"],
        "category": "structure",
        "interpretation": "Number of bridgehead atoms (in polycyclic systems) — increases rigidity",
        "impact_on_biodegradability": "-",
        "typical_range": [0, 10],
        "source": "rdkit",
        "unit": "count",
    },
    "NumHeteroatoms": {
        "aliases": ["nHet", "heteroatom_count", "NumHetero"],
        "category": "composition",
        "interpretation": "Number of non-carbon, non-hydrogen atoms — indicates functionality",
        "impact_on_biodegradability": "+",
        "typical_range": [0, 30],
        "source": "rdkit",
        "unit": "count",
    },

    # ── Ester & hydrolysis ──────────────────────────────────────────────────
    "NumEsters": {
        "aliases": ["nEster", "ester_count", "EsterCount"],
        "category": "functional_group",
        "interpretation": "Number of ester groups — susceptible to hydrolysis, increases biodegradability",
        "impact_on_biodegradability": "+",
        "typical_range": [0, 10],
        "source": "custom",
        "unit": "count",
    },
    "NumAmides": {
        "aliases": ["nAmide", "amide_count", "AmideCount"],
        "category": "functional_group",
        "interpretation": "Number of amide groups — susceptible to enzymatic cleavage",
        "impact_on_biodegradability": "+",
        "typical_range": [0, 10],
        "source": "custom",
        "unit": "count",
    },
    "NumHydroxyl": {
        "aliases": ["nOH", "hydroxyl_count", "OHCount"],
        "category": "functional_group",
        "interpretation": "Number of hydroxyl groups — increases water solubility and biodegradability",
        "impact_on_biodegradability": "+",
        "typical_range": [0, 15],
        "source": "custom",
        "unit": "count",
    },
    "NumCarboxyl": {
        "aliases": ["nCOOH", "carboxyl_count", "COOHCount"],
        "category": "functional_group",
        "interpretation": "Number of carboxyl groups — increases water solubility",
        "impact_on_biodegradability": "+",
        "typical_range": [0, 8],
        "source": "custom",
        "unit": "count",
    },
}

# ── QSAR column naming map ─────────────────────────────────────────────────────
# Maps QSAR column positions (0-indexed) to registry names
QSAR_POSITION_MAP = {
    0: "MaxEigenvalue",
    1: "BaryszMatrix",
    2: "NumAtoms",       # technically not nAtoms but a related count
    3: "NumHalogens",    # placeholder
    4: "NumHeteroatoms", # placeholder
    5: None,
    6: None,
    7: "HeavyAtomCount",
    8: "Freq_NN_1",
    9: "Freq_CN_4",
    10: None,
    11: None,
    12: None,
    13: "AdjacencyEigenvalue",
    14: "MaxPartialCharge",
    15: "NumNitrogen",
    16: "SpectralMoment6",
    17: None,
    18: None,
    19: None,
    20: "AromaticNitro",
    21: None,
    22: "NumHalogens",
    23: None,
    24: None,
    25: None,
    26: None,
    27: "CarbonPct",
    28: None,
    29: None,
    30: None,
    31: "NumOxygen",
    32: None,
    33: "MolLogP",
    34: None,
    35: None,
    36: None,
    37: None,
    38: "PathCount",
    39: None,
    40: "RingTertiaryC",
}


def lookup_descriptor(name: str) -> dict | None:
    """Find a descriptor by any known name or alias."""
    name_lower = name.strip().lower()
    if name in DESCRIPTOR_REGISTRY:
        return DESCRIPTOR_REGISTRY[name]
    for canonical, info in DESCRIPTOR_REGISTRY.items():
        if any(alias.lower() == name_lower for alias in info.get("aliases", [])):
            return info
    return None


def describe_descriptor(name: str) -> str:
    """Return a human-readable interpretation of what a descriptor means."""
    info = lookup_descriptor(name)
    if info is None:
        return f"Unknown descriptor '{name}' — no chemical interpretation available"
    impact = info.get("impact_on_biodegradability", "ambiguous")
    impact_str = {
        "+": "Increases biodegradability",
        "-": "Decreases biodegradability",
        "ambiguous": "Ambiguous effect on biodegradability",
    }.get(impact, "Unknown effect")
    return (
        f"{name}: {info['interpretation']}. "
        f"{impact_str}. "
        f"Category: {info['category']}."
    )


def get_category(name: str) -> str:
    info = lookup_descriptor(name)
    return info["category"] if info else "unknown"


def get_impact(name: str) -> str:
    info = lookup_descriptor(name)
    return info["impact_on_biodegradability"] if info else "unknown"


def get_registered_names() -> list[str]:
    return list(DESCRIPTOR_REGISTRY.keys())


def resolve_aliases(names: list[str]) -> dict[str, str]:
    """Map a list of column names to canonical names. Returns {original: canonical}."""
    resolved = {}
    for name in names:
        canonical = None
        if name in DESCRIPTOR_REGISTRY:
            canonical = name
        else:
            info = lookup_descriptor(name)
            if info:
                for c, i in DESCRIPTOR_REGISTRY.items():
                    if i is info:
                        canonical = c
                        break
        resolved[name] = canonical or name
    return resolved
