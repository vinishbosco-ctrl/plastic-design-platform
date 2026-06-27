"""
generate_dataset.py
-------------------
Generates a realistic synthetic dataset of plastic/polymer materials.
In production, replace this with real datasets from PolyInfo, Polymer Genome, etc.

Each row represents one plastic formulation with:
- Chemical/structural features (inputs to ML)
- Material properties (targets to predict)
"""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

# ── Plastic archetypes ─────────────────────────────────────────────────────────
# Each entry defines the "centre" of a real plastic family in feature space.
# We'll sample around these centres to create a dataset.

PLASTICS = {
    "PET":  dict(bio_based=0, crystallinity=0.35, chain_length=180, polar_groups=2, aromatic_rings=1,  cross_link=0, additive_plasticizer=0, additive_filler=0.1),
    "HDPE": dict(bio_based=0, crystallinity=0.75, chain_length=200, polar_groups=0, aromatic_rings=0,  cross_link=0, additive_plasticizer=0, additive_filler=0.0),
    "LDPE": dict(bio_based=0, crystallinity=0.45, chain_length=150, polar_groups=0, aromatic_rings=0,  cross_link=0, additive_plasticizer=0.1, additive_filler=0.0),
    "PVC":  dict(bio_based=0, crystallinity=0.10, chain_length=130, polar_groups=1, aromatic_rings=0,  cross_link=0, additive_plasticizer=0.3, additive_filler=0.1),
    "PP":   dict(bio_based=0, crystallinity=0.60, chain_length=160, polar_groups=0, aromatic_rings=0,  cross_link=0, additive_plasticizer=0, additive_filler=0.05),
    "PS":   dict(bio_based=0, crystallinity=0.05, chain_length=120, polar_groups=0, aromatic_rings=1,  cross_link=0, additive_plasticizer=0, additive_filler=0.0),
    "PC":   dict(bio_based=0, crystallinity=0.20, chain_length=140, polar_groups=2, aromatic_rings=2,  cross_link=0, additive_plasticizer=0, additive_filler=0.05),
    "Nylon":dict(bio_based=0, crystallinity=0.50, chain_length=170, polar_groups=2, aromatic_rings=0,  cross_link=0, additive_plasticizer=0, additive_filler=0.1),
    "PLA":  dict(bio_based=1, crystallinity=0.37, chain_length=100, polar_groups=2, aromatic_rings=0,  cross_link=0, additive_plasticizer=0.05, additive_filler=0.0),
    "PHA":  dict(bio_based=1, crystallinity=0.55, chain_length=90,  polar_groups=2, aromatic_rings=0,  cross_link=0, additive_plasticizer=0, additive_filler=0.0),
    "PBS":  dict(bio_based=1, crystallinity=0.45, chain_length=110, polar_groups=2, aromatic_rings=0,  cross_link=0, additive_plasticizer=0.05, additive_filler=0.0),
    "TPS":  dict(bio_based=1, crystallinity=0.20, chain_length=80,  polar_groups=3, aromatic_rings=0,  cross_link=0, additive_plasticizer=0.2, additive_filler=0.0),
    "Cellulose":dict(bio_based=1,crystallinity=0.65,chain_length=300,polar_groups=3,aromatic_rings=0, cross_link=1, additive_plasticizer=0.1, additive_filler=0.0),
}

# ── Property simulation formulas ───────────────────────────────────────────────
# These are simplified physics-inspired relationships, not exact science.
# They create realistic-looking correlations for ML to learn.

def simulate_properties(row, noise=0.08):
    cl  = row["chain_length"]        # 80–300
    cr  = row["crystallinity"]       # 0–1
    pg  = row["polar_groups"]        # 0–3
    ar  = row["aromatic_rings"]      # 0–2
    xl  = row["cross_link"]          # 0 or 1
    bio = row["bio_based"]           # 0 or 1
    plas= row["additive_plasticizer"]# 0–0.3
    fill= row["additive_filler"]     # 0–0.15

    def jitter(x, frac=noise):
        return x * (1 + np.random.normal(0, frac))

    # Tensile strength (MPa): crystallinity & chain length help; plasticizer hurts
    tensile = jitter(10 + 60*cr + 0.3*cl + 20*ar - 30*plas + 15*xl)
    tensile = np.clip(tensile, 5, 200)

    # Density (g/cm³): aromatic rings increase density; bio-based slightly lower
    density = jitter(0.85 + 0.3*cr + 0.15*ar + 0.05*pg - 0.05*bio + 0.1*fill)
    density = np.clip(density, 0.8, 1.5)

    # Elongation at break (%): plasticizer increases; crystallinity decreases
    elongation = jitter(5 + 400*plas - 200*cr + 50*xl + 20*pg)
    elongation = np.clip(elongation, 2, 500)

    # Glass transition temp (°C): chain length + aromatic rings increase Tg
    tg = jitter(-40 + 0.6*cl + 30*ar + 20*pg - 50*plas - 30*bio)
    tg = np.clip(tg, -60, 200)

    # Thermal stability = melting point proxy (°C)
    tm = jitter(80 + 80*cr + 0.5*cl + 20*ar - 30*bio + 10*xl)
    tm = np.clip(tm, 60, 350)

    # Oxygen permeability (cc·mm/m²·day): high crystallinity = less permeable
    o2_perm = jitter(100 - 80*cr + 30*pg + 20*(1-bio))
    o2_perm = np.clip(o2_perm, 1, 200)

    # Biodegradability score (0–1): bio_based matters most; polar groups help
    biodeg = jitter(0.05 + 0.55*bio + 0.15*pg/3 - 0.2*cr - 0.1*ar + 0.05*(1-xl))
    biodeg = np.clip(biodeg, 0, 1)

    # Environmental impact score (0–10, lower = better)
    # Fossil-based plastics score worse; halogenated (PVC-like) even worse
    env_impact = jitter(8 - 5*bio + 2*ar - 1*pg + 3*plas - 2*biodeg)
    env_impact = np.clip(env_impact, 0, 10)

    # Sustainability score (0–100, higher = better)
    sustainability = jitter(10 + 50*bio + 30*biodeg - 10*env_impact/10 + 5*pg)
    sustainability = np.clip(sustainability, 0, 100)

    return {
        "tensile_strength_mpa": round(tensile, 2),
        "density_g_cm3":        round(density, 3),
        "elongation_pct":       round(elongation, 1),
        "glass_transition_c":   round(tg, 1),
        "melting_point_c":      round(tm, 1),
        "o2_permeability":      round(o2_perm, 2),
        "biodegradability":     round(biodeg, 3),
        "env_impact_score":     round(env_impact, 2),
        "sustainability_score": round(sustainability, 1),
    }


def generate_dataset(n_samples=2000):
    records = []
    plastic_names = list(PLASTICS.keys())
    weights = [1]*len(plastic_names)  # equal sampling

    for i in range(n_samples):
        # Pick a base plastic
        base_name = np.random.choice(plastic_names, p=np.array(weights)/sum(weights))
        base = PLASTICS[base_name].copy()

        # Add small perturbations to simulate formulation variants
        row = {
            "material_id":   f"MAT_{i:04d}",
            "base_plastic":  base_name,
            "bio_based":     int(np.random.random() < (0.9 if base["bio_based"] else 0.05)),
            "crystallinity": np.clip(np.random.normal(base["crystallinity"], 0.08), 0.0, 0.95),
            "chain_length":  np.clip(np.random.normal(base["chain_length"], 20), 50, 400),
            "polar_groups":  np.clip(base["polar_groups"] + np.random.randint(-1,2), 0, 4),
            "aromatic_rings":np.clip(base["aromatic_rings"] + np.random.randint(0,2), 0, 3),
            "cross_link":    int(np.random.random() < (0.8 if base["cross_link"] else 0.05)),
            "additive_plasticizer": np.clip(np.random.normal(base["additive_plasticizer"], 0.05), 0, 0.45),
            "additive_filler":      np.clip(np.random.normal(base["additive_filler"], 0.03), 0, 0.30),
        }

        props = simulate_properties(row)
        record = {**row, **props}
        records.append(record)

    df = pd.DataFrame(records)
    return df


if __name__ == "__main__":
    out_dir = Path(__file__).parent
    df = generate_dataset(2000)
    out_path = out_dir / "plastics_dataset.csv"
    df.to_csv(out_path, index=False)
    print(f"✅ Dataset saved: {out_path}")
    print(f"   Shape: {df.shape}")
    print(f"\nSample:\n{df.head(3).to_string()}")
    print(f"\nStats:\n{df.describe().round(2).to_string()}")
