"""
generate_test_data.py
---------------------
Generate large fabricated molecular descriptor CSV files for testing.

Usage:
    python3 generate_test_data.py                     # 3000 rows, all 5 files
    python3 generate_test_data.py --rows 5000          # custom row count
    python3 generate_test_data.py --type partial       # only partial set
"""

import argparse
import csv
import random
from pathlib import Path

import numpy as np

BASE = Path(__file__).parent


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def generate_row_41():
    """Generate a realistic row of 41 QSAR descriptor values + RB/NRB label."""
    sp_max_l = random.uniform(1.0, 6.5)
    j_dz_e = random.uniform(0.3, 5.5)
    n_atoms = random.randint(10, 60)
    n_halogens = random.randint(0, 6)
    n_hetero = random.randint(0, 8)
    d5 = random.uniform(0, 2)
    d6 = random.uniform(0, 2)
    n_heavy = random.randint(8, 50)
    f_nn = random.randint(0, 5)
    f_cn = random.randint(0, 5)
    d10 = random.uniform(0, 1)
    d11 = random.uniform(0, 1)
    d12 = random.uniform(0, 1)
    sp_max_a = random.uniform(0.5, 4.5)
    sp_pos_b = random.uniform(0, 15)
    n_nitrogen = random.randint(0, 6)
    sm6_l = random.uniform(0, 3)
    d17 = random.uniform(0, 2)
    d18 = random.uniform(0, 2)
    d19 = random.uniform(0, 2)
    n_ar_no2 = random.randint(0, 3)
    d21 = random.uniform(0, 2)
    n_halogens_2 = random.randint(0, 5)
    d23 = random.uniform(0, 1)
    d24 = random.uniform(0, 1)
    d25 = random.uniform(0, 1)
    d26 = random.uniform(0, 1)
    c_pct = random.uniform(-0.5, 1.0)
    d28 = random.uniform(0, 1)
    d29 = random.uniform(0, 1)
    d30 = random.uniform(0, 1)
    n_oxygen = random.randint(0, 10)
    d32 = random.uniform(0, 1)
    mlogp = random.uniform(-2, 6)
    d34 = random.uniform(0, 1)
    d35 = random.uniform(0, 2)
    d36 = random.uniform(0, 2)
    d37 = random.uniform(0, 2)
    pi_pc09 = random.uniform(0, 20)
    d39 = random.uniform(0, 1)
    n_ring_ct = random.randint(0, 5)

    # Heuristic label: RB if oxygen-rich, polar, low halogen/nitro
    rb_score = (
        n_oxygen * 1.5
        + n_hetero * 0.5
        + f_cn * 0.3
        - n_halogens * 1.2
        - n_ar_no2 * 1.5
        - n_ring_ct * 0.3
        + (5 - mlogp if mlogp < 3 else -mlogp * 0.5)
    )
    label = "RB" if rb_score > 1.5 else "NRB"

    return [
        round(sp_max_l, 4), round(j_dz_e, 4), n_atoms, n_halogens, n_hetero,
        round(d5, 4), round(d6, 4), n_heavy, f_nn, f_cn,
        round(d10, 4), round(d11, 4), round(d12, 4),
        round(sp_max_a, 4), round(sp_pos_b, 4), n_nitrogen,
        round(sm6_l, 4), round(d17, 4), round(d18, 4), round(d19, 4),
        n_ar_no2, round(d21, 4), n_halogens_2,
        round(d23, 4), round(d24, 4), round(d25, 4), round(d26, 4),
        round(c_pct, 4), round(d28, 4), round(d29, 4), round(d30, 4),
        n_oxygen, round(d32, 4), round(mlogp, 4), round(d34, 4),
        round(d35, 4), round(d36, 4), round(d37, 4),
        round(pi_pc09, 4), round(d39, 4), n_ring_ct,
        label,
    ]


def generate_row_partial():
    """Generate a row with only 5 named descriptors."""
    return {
        "MolLogP": round(random.uniform(-2, 6), 4),
        "TPSA": round(random.uniform(0, 200), 2),
        "NumHDonors": random.randint(0, 5),
        "NumHAcceptors": random.randint(0, 10),
        "HeavyAtomCount": random.randint(8, 50),
        "FractionCSp3": round(random.uniform(0, 1), 3),
    }


def generate_row_rdkit():
    """Generate a row with RDKit-style named descriptors."""
    return {
        "MolWt": round(random.uniform(50, 500), 2),
        "MolLogP": round(random.uniform(-2, 6), 4),
        "TPSA": round(random.uniform(0, 200), 2),
        "NumHDonors": random.randint(0, 5),
        "NumHAcceptors": random.randint(0, 10),
        "HeavyAtomCount": random.randint(8, 50),
        "NumRotatableBonds": random.randint(0, 15),
        "NumAromaticRings": random.randint(0, 4),
        "FractionCSp3": round(random.uniform(0, 1), 3),
        "NumSaturatedRings": random.randint(0, 3),
        "RingCount": random.randint(0, 6),
        "NumHeteroatoms": random.randint(0, 8),
        "NumHalogenAtoms": random.randint(0, 5),
        "NumOxygenAtoms": random.randint(0, 10),
        "NumNitrogenAtoms": random.randint(0, 6),
    }


def write_csv_41(path, n):
    """Write a 41-column CSV with header."""
    headers = [
        "MaxEigenvalue", "BaryszMatrix", "NumAtoms", "NumHalogens", "NumHeteroatoms",
        "desc_5", "desc_6", "HeavyAtomCount", "Freq_NN_1", "Freq_CN_4",
        "desc_10", "desc_11", "desc_12", "AdjacencyEigenvalue", "MaxPartialCharge",
        "NumNitrogen", "SpectralMoment6", "desc_17", "desc_18", "desc_19",
        "AromaticNitro", "desc_21", "NumHalogens_2", "desc_23", "desc_24",
        "desc_25", "desc_26", "CarbonPct", "desc_28", "desc_29",
        "desc_30", "NumOxygen", "desc_32", "MolLogP", "desc_34",
        "desc_35", "desc_36", "desc_37", "PathCount", "desc_39",
        "RingTertiaryC", "label",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(headers)
        for _ in range(n):
            writer.writerow(generate_row_41())
    print(f"  Wrote {n} rows → {path.name}")


def write_csv_partial(path, n):
    """Write a partial named-descriptor CSV."""
    headers = ["MolLogP", "TPSA", "NumHDonors", "NumHAcceptors", "HeavyAtomCount", "FractionCSp3"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers, delimiter=";")
        writer.writeheader()
        for _ in range(n):
            writer.writerow(generate_row_partial())
    print(f"  Wrote {n} rows → {path.name}")


def write_csv_rdkit(path, n):
    """Write an RDKit-style named descriptor CSV."""
    headers = [
        "MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors",
        "HeavyAtomCount", "NumRotatableBonds", "NumAromaticRings", "FractionCSp3",
        "NumSaturatedRings", "RingCount", "NumHeteroatoms", "NumHalogenAtoms",
        "NumOxygenAtoms", "NumNitrogenAtoms",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers, delimiter=";")
        writer.writeheader()
        for _ in range(n):
            writer.writerow(generate_row_rdkit())
    print(f"  Wrote {n} rows → {path.name}")


def write_csv_noheader(path, n):
    """Write a 41-column CSV without header row (original biodeg format)."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        for _ in range(n):
            writer.writerow(generate_row_41())
    print(f"  Wrote {n} rows → {path.name} (no header)")


def main():
    parser = argparse.ArgumentParser(description="Generate test descriptor CSV files")
    parser.add_argument("--rows", type=int, default=3000, help="Number of rows per file (default: 3000)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--type", choices=["all", "41", "partial", "rdkit", "noheader"], default="all")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    n = args.rows
    print(f"\nGenerating {n} rows of fabricated molecular descriptor data...\n")

    types_to_gen = ["41", "partial", "rdkit", "noheader"] if args.type == "all" else [args.type]
    for t in types_to_gen:
        if t == "41":
            write_csv_41(BASE / f"test_41col_{n}.csv", n)
        elif t == "partial":
            write_csv_partial(BASE / f"test_partial_{n}.csv", n)
        elif t == "rdkit":
            write_csv_rdkit(BASE / f"test_rdkit_{n}.csv", n)
        elif t == "noheader":
            write_csv_noheader(BASE / f"test_noheader_{n}.csv", n)

    print("\nDone. Test with:")
    print(f"  curl -X POST -F \"file=@test_41col_{n}.csv\" -F \"separator=;\" http://localhost:5050/api/predict/qsar")


if __name__ == "__main__":
    main()
