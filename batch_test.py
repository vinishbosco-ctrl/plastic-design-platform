#!/usr/bin/env python3
"""
batch_test.py
─────────────
Batch-test the PolyMind prediction API against the QSAR Biodegradation dataset.

Reads a semicolon-separated CSV (no headers) with 41 molecular descriptors + 1 label
column (RB/NRB), maps descriptors to the platform's 8 base features, sends each row
to the running Flask API, and compares predicted vs actual biodegradability.

Usage:
    python3 batch_test.py [path/to/biodeg.csv] [--limit N] [--threshold 0.5]
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# ── ANSI colour helpers ──────────────────────────────────────────────────────

BOLD      = "\033[1m"
DIM       = "\033[2m"
RESET     = "\033[0m"
GREEN     = "\033[92m"
RED       = "\033[91m"
YELLOW    = "\033[93m"
CYAN      = "\033[96m"
MAGENTA   = "\033[95m"
WHITE     = "\033[97m"
BG_GREEN  = "\033[42m"
BG_RED    = "\033[41m"
BG_CYAN   = "\033[46m"
BG_YELLOW = "\033[43m"

# ── QSAR column names (for reference) ────────────────────────────────────────
# The QSAR biodegradation dataset has 41 numerical molecular descriptors
# followed by 1 label column (RB = Readily Biodegradable, NRB = Not Readily
# Biodegradable).  See Mansouri et al. (2013).
#
# Key columns (0-indexed):
#   0  SpMax_L          Largest eigenvalue of Laplace matrix
#   1  J_Dz(e)          Barysz matrix descriptor
#   2  nHM              Number of heavy atoms
#   ... (full list omitted for brevity)
#   7  nHM              Number of heavy atoms (range ~0-60)
#   8  F01[N-N]         Frequency of N-N at topological distance 1
#   9  F04[C-N]         Frequency of C-N at topological distance 4
#  13  SpMax_A          Largest eigenvalue of adjacency matrix
#  14  SpPosA_B(p)      Spectral positive adjacency
#  15  nN               Number of nitrogen atoms
#  16  SM6_L            Spectral moment 6 of Laplace matrix
#  20  nArNO2           Number of aromatic NO2 groups
#  22  nX               Number of halogens
#  27  C%               Carbon percentage
#  31  nO               Number of oxygen atoms
#  33  MLOGP            Moriguchi LogP
#  38  piPC09           Molecular multiple path count
#  40  nR=Ct            Number of ring tertiary C

API_URL = "http://localhost:5050/api/predict"

DEFAULT_CSV = "/Users/VinishBosco/Downloads/biodeg.csv"
RESULTS_DIR = Path("/Users/VinishBosco/Documents/plastic-design-platform 2/data")
RESULTS_CSV = RESULTS_DIR / "batch_results.csv"


# ── Heuristic QSAR → Platform feature mapping ────────────────────────────────

def map_qsar_to_features(row: list[float]) -> dict:
    """
    Map 41 QSAR molecular descriptors to the platform's 8 base features.

    This is an approximate heuristic mapping — the QSAR descriptors are
    topological / electronic indices while the platform features are
    physical / formulation parameters.  The goal is to generate plausible
    inputs that exercise the full prediction pipeline.

    Platform features and their expected ranges:
        bio_based               0 or 1
        crystallinity           0.0 – 1.0
        chain_length            50 – 400
        polar_groups            0 – 5
        aromatic_rings          0 – 4
        cross_link              0 – 3
        additive_plasticizer    0.0 – 0.5
        additive_filler         0.0 – 0.5
    """

    # Helper: clamp value into [lo, hi]
    def clamp(v, lo, hi):
        return max(lo, min(hi, v))

    # ── Unpack key descriptors ────────────────────────────────────────────
    sp_max_l   = row[0]   # SpMax_L (typically 1–6)
    j_dz_e     = row[1]   # Barysz matrix (typically 0.5–5)
    n_heavy    = row[7]   # nHM – number of heavy atoms (0–60)
    f_nn       = row[8]   # F01[N-N]
    f_cn       = row[9]   # F04[C-N]
    sp_max_a   = row[13]  # SpMax_A – adjacency spectral max (~0–4)
    sp_pos_b   = row[14]  # SpPosA_B(p) (~0–15)
    n_nitrogen = row[15]  # nN – count of nitrogen atoms
    sm6_l      = row[16]  # Spectral moment 6 Laplace
    n_ar_no2   = row[20]  # nArNO2 – aromatic nitro groups
    n_halogen  = row[22]  # nX – number of halogens
    c_pct      = row[27]  # C% – carbon percentage (-1 to 1 normalised)
    n_oxygen   = row[31]  # nO – number of oxygen atoms
    mlogp      = row[33] if len(row) > 33 else 0.0  # Moriguchi LogP
    pi_pc09    = row[38] if len(row) > 38 else 0.0  # mol multiple path count
    n_ring_ct  = row[40] if len(row) > 40 else 0.0  # nR=Ct ring tert C

    # ── bio_based ─────────────────────────────────────────────────────────
    # Heuristic: molecules with higher oxygen content and lower halogen/nitro
    # content are more likely to be bio-based in character.
    oxygen_ratio = n_oxygen / max(n_heavy, 1)
    bio_score = oxygen_ratio * 3 - n_halogen * 0.5 - n_ar_no2 * 0.5
    bio_based = 1 if bio_score > 0.3 else 0

    # ── crystallinity ─────────────────────────────────────────────────────
    # Heuristic: higher spectral symmetry (SpMax_L) and lower branching
    # suggest more orderly packing → higher crystallinity.
    crystallinity = clamp(sp_max_l / 6.0, 0.05, 0.95)

    # ── chain_length ──────────────────────────────────────────────────────
    # Map heavy atom count (0–60) → chain_length (50–400).
    chain_length = clamp(50 + n_heavy * 5.83, 50, 400)

    # ── polar_groups ──────────────────────────────────────────────────────
    # Combine oxygen count, nitrogen count, and C-N frequency.
    polar_raw = n_oxygen * 0.5 + n_nitrogen * 0.8 + f_cn * 0.3
    polar_groups = clamp(round(polar_raw, 1), 0, 5)

    # ── aromatic_rings ────────────────────────────────────────────────────
    # Use spectral adjacency max and aromatic-related descriptors.
    arom_raw = sp_max_a / 3.5 * 2 + n_ar_no2 + n_ring_ct * 0.5
    aromatic_rings = clamp(round(arom_raw), 0, 4)

    # ── cross_link ────────────────────────────────────────────────────────
    # Use molecular path complexity and branching indicators.
    cross_raw = pi_pc09 / 15.0 * 3 + f_nn * 0.5
    cross_link = clamp(round(cross_raw, 1), 0, 3)

    # ── additive_plasticizer ──────────────────────────────────────────────
    # Lower LogP (more polar/water-soluble) correlates with plasticiser use.
    plast_raw = clamp((3.0 - mlogp) / 8.0, 0.0, 0.5)
    additive_plasticizer = round(plast_raw, 3)

    # ── additive_filler ───────────────────────────────────────────────────
    # Higher carbon percentage and complexity hint at filler content.
    fill_raw = clamp((c_pct + 1) / 4.0 * 0.3 + sm6_l / 2.0 * 0.1, 0.0, 0.5)
    additive_filler = round(fill_raw, 3)

    return {
        "bio_based":             bio_based,
        "crystallinity":         round(crystallinity, 3),
        "chain_length":          round(chain_length, 1),
        "polar_groups":          round(polar_groups, 1),
        "aromatic_rings":        int(aromatic_rings),
        "cross_link":            round(cross_link, 1),
        "additive_plasticizer":  additive_plasticizer,
        "additive_filler":       additive_filler,
    }


# ── Progress bar ──────────────────────────────────────────────────────────────

def progress_bar(current: int, total: int, width: int = 40, extra: str = ""):
    pct = current / total
    filled = int(width * pct)
    bar = "█" * filled + "░" * (width - filled)
    sys.stdout.write(
        f"\r  {CYAN}[{bar}]{RESET} {current}/{total} "
        f"({pct:.0%}) {DIM}{extra}{RESET}"
    )
    sys.stdout.flush()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Batch-test PolyMind API against QSAR Biodegradation dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 batch_test.py                          # default dataset path
  python3 batch_test.py /path/to/biodeg.csv
  python3 batch_test.py --limit 100              # only first 100 rows
  python3 batch_test.py --threshold 0.6           # custom biodeg cutoff
        """,
    )
    parser.add_argument(
        "csv_file",
        nargs="?",
        default=DEFAULT_CSV,
        help=f"Path to semicolon-separated CSV (default: {DEFAULT_CSV})",
    )
    parser.add_argument(
        "--limit", "-n",
        type=int,
        default=None,
        help="Only test the first N rows (default: all)",
    )
    parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=0.5,
        help="Biodegradability cutoff: > threshold → RB (default: 0.5)",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=API_URL,
        help=f"API endpoint URL (default: {API_URL})",
    )
    args = parser.parse_args()

    # ── Banner ────────────────────────────────────────────────────────────
    print()
    print(f"  {BOLD}{CYAN}╔══════════════════════════════════════════════════════════╗{RESET}")
    print(f"  {BOLD}{CYAN}║    🧪  PolyMind — Batch Biodegradation Tester  🧪       ║{RESET}")
    print(f"  {BOLD}{CYAN}╚══════════════════════════════════════════════════════════╝{RESET}")
    print()

    # ── Read CSV ──────────────────────────────────────────────────────────
    csv_path = Path(args.csv_file)
    if not csv_path.exists():
        print(f"  {RED}✘ File not found: {csv_path}{RESET}")
        sys.exit(1)

    print(f"  {BOLD}Dataset:{RESET}     {csv_path}")

    rows = []
    labels = []
    with open(csv_path, newline="") as f:
        reader = csv.reader(f, delimiter=";")
        for line in reader:
            if not line or len(line) < 42:
                continue
            nums = [float(x) for x in line[:41]]
            label = line[41].strip()
            rows.append(nums)
            labels.append(label)

    total_available = len(rows)
    if args.limit and args.limit < total_available:
        rows = rows[: args.limit]
        labels = labels[: args.limit]

    total = len(rows)
    print(f"  {BOLD}Rows loaded:{RESET}  {total_available}  (testing {total})")
    print(f"  {BOLD}Threshold:{RESET}   {args.threshold}")
    print(f"  {BOLD}API URL:{RESET}     {args.url}")
    print()

    # ── Check API health ──────────────────────────────────────────────────
    try:
        probe = requests.get(args.url.replace("/api/predict", "/api/metadata"), timeout=5)
        if probe.status_code != 200:
            raise ConnectionError(f"HTTP {probe.status_code}")
        print(f"  {GREEN}✔ API is reachable{RESET}")
    except Exception as e:
        print(f"  {RED}✘ Cannot reach API at {args.url}: {e}{RESET}")
        print(f"  {YELLOW}  → Make sure the Flask server is running (python run.py){RESET}")
        sys.exit(1)

    # ── Send predictions ──────────────────────────────────────────────────
    print()
    print(f"  {BOLD}Sending predictions …{RESET}")
    print()

    results = []          # list of dicts for the results CSV
    y_true = []           # actual labels: 1=RB, 0=NRB
    y_pred = []           # predicted labels: 1=RB, 0=NRB
    y_scores = []         # raw biodeg scores
    errors = 0
    t_start = time.time()

    for i, (row, label) in enumerate(zip(rows, labels)):
        features = map_qsar_to_features(row)

        try:
            resp = requests.post(args.url, json=features, timeout=15)
            data = resp.json()

            if resp.status_code != 200 or "error" in data:
                errors += 1
                progress_bar(i + 1, total, extra=f"{RED}ERR{RESET}")
                results.append({
                    "index": i,
                    "actual_label": label,
                    "predicted_label": "ERROR",
                    "biodeg_score": None,
                    "error": data.get("error", f"HTTP {resp.status_code}"),
                    **features,
                })
                continue

            preds = data.get("predictions", {})
            biodeg_score = preds.get("biodegradability", 0.0)

            actual = 1 if label == "RB" else 0
            predicted = 1 if biodeg_score > args.threshold else 0
            pred_label = "RB" if predicted == 1 else "NRB"

            y_true.append(actual)
            y_pred.append(predicted)
            y_scores.append(biodeg_score)

            results.append({
                "index": i,
                "actual_label": label,
                "predicted_label": pred_label,
                "biodeg_score": round(biodeg_score, 4),
                **features,
            })

        except requests.exceptions.RequestException as e:
            errors += 1
            results.append({
                "index": i,
                "actual_label": label,
                "predicted_label": "ERROR",
                "biodeg_score": None,
                "error": str(e),
                **features,
            })

        progress_bar(i + 1, total, extra=f"{errors} errors" if errors else "")

    elapsed = time.time() - t_start
    print()
    print()
    print(f"  {GREEN}✔ Done in {elapsed:.1f}s ({total / elapsed:.0f} req/s){RESET}")

    # ── Metrics ───────────────────────────────────────────────────────────
    if not y_true:
        print(f"\n  {RED}✘ No successful predictions to analyse.{RESET}")
        sys.exit(1)

    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)

    acc   = accuracy_score(y_true_arr, y_pred_arr)
    prec  = precision_score(y_true_arr, y_pred_arr, zero_division=0)
    rec   = recall_score(y_true_arr, y_pred_arr, zero_division=0)
    f1    = f1_score(y_true_arr, y_pred_arr, zero_division=0)
    cm    = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])

    tn, fp, fn, tp = cm.ravel()

    n_rb  = int(y_true_arr.sum())
    n_nrb = int(len(y_true_arr) - n_rb)

    # ── Summary report ────────────────────────────────────────────────────
    print()
    print(f"  {BOLD}{CYAN}┌──────────────────────────────────────────────────────────┐{RESET}")
    print(f"  {BOLD}{CYAN}│              📊  BATCH TEST RESULTS                      │{RESET}")
    print(f"  {BOLD}{CYAN}└──────────────────────────────────────────────────────────┘{RESET}")
    print()
    print(f"  {BOLD}Total molecules tested:{RESET}  {total}")
    print(f"  {BOLD}Successful predictions:{RESET} {len(y_true)}")
    print(f"  {BOLD}API errors:{RESET}             {errors}")
    print(f"  {BOLD}Label distribution:{RESET}     {GREEN}{n_rb} RB{RESET}  /  {RED}{n_nrb} NRB{RESET}")
    print(f"  {BOLD}Threshold:{RESET}              {args.threshold}")
    print()

    # Colour-code accuracy
    acc_colour = GREEN if acc >= 0.7 else (YELLOW if acc >= 0.5 else RED)

    print(f"  {BOLD}── Performance Metrics ──────────────────────{RESET}")
    print(f"  {BOLD}Accuracy :{RESET}  {acc_colour}{acc:.4f}{RESET}  ({acc*100:.1f}%)")
    print(f"  {BOLD}Precision:{RESET}  {prec:.4f}")
    print(f"  {BOLD}Recall   :{RESET}  {rec:.4f}")
    print(f"  {BOLD}F1 Score :{RESET}  {f1:.4f}")
    print()

    # Confusion matrix
    print(f"  {BOLD}── Confusion Matrix ────────────────────────{RESET}")
    print(f"                     {BOLD}Predicted{RESET}")
    print(f"                   {DIM}NRB      RB{RESET}")
    print(f"  {BOLD}Actual NRB{RESET}   {BG_GREEN}{BOLD} {tn:>5} {RESET}   {BG_RED}{BOLD} {fp:>5} {RESET}")
    print(f"  {BOLD}Actual RB {RESET}   {BG_RED}{BOLD} {fn:>5} {RESET}   {BG_GREEN}{BOLD} {tp:>5} {RESET}")
    print()
    print(f"  {DIM}TN={tn}  FP={fp}  FN={fn}  TP={tp}{RESET}")
    print()

    # ── Example predictions (first 10) ───────────────────────────────────
    n_examples = min(10, len(results))
    print(f"  {BOLD}── Example Predictions (first {n_examples}) ──────────────{RESET}")
    print(f"  {DIM}{'#':>4}  {'Actual':>8}  {'Pred':>8}  {'Score':>8}  {'Match':>6}{RESET}")
    print(f"  {DIM}{'─'*42}{RESET}")

    for r in results[:n_examples]:
        idx   = r["index"]
        act   = r["actual_label"]
        pred  = r["predicted_label"]
        score = r["biodeg_score"]
        if score is None:
            score_str = "  ERR  "
            match_str = f"{RED}✘{RESET}"
        else:
            score_str = f"{score:>8.4f}"
            match = act == pred
            match_str = f"{GREEN}✔{RESET}" if match else f"{RED}✘{RESET}"
        act_c  = GREEN if act == "RB" else RED
        pred_c = GREEN if pred == "RB" else (RED if pred == "NRB" else YELLOW)
        print(
            f"  {idx:>4}  {act_c}{act:>8}{RESET}  "
            f"{pred_c}{pred:>8}{RESET}  {score_str}  {match_str:>6}"
        )

    print()

    # ── Save results CSV ──────────────────────────────────────────────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(RESULTS_CSV, index=False)
    print(f"  {GREEN}✔ Results saved to {RESULTS_CSV}{RESET}")
    print()

    # ── Score distribution summary ────────────────────────────────────────
    if y_scores:
        scores_arr = np.array(y_scores)
        print(f"  {BOLD}── Biodeg Score Distribution ───────────────{RESET}")
        print(f"  {BOLD}Min  :{RESET}  {scores_arr.min():.4f}")
        print(f"  {BOLD}Max  :{RESET}  {scores_arr.max():.4f}")
        print(f"  {BOLD}Mean :{RESET}  {scores_arr.mean():.4f}")
        print(f"  {BOLD}Stdev:{RESET}  {scores_arr.std():.4f}")

        # Histogram-ish buckets
        bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        counts, _ = np.histogram(scores_arr, bins=bins)
        max_count = max(counts) if max(counts) > 0 else 1
        print()
        print(f"  {BOLD}  Score Range    Count   Histogram{RESET}")
        for j in range(len(counts)):
            lo, hi = bins[j], bins[j + 1]
            c = counts[j]
            bar_len = int(c / max_count * 30)
            bar_char = "█" * bar_len
            colour = GREEN if lo >= args.threshold else RED
            print(f"  {colour}  {lo:.1f}–{hi:.1f}  {RESET}"
                  f"  {c:>5}   {colour}{bar_char}{RESET}")
        print()

    print(f"  {BOLD}{CYAN}════════════════════════════════════════════════════════════{RESET}")
    print(f"  {DIM}Batch test complete.{RESET}")
    print()


if __name__ == "__main__":
    main()
