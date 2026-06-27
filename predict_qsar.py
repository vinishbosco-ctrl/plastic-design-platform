"""
predict_qsar.py
---------------
CLI tool to predict biodegradability using the QSAR-trained model.
Supports any CSV with any descriptor columns (not just 41-column).
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np

BASE = Path(__file__).parent
MODELS = BASE / "models"

sys.path.insert(0, str(BASE))
from utils.feature_pipeline import DescriptorAligner, load_descriptor_csv
from utils.explainer import PredictionExplainer


def load_model():
    model = joblib.load(MODELS / "model_qsar_classifier.pkl")
    threshold = 0.5
    thr_path = MODELS / "qsar_threshold.json"
    if thr_path.exists():
        with open(thr_path) as f:
            threshold = json.load(f).get("threshold", 0.5)

    aligner = DescriptorAligner()
    aligner_path = MODELS / "descriptor_aligner.json"
    if aligner_path.exists():
        aligner.load(aligner_path)

    with open(MODELS / "qsar_threshold.json") as f:
        meta = json.load(f)
    feature_names = meta.get("feature_names", [])

    return aligner, model, feature_names, threshold


def predict_csv(aligner, model, feature_names, threshold, csv_path, sep=";"):
    df, y = load_descriptor_csv(csv_path, sep=sep)
    X_aligned = aligner.transform(df)
    probs = model.predict_proba(X_aligned)[:, 1]
    preds = (probs >= threshold).astype(int)
    results = []
    for i in range(len(probs)):
        label = "RB" if preds[i] == 1 else "NRB"
        results.append((label, float(probs[i])))
    return results


def predict_single(aligner, model, feature_names, threshold, descriptors: list[float] | list[str] | dict):
    import pandas as pd
    if isinstance(descriptors, dict):
        df = pd.DataFrame([descriptors])
    elif isinstance(descriptors, (list, tuple)) and all(isinstance(v, str) for v in descriptors):
        return None, 0.0
    else:
        vals = [float(v) for v in descriptors]
        df = pd.DataFrame([vals], columns=feature_names[:len(vals)] if feature_names else None)
    X = aligner.transform(df)
    prob = float(model.predict_proba(X)[0, 1])
    pred = 1 if prob >= threshold else 0
    return ("RB" if pred == 1 else "NRB", prob)


def main():
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python predict_qsar.py <csv_path>          # batch predict CSV")
        print("  python predict_qsar.py interactive         # interactive mode")
        return

    aligner, model, feature_names, threshold = load_model()
    print(f"  Threshold: {threshold:.4f}")
    print(f"  Features:  {len(feature_names)}")

    if sys.argv[1] == "interactive":
        print("Enter descriptor values as comma-separated numbers:")
        line = input("> ")
        vals = [float(x) for x in line.strip().split(",")]
        label, prob = predict_single(aligner, model, feature_names, threshold, vals)
        if label:
            print(f"Prediction: {label}  (probability: {prob:.4f}, thr={threshold:.4f})")
    else:
        csv_path = Path(sys.argv[1])
        if not csv_path.exists():
            print(f"File not found: {csv_path}")
            return
        results = predict_csv(aligner, model, feature_names, threshold, csv_path)
        labels = [r[0] for r in results]
        n_rb = labels.count("RB")
        n_nrb = labels.count("NRB")
        print(f"Total: {len(results)}  RB: {n_rb}  NRB: {n_nrb}")
        for i, (label, prob) in enumerate(results[:20]):
            print(f"  {i:>4}: {label}  (p={prob:.4f})")
        if len(results) > 20:
            print(f"  ... and {len(results) - 20} more")


if __name__ == "__main__":
    main()
