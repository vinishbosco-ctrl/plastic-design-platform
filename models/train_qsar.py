"""
train_qsar.py
--------------
Dynamic descriptor-aware training pipeline.

Accepts any molecular descriptor dataset (not just 41-column QSAR).
Automatically detects, aligns, and adapts to the available descriptors.
"""

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False

try:
    from sklearn.model_selection import RandomizedSearchCV
    TUNING_AVAILABLE = True
except ImportError:
    TUNING_AVAILABLE = False

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.descriptor_registry import DESCRIPTOR_REGISTRY, describe_descriptor, resolve_aliases
from utils.feature_pipeline import DescriptorAligner, load_descriptor_csv, auto_detect_descriptor_source
from utils.feature_selector import ensemble_feature_selection, select_features_cv
from utils.explainer import PredictionExplainer

try:
    from utils.descriptor_nn import NNTrainer, train_nn_pipeline
    NN_AVAILABLE = True
except ImportError:
    NN_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

warnings.filterwarnings("ignore")

BASE = Path(__file__).parent.parent
MODELS = BASE / "models"
STATIC = BASE / "static" / "img"
MODELS.mkdir(exist_ok=True)
STATIC.mkdir(parents=True, exist_ok=True)


def find_dataset() -> Path | None:
    """Find a descriptor dataset, trying multiple locations."""
    candidates = [
        BASE / "biodeg.csv",
        BASE / "data" / "biodeg.csv",
        BASE / "data" / "qsar.csv",
        Path("/Users/VinishBosco/Documents/BioPlast AI/biodeg.csv"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def parse_args():
    """Parse command-line arguments."""
    import argparse
    parser = argparse.ArgumentParser(description="Train QSAR biodegradability model")
    parser.add_argument("--quick", action="store_true", help="Fast training with minimal tuning")
    parser.add_argument("--data", type=str, help="Path to descriptor CSV (default: auto-detect)")
    parser.add_argument("--no-smote", action="store_true", help="Skip SMOTE oversampling")
    parser.add_argument("--no-feat-sel", action="store_true", help="Skip feature selection")
    parser.add_argument("--models", type=str, default="all", help="Models to train: all/rf/xgb/gbm/lr/nn")
    return parser.parse_args()


def evaluate(name, model, X_test, y_test, threshold=0.5):
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    print(f"  {name:25s}  Acc={acc:.4f}  Prec={prec:.4f}  Rec={rec:.4f}  F1={f1:.4f}  AUC={auc:.4f}  Thr={threshold:.2f}")
    print(f"  {'':25s}  TN={tn}  FP={fp}  FN={fn}  TP={tp}")
    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "auc": round(auc, 4),
        "threshold": round(threshold, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def find_best_threshold(model, X_val, y_val):
    y_prob = model.predict_proba(X_val)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_val, y_prob)
    f1_scores = 2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1] + 1e-10)
    best_idx = np.argmax(f1_scores)
    return thresholds[best_idx], f1_scores[best_idx]


def train_with_cv(model, X, y, n_splits=5):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    y_prob = cross_val_predict(model, X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    f1 = f1_score(y, y_pred, zero_division=0)
    acc = accuracy_score(y, y_pred)
    auc = roc_auc_score(y, y_prob)
    return {"cv_f1": round(f1, 4), "cv_acc": round(acc, 4), "cv_auc": round(auc, 4)}


def plot_feature_importance(importances, feature_names, title, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    idx = np.argsort(importances)
    top_k = min(20, len(idx))
    idx = idx[-top_k:]
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.Greens(np.linspace(0.3, 0.8, top_k))
    ax.barh([feature_names[i] for i in idx], importances[idx], color=colors, edgecolor="#27AE60")
    ax.set_xlabel("Importance", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"   Feature importance saved → {out_path.name}")


def main():
    args = parse_args()
    print("\n🧬 Dynamic Descriptor-Aware Biodegradability Training")
    print("=" * 60)
    if args.quick:
        print("  Mode: QUICK (reduced tuning, no calibration)")
        print()

    # ── 1. Find and load dataset ───────────────────────────────────────────
    csv_path = Path(args.data) if args.data else find_dataset()
    if csv_path is None or not csv_path.exists():
        print("  No descriptor dataset found. Place a CSV file (e.g., biodeg.csv) in the project root.")
        return

    print(f"  Dataset: {csv_path}")
    df, y = load_descriptor_csv(csv_path, sep=";")
    if y is None:
        print("  No labels found. Ensure the last column contains RB/NRB labels.")
        return

    # Encode labels
    if y.dtype == object or pd.api.types.is_string_dtype(y):
        y = np.array([1 if str(lbl).strip() == "RB" else 0 for lbl in y])
    else:
        y = y.astype(int)
    n_rb = int(y.sum())
    n_nrb = len(y) - n_rb
    print(f"  Labels: {n_rb} RB  /  {n_nrb} NRB")

    # ── 2. Detect descriptor source ─────────────────────────────────────────
    source = auto_detect_descriptor_source(df)
    print(f"  Detected descriptor source: {source}")

    # ── 3. Align descriptors (create dynamic feature pipeline) ──────────────
    aligner = DescriptorAligner()
    X_aligned, feature_names = aligner.fit_transform(df, return_names=True)
    n_features = X_aligned.shape[1]
    print(f"  Using {n_features} descriptors: {feature_names[:8]}{'...' if n_features > 8 else ''}")

    # Show descriptor interpretations
    print("\n  Descriptor interpretations:")
    for name in feature_names[:5]:
        print(f"    {describe_descriptor(name)}")

    # ── 4. Feature selection ────────────────────────────────────────────────
    print("\n  Running ensemble feature selection...")
    try:
        if args.no_feat_sel:
            selected_names = feature_names
            X_selected = X_aligned
            use_feature_selection = False
        else:
            sel_kw = dict(min_features=min(10, n_features), max_features=min(n_features, 50))
            if args.quick:
                sel_kw["step"] = 10
                sel_kw["cv_folds"] = 3
            else:
                sel_kw["step"] = 5
            selected_names = select_features_cv(X_aligned, y, feature_names, **sel_kw)
            selected_indices = [feature_names.index(n) for n in selected_names if n in feature_names]
            X_selected = X_aligned[:, selected_indices]
            use_feature_selection = len(selected_indices) < n_features
            if use_feature_selection:
                print(f"  Reduced from {n_features} to {len(selected_indices)} features")
            else:
                X_selected = X_aligned
                selected_names = feature_names
    except Exception as e:
        print(f"  Feature selection skipped ({e}), using all {n_features} descriptors")
        X_selected = X_aligned
        selected_names = feature_names
        use_feature_selection = False

    # ── 5. Train/test split ─────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X_selected, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n  Train: {len(X_train)}  Test: {len(X_test)}  Features: {X_selected.shape[1]}")

    # ── 6. Handle class imbalance ───────────────────────────────────────────
    if SMOTE_AVAILABLE and not args.no_smote:
        print("\n  Applying SMOTE to balance classes...")
        smote = SMOTE(random_state=42)
        X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
        print(f"    After SMOTE: {len(X_train_res)} samples ({int(y_train_res.sum())} RB / {int((1-y_train_res).sum())} NRB)")
    else:
        X_train_res, y_train_res = X_train, y_train

    n_nrb_train = int((1 - y_train.mean()) * len(y_train))
    n_rb_train = int(y_train.mean() * len(y_train))
    class_weight_val = {0: 1.0, 1: n_nrb_train / max(n_rb_train, 1)}

    # ── 7. Hyperparameter grids (size-adaptive, smaller for quick) ───────────
    n_feat = X_selected.shape[1]
    if args.quick:
        rf_params = {"n_estimators": [100, 300], "max_depth": [10, None], "min_samples_leaf": [2]}
        xgb_params = {"n_estimators": [100, 300], "learning_rate": [0.05, 0.1], "max_depth": [6, 8], "subsample": [0.8]}
        gbm_params = {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1], "max_depth": [4, 6]}
        n_iter_val = 6
        cv_folds_val = 3
    else:
        rf_params = {
            "n_estimators": [100, 200, 300, 500],
            "max_depth": [6, 10, 14, 18, None],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2", None],
        }
        xgb_params = {
            "n_estimators": [100, 200, 300, 500],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_depth": [4, 6, 8, 10],
            "subsample": [0.7, 0.85, 1.0],
            "colsample_bytree": [0.6, 0.8, 1.0],
            "reg_alpha": [0, 0.1, 1.0],
            "reg_lambda": [0, 0.1, 1.0],
        }
        gbm_params = {
            "n_estimators": [100, 200, 300],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_depth": [3, 4, 5, 6],
            "subsample": [0.7, 0.85, 1.0],
        }
        n_iter_val = 25
        cv_folds_val = 5

    results = {}
    cv_results = {}
    best_model = None
    best_score = 0
    best_name = ""
    best_threshold = 0.5

    # ── 8. Train models (filtered by --models) ──────────────────────────────
    model_whitelist = args.models.split(",")
    all_model_defs = [
        ("RandomForest", RandomForestClassifier, rf_params, {"class_weight": "balanced", "n_jobs": -1}),
    ]
    if XGBOOST_AVAILABLE:
        all_model_defs.append((
            "XGBoost", xgb.XGBClassifier, xgb_params,
            {"scale_pos_weight": class_weight_val[1], "verbosity": 0, "n_jobs": -1},
        ))
    all_model_defs.append(("GradientBoosting", GradientBoostingClassifier, gbm_params, {}))
    all_model_defs.append(("LogisticRegression", None, None, {}))

    model_aliases = {"rf": "randomforest", "xgb": "xgboost", "gbm": "gradientboosting", "lr": "logisticregression", "nn": "neuralnetwork"}
    model_whitelist_normalized = set()
    for mw in model_whitelist:
        mw_lower = mw.strip().lower()
        model_whitelist_normalized.add(model_aliases.get(mw_lower, mw_lower))
    models_to_train = [(n, c, p, k) for n, c, p, k in all_model_defs
                       if "all" in model_whitelist_normalized or n.lower() in model_whitelist_normalized]

    print("\n  Training classifiers...\n")

    for name, clf_class, param_dist, fixed_kwargs in models_to_train:
        if name == "LogisticRegression":
            model = LogisticRegression(
                C=1.0, class_weight="balanced", max_iter=2000, random_state=42, n_jobs=-1,
            )
            model.fit(X_train_res, y_train_res)
        elif param_dist and TUNING_AVAILABLE:
            base = clf_class(random_state=42, **fixed_kwargs)
            search = RandomizedSearchCV(
                base, param_dist, n_iter=n_iter_val, cv=cv_folds_val, scoring="f1",
                n_jobs=-1, random_state=42, verbose=0,
            )
            search.fit(X_train_res, y_train_res)
            model = search.best_estimator_
            print(f"  {name:25s}  Best CV F1={search.best_score_:.4f}  Params={search.best_params_}")
        else:
            model = clf_class(random_state=42, **fixed_kwargs)
            model.fit(X_train_res, y_train_res)

        # Calibration (skip in quick mode)
        if not args.quick:
            try:
                calibrated = CalibratedClassifierCV(model, cv=3, method="isotonic")
                calibrated.fit(X_train, y_train)
                model = calibrated
            except Exception:
                pass

        # Threshold optimization (single split, not CV)
        _, X_val, _, y_val = train_test_split(
            X_train, y_train, test_size=0.25, random_state=42, stratify=y_train,
        )
        best_thr, thr_f1 = find_best_threshold(model, X_val, y_val)

        cv_metrics = train_with_cv(model, X_selected, y, n_splits=cv_folds_val)
        cv_results[name] = cv_metrics
        metrics = evaluate(name, model, X_test, y_test, threshold=best_thr)
        results[name] = metrics

        if metrics["f1"] > best_score:
            best_score = metrics["f1"]
            best_model = model
            best_name = name
            best_threshold = best_thr

    # ── 9. Neural network ──────────────────────────────────────────────────
    if NN_AVAILABLE and ("all" in model_whitelist_normalized or "neuralnetwork" in model_whitelist_normalized):
        print("\n  Training neural network...")
        try:
            nn_trainer, nn_metrics = train_nn_pipeline(
                X_train_res, y_train_res, X_test, y_test,
                input_dim=X_selected.shape[1],
                max_epochs=150, patience=15, verbose=True,
            )
            if nn_metrics:
                results["NeuralNetwork"] = nn_metrics
                print(f"  NeuralNetwork             Acc={nn_metrics['accuracy']}  Prec={nn_metrics['precision']}  Rec={nn_metrics['recall']}  F1={nn_metrics['f1']}  AUC={nn_metrics['auc']}")
                if nn_metrics["f1"] > best_score:
                    best_model = nn_trainer.model_
                    best_name = "NeuralNetwork"
                    best_score = nn_metrics["f1"]
        except Exception as e:
            print(f"  NeuralNetwork: SKIPPED ({e})")
    else:
        print("\n  NeuralNetwork: SKIPPED (PyTorch not installed)")

    # ── 10. Final ──────────────────────────────────────────────────────────
    print(f"\n  {'─'*60}")
    print(f"  Best model: {best_name} (F1={best_score:.4f}, threshold={best_threshold:.4f})")

    # Save everything
    # Re-fit aligner on selected features from RAW data (scaler must learn raw means/stds)
    df_selected = df[selected_names]
    aligner = DescriptorAligner()
    aligner.fit(df_selected)
    aligner.save(MODELS / "descriptor_aligner.json")
    joblib.dump(best_model, MODELS / "model_qsar_classifier.pkl")
    model_package = {
        "threshold": float(best_threshold),
        "best_model_name": best_name,
        "n_features": X_selected.shape[1],
        "feature_names": selected_names,
        "use_feature_selection": use_feature_selection,
    }
    with open(MODELS / "qsar_threshold.json", "w") as f:
        json.dump(model_package, f, indent=2)

    print(f"\n  Saved:")
    print(f"    model_qsar_classifier.pkl")
    print(f"    descriptor_aligner.json (dynamic feature pipeline)")
    print(f"    qsar_threshold.json")

    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        if importances is not None and len(importances) > 0:
            plot_feature_importance(
                importances, selected_names[:len(importances)],
                f"Feature Importance — QSAR ({best_name})",
                STATIC / "feature_importance_qsar.png",
            )

    # ── 11. SHAP explainer warmup ───────────────────────────────────────────
    print("\n  Building SHAP explainer for per-prediction explanations...")
    try:
        explainer = PredictionExplainer(best_model, selected_names, X_selected[:100])
        dummy_explanation = explainer.explain(X_selected[:1], 0)
        shap_ready = "shap_unavailable" not in dummy_explanation
    except Exception:
        shap_ready = False
    print(f"    SHAP explainer: {'READY' if shap_ready else 'UNAVAILABLE (pip install shap)'}")

    # ── 12. Save metadata ──────────────────────────────────────────────────
    def _to_native(val):
        if isinstance(val, dict):
            return {k: _to_native(v) for k, v in val.items()}
        if isinstance(val, (np.floating,)):
            return float(val)
        if isinstance(val, (np.integer,)):
            return int(val)
        return val

    meta = {
        "n_features": X_selected.shape[1],
        "n_samples": len(y),
        "n_selected_features": len(selected_names),
        "label_map": {"RB": 1, "NRB": 0},
        "class_distribution": {"RB": n_rb, "NRB": n_nrb},
        "best_model": best_name,
        "best_f1": round(float(best_score), 4),
        "best_threshold": round(float(best_threshold), 4),
        "smote_used": SMOTE_AVAILABLE and not args.no_smote,
        "hyperparameter_tuning": TUNING_AVAILABLE,
        "feature_selection": use_feature_selection,
        "shap_available": shap_ready,
        "neural_network_available": NN_AVAILABLE,
        "detected_source": source,
        "all_feature_names": feature_names,
        "selected_feature_names": selected_names,
        "metrics": _to_native(results),
        "cv_metrics": _to_native(cv_results),
    }
    with open(MODELS / "metadata_qsar.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"    metadata_qsar.json")

    # ── 13. Summary ────────────────────────────────────────────────────────
    print(f"\n  {'─'*60}")
    print(f"  {'Model':25s}  {'F1':>8s}  {'AUC':>8s}  {'Acc':>8s}  {'Thr':>6s}")
    print(f"  {'─'*60}")
    for name in results:
        m = results[name]
        print(f"  {name:25s}  {m['f1']:8.4f}  {m['auc']:8.4f}  {m['accuracy']:8.4f}  {m['threshold']:6.2f}")


if __name__ == "__main__":
    main()
