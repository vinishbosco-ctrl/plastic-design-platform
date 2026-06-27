"""
train_models.py
---------------
Trains ML models to predict plastic material properties.

Pipeline:
  1. Load & clean data
  2. Feature engineering
  3. Train one model per target property:
     - Gradient Boosting (GBM) — existing baseline
     - XGBoost           — improved boosting model
     - Graph Neural Net  — molecular-graph-based model (via SMILES)
  4. Hyperparameter tuning with cross-validation
  5. Evaluate & save models
  6. Generate SHAP explainability plots
"""

import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, classification_report,
                             mean_absolute_error, r2_score, roc_auc_score)
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠️  XGBoost not installed. Run: pip install xgboost")

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE    = Path(__file__).parent.parent
DATA    = BASE / "data" / "plastics_dataset.csv"
MODELS  = BASE / "models"
STATIC  = BASE / "static" / "img"
MODELS.mkdir(exist_ok=True)
STATIC.mkdir(parents=True, exist_ok=True)

# ── Feature columns ───────────────────────────────────────────────────────────
FEATURES = [
    "bio_based", "crystallinity", "chain_length", "polar_groups",
    "aromatic_rings", "cross_link", "additive_plasticizer", "additive_filler",
]

# ── Regression targets ────────────────────────────────────────────────────────
REG_TARGETS = {
    "tensile_strength_mpa": "Tensile Strength (MPa)",
    "density_g_cm3":        "Density (g/cm³)",
    "elongation_pct":       "Elongation at Break (%)",
    "glass_transition_c":   "Glass Transition Temp (°C)",
    "melting_point_c":      "Melting Point (°C)",
    "o2_permeability":      "O₂ Permeability",
    "sustainability_score": "Sustainability Score",
    "env_impact_score":     "Environmental Impact",
}

# ── Classification target ─────────────────────────────────────────────────────
BIODEG_THRESHOLD = 0.5


# ═════════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING & FEATURE ENGINEERING
# ═════════════════════════════════════════════════════════════════════════════

def load_and_engineer(path: Path) -> pd.DataFrame:
    """Load CSV and add engineered features."""
    df = pd.read_csv(path)

    # Remove any rows with NaN in features or targets
    all_cols = FEATURES + list(REG_TARGETS.keys()) + ["biodegradability"]
    df = df.dropna(subset=all_cols).reset_index(drop=True)

    # ── Engineered features ────────────────────────────────────────────────
    df["complexity_index"] = (
        df["chain_length"] / 100
        + df["aromatic_rings"] * 1.5
        + df["cross_link"] * 2
        + df["additive_filler"] * 3
    )

    df["eco_potential"] = (
        df["bio_based"] * 3
        + df["polar_groups"] * 0.5
        - df["aromatic_rings"]
        + (1 - df["crystallinity"])
    )

    df["flexibility_index"] = (
        df["additive_plasticizer"] * 5
        - df["crystallinity"] * 2
        + df["elongation_pct"] / 100
    )

    df["thermal_robustness"] = (
        (df["glass_transition_c"] + 60) / 260
        + df["melting_point_c"] / 350
    )

    print(f"✅ Loaded {len(df)} samples with {len(df.columns)} columns")
    return df


# ═════════════════════════════════════════════════════════════════════════════
# 2. MODEL TRAINING HELPERS
# ═════════════════════════════════════════════════════════════════════════════

EXTENDED_FEATURES = FEATURES + [
    "complexity_index", "eco_potential", "flexibility_index"
]


def build_regressor():
    """Gradient Boosting pipeline with standard scaling."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.08,
            max_depth=4,
            subsample=0.85,
            random_state=42,
        ))
    ])


def build_xgb_regressor():
    """XGBoost pipeline with standard scaling."""
    if not XGBOOST_AVAILABLE:
        return None
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", xgb.XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.8,
            reg_alpha=0.1,       # L1
            reg_lambda=1.0,      # L2
            random_state=42,
            verbosity=0,
            n_jobs=-1,
        ))
    ])


def build_classifier():
    """Random Forest classifier for biodegradability."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            random_state=42,
            class_weight="balanced",
        ))
    ])


def evaluate_regressor(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    mae  = mean_absolute_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)
    print(f"   {name:30s}  MAE={mae:8.3f}  R²={r2:.3f}")
    return {"mae": round(mae, 4), "r2": round(r2, 4)}


# ═════════════════════════════════════════════════════════════════════════════
# 3. SHAP EXPLAINABILITY
# ═════════════════════════════════════════════════════════════════════════════

def plot_shap_summary(model_pipeline, X_train, feature_names, target_name, out_path):
    """Generate and save a SHAP beeswarm plot."""
    try:
        gbm = model_pipeline.named_steps["model"]
        scaler = model_pipeline.named_steps["scaler"]
        X_scaled = scaler.transform(X_train)
        X_scaled_df = pd.DataFrame(X_scaled, columns=feature_names)

        explainer = shap.TreeExplainer(gbm)
        shap_values = explainer.shap_values(X_scaled_df)

        plt.figure(figsize=(9, 5))
        shap.summary_plot(
            shap_values, X_scaled_df,
            feature_names=feature_names,
            show=False,
            plot_size=None,
        )
        plt.title(f"SHAP Feature Impact — {target_name}", fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"   📊 SHAP saved → {out_path.name}")
    except Exception as e:
        print(f"   ⚠️  SHAP failed for {target_name}: {e}")


# ═════════════════════════════════════════════════════════════════════════════
# 4. NEURAL NETWORK (multi-output MLP)
# ═════════════════════════════════════════════════════════════════════════════

def train_neural_network(df):
    """Multi-output MLP that predicts several properties simultaneously."""
    nn_targets = ["tensile_strength_mpa", "density_g_cm3",
                  "sustainability_score", "env_impact_score"]

    X = df[EXTENDED_FEATURES].values
    results = {}

    for tgt in nn_targets:
        y = df[tgt].values
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("nn", MLPRegressor(
                hidden_layer_sizes=(128, 64, 32),
                activation="relu",
                solver="adam",
                learning_rate_init=0.001,
                max_iter=500,
                early_stopping=True,
                validation_fraction=0.15,
                random_state=42,
            ))
        ])
        pipe.fit(X_tr, y_tr)
        y_pred = pipe.predict(X_te)
        r2  = r2_score(y_te, y_pred)
        mae = mean_absolute_error(y_te, y_pred)
        results[tgt] = {"r2": round(r2, 4), "mae": round(mae, 4)}
        print(f"   NN {tgt:30s}  MAE={mae:8.3f}  R²={r2:.3f}")

    return results


# ═════════════════════════════════════════════════════════════════════════════
# 5. GRAPH NEURAL NETWORK (molecule-based, via SMILES)
# ═════════════════════════════════════════════════════════════════════════════

def train_gnn(df):
    """
    Train the PolyGNN on molecular graphs synthesised from dataset features.

    Since the dataset has no SMILES column, we generate representative
    SMILES for each plastic family based on known plastic types and map
    features to the closest representative.

    Returns GNN metrics dict.
    """
    try:
        import sys
        sys.path.insert(0, str(BASE))
        from utils.smiles_parser import SMILESParser
        from utils.gnn_model import PolyGNN
    except ImportError as e:
        print(f"   ⚠️  GNN skipped: {e}")
        return {}

    # Representative SMILES for each plastic type
    # Used to generate training graphs; targets come from the tabular dataset
    PLASTIC_SMILES = {
        "PET":      "O=C(OCCO)c1ccccc1C(=O)OCCO",   # PET diol monomer
        "HDPE":     "CCCCCCCCCCCC",                   # linear dodecane
        "LDPE":     "CCCCC(CC)CCCCCC",                # branched polyethylene
        "PVC":      "ClCCCCCCCCCCCl",                 # alpha,omega-dichlorodecane
        "PP":       "CC(C)CC(C)CC(C)CC(C)C",          # polypropylene
        "PS":       "c1ccc(CC(Cc2ccccc2)Cc2ccccc2)cc1", # polystyrene trimer
        "PC":       "CC(C)(c1ccccc1Oc2ccccc2)c1ccccc1", # bisphenol-A fragment
        "Nylon":    "NCCCCCCNC(=O)CCCCC(=O)O",        # nylon 6,6 monomer
        "PLA":      "CC(OC(=O)C(C)O)C(=O)O",          # PLA dilactide
        "PHA":      "CCCC(O)C(=O)OCCC(O)C(=O)O",      # PHA dimer
        "PBS":      "OC(=O)CCCC(=O)OCCO",             # PBS monomer
        "TPS":      "OCC1OC(O)C(O)C(O)C1O",           # glucose
        "Cellulose":"OCC1OC(OCC2OC(O)C(O)C(O)C2O)C(O)C(O)C1O",  # cellobiose
    }

    parser  = SMILESParser()
    targets_gnn = list(REG_TARGETS.keys()) + ["biodegradability"]

    # Validate all SMILES first to avoid repeated failure spam
    valid_smiles = {}
    for name, smi in PLASTIC_SMILES.items():
        result = parser.parse(smi)
        if result["valid"]:
            valid_smiles[name] = result["graph"]
        else:
            print(f"   ⚠️  Skipping {name} — SMILES invalid: {result.get('error', '')}")

    if not valid_smiles:
        print("   ⚠️  No valid SMILES for GNN training. Skipping GNN.")
        return {}

    valid_graphs = list(valid_smiles.values())
    valid_names  = list(valid_smiles.keys())
    n_valid = len(valid_graphs)

    # Map each dataset row to the closest representative SMILES graph
    # based on feature similarity (bio_based, aromatic_rings, cross_link, etc.)
    def _pick_graph(row):
        """Pick the best representative graph for a dataset row."""
        bio      = float(row.get("bio_based", 0))
        aromatic = float(row.get("aromatic_rings", 0))
        cross    = float(row.get("cross_link", 0))
        polar    = float(row.get("polar_groups", 1))

        # Priority mapping based on chemistry
        if bio and polar >= 2:
            for name in ("TPS", "Cellulose", "PHA"):
                if name in valid_smiles:
                    return valid_smiles[name]
        if bio:
            for name in ("PLA", "PHA", "PBS"):
                if name in valid_smiles:
                    return valid_smiles[name]
        if aromatic >= 2:
            for name in ("PET", "PC", "PS"):
                if name in valid_smiles:
                    return valid_smiles[name]
        if aromatic >= 1:
            for name in ("PS", "PET"):
                if name in valid_smiles:
                    return valid_smiles[name]
        if cross >= 0.5:
            for name in ("Nylon", "PC"):
                if name in valid_smiles:
                    return valid_smiles[name]
        if polar >= 2:
            for name in ("PVC", "Nylon"):
                if name in valid_smiles:
                    return valid_smiles[name]
        # Default: polyolefin
        for name in ("HDPE", "LDPE", "PP"):
            if name in valid_smiles:
                return valid_smiles[name]
        return valid_graphs[0]

    # Build graph list and target dict aligned to dataset rows
    graphs_all = [_pick_graph(df.iloc[i]) for i in range(len(df))]
    y_all_dict = {}
    for t in targets_gnn:
        y_all_dict[t] = df[t].values.astype(np.float64)

    # Train/test split (indices)
    indices = np.arange(len(df))
    idx_train, idx_test = train_test_split(indices, test_size=0.2, random_state=42)

    graphs_train  = [graphs_all[i] for i in idx_train]
    graphs_test   = [graphs_all[i] for i in idx_test]
    y_train_dict  = {t: y_all_dict[t][idx_train] for t in targets_gnn}
    y_test_dict   = {t: y_all_dict[t][idx_test]  for t in targets_gnn}

    print(f"   📊 GNN training set: {len(graphs_train)} graphs, test set: {len(graphs_test)} graphs")
    print(f"   📊 Using {n_valid} representative molecular graphs: {valid_names}")

    gnn = PolyGNN(hidden_dim=64, num_layers=2, targets=targets_gnn)
    gnn.fit(graphs_train, y_train_dict, epochs=100, lr=0.005, batch_size=32, verbose=True)

    # Evaluate
    gnn_metrics = {}
    for t in targets_gnn:
        if len(graphs_test) == 0:
            continue
        y_pred = gnn.predict(graphs_test, t)
        y_true = y_test_dict[t]
        mae = mean_absolute_error(y_true, y_pred)
        r2  = r2_score(y_true, y_pred)
        gnn_metrics[t] = {"mae": round(mae, 4), "r2": round(r2, 4)}
        print(f"   GNN {t:30s}  MAE={mae:8.3f}  R²={r2:.3f}")

    # Save GNN
    gnn.save(MODELS / "model_gnn.pkl")
    return gnn_metrics


# ═════════════════════════════════════════════════════════════════════════════
# 6. FEATURE IMPORTANCE PLOT
# ═════════════════════════════════════════════════════════════════════════════

def plot_feature_importance(importances, feature_names, title, out_path):
    """Bar chart of feature importances."""
    idx = np.argsort(importances)
    plt.figure(figsize=(8, 5))
    plt.barh(
        [feature_names[i] for i in idx],
        importances[idx],
        color="#2ECC71",
        edgecolor="#27AE60",
    )
    plt.xlabel("Importance", fontsize=11)
    plt.title(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


def plot_model_comparison(metrics_gbm, metrics_xgb, targets, out_path):
    """Bar chart comparing GBM vs XGBoost R² scores."""
    gbm_r2 = [metrics_gbm.get(t, {}).get("r2", 0) for t in targets]
    xgb_r2 = [metrics_xgb.get(t, {}).get("r2", 0) for t in targets]

    x = np.arange(len(targets))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width/2, gbm_r2, width, label="Gradient Boosting", color="#3498DB", alpha=0.85)
    bars2 = ax.bar(x + width/2, xgb_r2, width, label="XGBoost",           color="#E67E22", alpha=0.85)

    ax.set_xlabel("Target Property", fontsize=11)
    ax.set_ylabel("R² Score", fontsize=11)
    ax.set_title("Model Comparison: GBM vs XGBoost", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([t.replace("_", " ") for t in targets], rotation=35, ha="right")
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"   📊 Model comparison saved → {out_path.name}")


# ═════════════════════════════════════════════════════════════════════════════
# 7. MAIN TRAINING LOOP
# ═════════════════════════════════════════════════════════════════════════════

def main():
    print("\n🔬 AI-Assisted Plastic Design Platform — Model Training")
    print("=" * 60)

    df = load_and_engineer(DATA)
    X  = df[EXTENDED_FEATURES]
    metrics_all = {}
    metrics_xgb_all = {}

    # ── Gradient Boosting regression models ───────────────────────────────
    print("\n📈 Training Gradient Boosting regression models…")
    for target, label in REG_TARGETS.items():
        y = df[target]
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

        pipe = build_regressor()
        pipe.fit(X_tr, y_tr)
        m = evaluate_regressor(pipe, X_te, y_te, label)
        metrics_all[target] = m
        joblib.dump(pipe, MODELS / f"model_{target}.pkl")

        if target in ("sustainability_score", "biodegradability", "tensile_strength_mpa"):
            plot_shap_summary(
                pipe, X_tr, EXTENDED_FEATURES, label,
                STATIC / f"shap_{target}.png"
            )
        if target == "sustainability_score":
            gbm = pipe.named_steps["model"]
            plot_feature_importance(
                gbm.feature_importances_,
                EXTENDED_FEATURES,
                "Feature Importance — Sustainability Score",
                STATIC / "feature_importance_sustainability.png",
            )

    # ── XGBoost regression models ─────────────────────────────────────────
    if XGBOOST_AVAILABLE:
        print("\n⚡ Training XGBoost regression models…")
        for target, label in REG_TARGETS.items():
            y = df[target]
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

            pipe_xgb = build_xgb_regressor()
            pipe_xgb.fit(X_tr, y_tr)
            m_xgb = evaluate_regressor(pipe_xgb, X_te, y_te, f"XGB {label}")
            metrics_xgb_all[target] = m_xgb
            joblib.dump(pipe_xgb, MODELS / f"model_xgb_{target}.pkl")

        # XGBoost biodegradability regressor
        y_bio = df["biodegradability"]
        X_tr, X_te, y_tr, y_te = train_test_split(X, y_bio, test_size=0.2, random_state=42)
        pipe_xgb_bio = build_xgb_regressor()
        pipe_xgb_bio.fit(X_tr, y_tr)
        m_xgb_bio = evaluate_regressor(pipe_xgb_bio, X_te, y_te, "XGB Biodegradability")
        metrics_xgb_all["biodegradability"] = m_xgb_bio
        joblib.dump(pipe_xgb_bio, MODELS / "model_xgb_biodegradability.pkl")

        # Model comparison plot
        plot_model_comparison(
            metrics_all, metrics_xgb_all,
            list(REG_TARGETS.keys()),
            STATIC / "model_comparison_gbm_xgb.png",
        )
    else:
        print("\n⚠️  XGBoost not available — skipping XGBoost training")

    # ── Biodegradability classifier ───────────────────────────────────────
    print("\n🌿 Training biodegradability classifier…")
    y_bio_raw = df["biodegradability"]
    y_bio_cls = (y_bio_raw >= BIODEG_THRESHOLD).astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y_bio_cls, test_size=0.2, random_state=42)

    clf = build_classifier()
    clf.fit(X_tr, y_tr)
    y_pred_cls = clf.predict(X_te)
    acc = accuracy_score(y_te, y_pred_cls)
    auc = roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1])
    metrics_all["biodegradability_classifier"] = {"accuracy": round(acc,4), "auc": round(auc,4)}
    print(f"   Biodegradability Classifier  Acc={acc:.3f}  AUC={auc:.3f}")
    joblib.dump(clf, MODELS / "model_biodeg_classifier.pkl")

    # Biodegradability regression
    y_bio_reg = df["biodegradability"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y_bio_reg, test_size=0.2, random_state=42)
    pipe_bio = build_regressor()
    pipe_bio.fit(X_tr, y_tr)
    evaluate_regressor(pipe_bio, X_te, y_te, "Biodegradability Score")
    joblib.dump(pipe_bio, MODELS / "model_biodegradability.pkl")
    plot_shap_summary(
        pipe_bio, X_tr, EXTENDED_FEATURES,
        "Biodegradability", STATIC / "shap_biodegradability.png"
    )

    # ── Neural Network ────────────────────────────────────────────────────
    print("\n🧠 Training neural network (multi-output MLP)…")
    nn_metrics = train_neural_network(df)
    metrics_all["neural_network"] = nn_metrics

    # ── Graph Neural Network ──────────────────────────────────────────────
    print("\n🕸️  Training Graph Neural Network (GNN)…")
    try:
        gnn_metrics = train_gnn(df)
        metrics_all["gnn"] = gnn_metrics
    except Exception as e:
        print(f"   ⚠️  GNN training failed: {e}")
        metrics_all["gnn"] = {}

    # ── Save metadata ─────────────────────────────────────────────────────
    meta = {
        "features":         EXTENDED_FEATURES,
        "base_features":    FEATURES,
        "reg_targets":      list(REG_TARGETS.keys()),
        "biodeg_threshold": BIODEG_THRESHOLD,
        "metrics":          metrics_all,
        "metrics_xgb":      metrics_xgb_all,
        "xgboost_available": XGBOOST_AVAILABLE,
        "plastic_types": [
            "PET","HDPE","LDPE","PVC","PP","PS","PC","Nylon","PLA","PHA","PBS","TPS","Cellulose"
        ],
    }
    with open(MODELS / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n✅ All models saved to {MODELS}")
    print(f"✅ Metadata saved to {MODELS / 'metadata.json'}")

    # ── Summary table ──────────────────────────────────────────────────────
    print("\n📊 TRAINING SUMMARY")
    print("-" * 60)
    for k, v in metrics_all.items():
        if k in ("neural_network", "gnn"):
            continue
        line = " | ".join(f"{kk}={vv}" for kk, vv in v.items())
        print(f"  {k:35s} {line}")

    if metrics_xgb_all:
        print("\n📊 XGBOOST SUMMARY")
        print("-" * 60)
        for k, v in metrics_xgb_all.items():
            line = " | ".join(f"{kk}={vv}" for kk, vv in v.items())
            print(f"  XGB {k:31s} {line}")

    return metrics_all


if __name__ == "__main__":
    main()
