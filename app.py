"""
app.py
------
Flask backend for the AI-Assisted Plastic Design Platform.

Routes:
  GET  /               → Dashboard (HTML)
  GET  /api/metadata   → Feature names, target names, plastic library
  POST /api/predict    → Predict all properties for a given formulation (sliders)
  POST /api/predict/smiles → Predict all properties from a SMILES string
  GET  /api/compare    → Compare two or more plastics from the library
  GET  /api/library    → Full plastic reference library
  GET  /api/rankings   → Sustainability rankings
  GET  /api/model-comparison → GBM vs XGBoost vs GNN metrics comparison
"""

import csv
import io
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory

BASE   = Path(__file__).parent
MODELS = BASE / "models"
STATIC = BASE / "static"

def _is_numeric(val):
    try:
        float(val)
        return True
    except ValueError:
        return False

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["JSON_SORT_KEYS"] = False


# ── Load models at startup ────────────────────────────────────────────────────

def load_models():
    models     = {}
    models_xgb = {}
    meta_path  = MODELS / "metadata.json"

    if not meta_path.exists():
        print("⚠️  No models found. Run 'python models/train_models.py' first.")
        return models, models_xgb, {}, None, None, None, None, None, [], {}

    with open(meta_path) as f:
        meta = json.load(f)

    # ── GBM / RandomForest models ─────────────────────────────────────────
    for target in meta.get("reg_targets", []):
        path = MODELS / f"model_{target}.pkl"
        if path.exists():
            models[target] = joblib.load(path)

    bio_path = MODELS / "model_biodegradability.pkl"
    if bio_path.exists():
        models["biodegradability"] = joblib.load(bio_path)

    # ── XGBoost models ─────────────────────────────────────────────────────
    for target in meta.get("reg_targets", []):
        path = MODELS / f"model_xgb_{target}.pkl"
        if path.exists():
            models_xgb[target] = joblib.load(path)

    xgb_bio_path = MODELS / "model_xgb_biodegradability.pkl"
    if xgb_bio_path.exists():
        models_xgb["biodegradability"] = joblib.load(xgb_bio_path)

    # ── Neural Network models ──────────────────────────────────────────────
    nn_targets = ["tensile_strength_mpa", "density_g_cm3", "sustainability_score", "env_impact_score"]
    models_nn  = {}
    for target in nn_targets:
        path = MODELS / f"model_nn_{target}.pkl"
        if path.exists():
            try:
                models_nn[target] = joblib.load(path)
            except Exception as e:
                print(f"⚠️  NN {target} load failed: {e}")
    if models_nn:
        print(f"✅ Loaded {len(models_nn)} NN models: {list(models_nn.keys())}")
    else:
        print("ℹ️  No NN models found")

    # ── GNN model ─────────────────────────────────────────────────────────
    gnn = None
    gnn_path = MODELS / "model_gnn.pkl"
    if gnn_path.exists():
        try:
            from utils.gnn_model import PolyGNN
            gnn = PolyGNN.load(gnn_path)
            print(f"✅ GNN loaded from {gnn_path.name}")
        except Exception as e:
            print(f"⚠️  GNN load failed: {e}")

    # ── QSAR model (dynamic descriptor-aware) ──────────────────────────────
    qsar_aligner    = None
    qsar_model      = None
    qsar_threshold  = 0.5
    qsar_feature_names = []
    qsar_explainer  = None
    qsar_meta_path  = MODELS / "metadata_qsar.json"
    qsar_model_path = MODELS / "model_qsar_classifier.pkl"
    qsar_threshold_path = MODELS / "qsar_threshold.json"
    qsar_aligner_path  = MODELS / "descriptor_aligner.json"
    if qsar_model_path.exists() and qsar_aligner_path.exists():
        try:
            from utils.feature_pipeline import DescriptorAligner
            from utils.explainer import PredictionExplainer
            qsar_model = joblib.load(qsar_model_path)
            if qsar_threshold_path.exists():
                with open(qsar_threshold_path) as f:
                    qsar_threshold = json.load(f).get("threshold", 0.5)
            qsar_aligner = DescriptorAligner()
            qsar_aligner.load(qsar_aligner_path)
            qsar_feature_names = qsar_aligner.expected_columns_
            with open(qsar_meta_path) as f:
                qsar_meta = json.load(f)
            qsar_feature_names = qsar_meta.get("selected_feature_names", qsar_feature_names)
            # SHAP explainer initialised once at startup, not per-request
            try:
                bg = np.zeros((1, len(qsar_feature_names)))
                qsar_explainer = PredictionExplainer(qsar_model, qsar_feature_names, background_data=bg)
            except Exception as e:
                print(f"  SHAP explainer init failed: {e}")
                qsar_explainer = None
            print(f"✅ QSAR model loaded (best: {qsar_meta.get('best_model', '?')}, F1={qsar_meta.get('best_f1', '?')}, thr={qsar_threshold:.3f}, features={len(qsar_feature_names)})")
        except Exception as e:
            print(f"⚠️  QSAR model load failed: {e}")
            qsar_model = None
            qsar_explainer = None
    else:
        print("ℹ️  QSAR model not found — run 'python models/train_qsar.py' to train it")
        qsar_explainer = None

    print(f"✅ Loaded {len(models)} GBM models: {list(models.keys())}")
    print(f"✅ Loaded {len(models_xgb)} XGBoost models: {list(models_xgb.keys())}")
    return models, models_xgb, meta, gnn, qsar_aligner, qsar_model, qsar_threshold, qsar_explainer, qsar_feature_names, models_nn


MODELS_DICT, MODELS_XGB, META, GNN_MODEL, QSAR_ALIGNER, QSAR_MODEL, QSAR_THRESHOLD, QSAR_EXPLAINER, QSAR_FEATURE_NAMES, MODELS_NN = load_models()


# ── Feature engineering (must mirror train_models.py) ─────────────────────────

def engineer_features(raw: dict) -> list[float]:
    """Take raw input dict → engineered feature vector."""
    f = raw

    crystallinity = float(f.get("crystallinity", 0.4))
    chain_length  = float(f.get("chain_length", 150))
    aromatic      = float(f.get("aromatic_rings", 0))
    cross_link    = float(f.get("cross_link", 0))
    polar         = float(f.get("polar_groups", 1))
    plas          = float(f.get("additive_plasticizer", 0))
    fill          = float(f.get("additive_filler", 0))
    bio           = float(f.get("bio_based", 0))

    base = [bio, crystallinity, chain_length, polar, aromatic, cross_link, plas, fill]

    complexity_index = chain_length/100 + aromatic*1.5 + cross_link*2 + fill*3
    eco_potential    = bio*3 + polar*0.5 - aromatic + (1 - crystallinity)
    flexibility_idx  = plas*5 - crystallinity*2

    return base + [complexity_index, eco_potential, flexibility_idx]


def predict_with_models(features: list[float], feature_names: list[str]) -> dict:
    """Run prediction with GBM models."""
    X = pd.DataFrame([features], columns=feature_names) if feature_names else np.array([features])
    predictions = {}
    for target, model in MODELS_DICT.items():
        val = float(model.predict(X)[0])
        predictions[target] = round(val, 3)
    return predictions


def predict_with_xgb(features: list[float], feature_names: list[str]) -> dict:
    """Run prediction with XGBoost models."""
    if not MODELS_XGB:
        return {}
    X = pd.DataFrame([features], columns=feature_names) if feature_names else np.array([features])
    predictions = {}
    for target, model in MODELS_XGB.items():
        val = float(model.predict(X)[0])
        predictions[target] = round(val, 3)
    return predictions


def predict_with_nn(features_vec: list[float]) -> dict:
    """Run prediction with Neural Network models."""
    if not MODELS_NN:
        return {}
    X = np.array([features_vec])
    predictions = {}
    for target, pipe in MODELS_NN.items():
        val = float(pipe.predict(X)[0])
        predictions[target] = round(val, 3)
    return predictions


def clamp_predictions(predictions: dict) -> dict:
    """Clamp predictions to physically sensible ranges."""
    clamps = {
        "biodegradability":     (0.0, 1.0),
        "sustainability_score": (0.0, 100.0),
        "env_impact_score":     (0.0, 10.0),
        "density_g_cm3":        (0.7, 1.6),
        "tensile_strength_mpa": (1.0, 250.0),
        "elongation_pct":       (1.0, 600.0),
    }
    clamped = dict(predictions)
    for k, (lo, hi) in clamps.items():
        if k in clamped:
            clamped[k] = max(lo, min(hi, clamped[k]))
    return clamped


# ═════════════════════════════════════════════════════════════════════════════
# ROUTES
# ═════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/metadata")
def api_metadata():
    """Return model metadata and feature descriptions."""
    qsar_meta_path = MODELS / "metadata_qsar.json"
    qsar_meta = {}
    if qsar_meta_path.exists():
        with open(qsar_meta_path) as f:
            qsar_meta = json.load(f)
    return jsonify({
        "features":         META.get("features", []),
        "base_features":    META.get("base_features", []),
        "reg_targets":      META.get("reg_targets", []),
        "plastic_types":    META.get("plastic_types", []),
        "metrics":          META.get("metrics", {}),
        "metrics_xgb":      META.get("metrics_xgb", {}),
        "xgboost_available": META.get("xgboost_available", False),
        "gnn_available":    GNN_MODEL is not None,
        "models_loaded":    len(MODELS_DICT),
        "xgb_models_loaded": len(MODELS_XGB),
        "qsar_available":   QSAR_MODEL is not None,
        "qsar_metrics":     qsar_meta.get("metrics", {}),
        "qsar_best_model":  qsar_meta.get("best_model", ""),
        "qsar_best_f1":     qsar_meta.get("best_f1", 0),
        "qsar_threshold":   QSAR_THRESHOLD if QSAR_MODEL else None,
    })


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    Predict all properties for a given plastic formulation (slider inputs).

    Expected JSON body:
    {
      "bio_based": 0,
      "crystallinity": 0.4,
      "chain_length": 150,
      "polar_groups": 1,
      "aromatic_rings": 0,
      "cross_link": 0,
      "additive_plasticizer": 0.05,
      "additive_filler": 0.05
    }
    """
    if not MODELS_DICT:
        return jsonify({"error": "Models not loaded. Run train_models.py first."}), 503

    data = request.get_json()
    if not data:
        return jsonify({"error": "No JSON body provided"}), 400

    try:
        features      = engineer_features(data)
        feature_names = META.get("features", [])

        # Model toggle flags (default: all enabled)
        use_gbm = data.get("use_gbm", True)
        use_xgb = data.get("use_xgb", True)
        use_nn  = data.get("use_nn",  True)
        use_gnn = data.get("use_gnn", True)

        # GBM predictions
        predictions_gbm = {}
        if use_gbm:
            predictions_gbm = predict_with_models(features, feature_names)
        predictions_gbm = clamp_predictions(predictions_gbm)

        # XGBoost predictions
        predictions_xgb = {}
        if use_xgb:
            predictions_xgb = predict_with_xgb(features, feature_names)
        predictions_xgb = clamp_predictions(predictions_xgb)

        # NN predictions
        predictions_nn = {}
        if use_nn:
            predictions_nn = predict_with_nn(features)
        predictions_nn = clamp_predictions(predictions_nn)

        # GNN prediction (feature-based since no SMILES in slider mode)
        predictions_gnn = {}
        if use_gnn and GNN_MODEL is not None:
            try:
                predictions_gnn = _gnn_predict_from_features(data)
            except Exception as e:
                predictions_gnn = {"error": str(e)}

        # Ensemble: average enabled models
        model_preds = []
        if use_gbm:
            model_preds.append(predictions_gbm)
        if use_xgb:
            model_preds.append(predictions_xgb)
        if use_nn:
            model_preds.append(predictions_nn)
        if use_gnn and GNN_MODEL is not None and predictions_gnn and "error" not in predictions_gnn:
            model_preds.append(predictions_gnn)

        predictions_ensemble = {}
        if model_preds:
            all_keys = set()
            for d in model_preds:
                all_keys |= set(d.keys())
            for k in all_keys:
                vals = [d.get(k) for d in model_preds if k in d and isinstance(d.get(k), (int, float))]
                predictions_ensemble[k] = round(sum(vals) / len(vals), 3) if vals else 0

        # Recommender analysis
        from utils.recommender import PlasticRecommender
        rec = PlasticRecommender()
        analysis = rec.full_analysis(predictions_ensemble, data)

        models_used = []
        if use_gbm and predictions_gbm: models_used.append("gbm")
        if use_xgb and predictions_xgb: models_used.append("xgb")
        if use_nn  and predictions_nn:  models_used.append("nn")
        if use_gnn and GNN_MODEL is not None and predictions_gnn and "error" not in predictions_gnn:
            models_used.append("gnn")

        return jsonify({
            "input_features":     data,
            "predictions":        predictions_ensemble,
            "predictions_gbm":    predictions_gbm,
            "predictions_xgb":    predictions_xgb,
            "predictions_nn":     predictions_nn,
            "predictions_gnn":    predictions_gnn,
            "analysis":           analysis,
            "models_used":        models_used,
            "model_info": {
                "gbm_available":  bool(predictions_gbm),
                "xgb_available":  bool(predictions_xgb),
                "gnn_available":  bool(predictions_gnn) and "error" not in predictions_gnn,
                "ensemble_used":  len(models_used) > 0,
            }
        })

    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500


@app.route("/api/predict/smiles", methods=["POST"])
def api_predict_smiles():
    """
    Predict all properties from a SMILES string.

    Expected JSON body:
    {
      "smiles": "CC(=O)OCC",
      "cross_link": 0,              (optional override)
      "additive_plasticizer": 0.0,  (optional override)
      "additive_filler": 0.0        (optional override)
    }
    """
    data = request.get_json()
    if not data or "smiles" not in data:
        return jsonify({"error": "Provide JSON with 'smiles' key"}), 400

    smiles = data["smiles"].strip()

    try:
        from utils.smiles_parser import SMILESParser
        parser = SMILESParser()
    except ImportError:
        return jsonify({"error": "RDKit not installed. Run: pip install rdkit"}), 503

    parsed = parser.parse(smiles)
    if not parsed["valid"]:
        return jsonify({"error": parsed.get("error", "Invalid SMILES")}), 400

    features_dict = parsed["features"]
    graph         = parsed["graph"]
    metadata      = parsed["metadata"]

    # Allow manual overrides of additive fields
    for override_key in ("cross_link", "additive_plasticizer", "additive_filler", "bio_based"):
        if override_key in data:
            features_dict[override_key] = data[override_key]

    feature_names = META.get("features", [])
    features_vec  = engineer_features(features_dict)

    # Model toggle flags (default: all enabled)
    use_gbm = data.get("use_gbm", True)
    use_xgb = data.get("use_xgb", True)
    use_nn  = data.get("use_nn",  True)
    use_gnn = data.get("use_gnn", True)

    # GBM predictions
    predictions_gbm = {}
    if use_gbm:
        predictions_gbm = predict_with_models(features_vec, feature_names)
    predictions_gbm = clamp_predictions(predictions_gbm)

    # XGBoost predictions
    predictions_xgb = {}
    if use_xgb:
        predictions_xgb = predict_with_xgb(features_vec, feature_names)
    predictions_xgb = clamp_predictions(predictions_xgb)

    # NN predictions
    predictions_nn = {}
    if use_nn:
        predictions_nn = predict_with_nn(features_vec)
    predictions_nn = clamp_predictions(predictions_nn)

    # GNN predictions (on actual molecular graph)
    predictions_gnn = {}
    if use_gnn and GNN_MODEL is not None:
        try:
            raw_gnn = GNN_MODEL.predict_all(graph)
            predictions_gnn = clamp_predictions(raw_gnn)
        except Exception as e:
            predictions_gnn = {"error": str(e)}

    # Ensemble
    model_preds = []
    if use_gbm:
        model_preds.append(predictions_gbm)
    if use_xgb:
        model_preds.append(predictions_xgb)
    if use_nn:
        model_preds.append(predictions_nn)
    if use_gnn and GNN_MODEL is not None and predictions_gnn and "error" not in predictions_gnn:
        model_preds.append(predictions_gnn)

    predictions_ensemble = {}
    if model_preds:
        all_keys = set()
        for d in model_preds:
            all_keys |= set(d.keys())
        for k in all_keys:
            vals = [d.get(k) for d in model_preds if k in d and isinstance(d.get(k), (int, float))]
            if vals:
                predictions_ensemble[k] = round(sum(vals) / len(vals), 3)

    # Recommender analysis
    from utils.recommender import PlasticRecommender
    rec = PlasticRecommender()
    analysis = rec.full_analysis(predictions_ensemble, features_dict)

    models_used = []
    if use_gbm and predictions_gbm: models_used.append("gbm")
    if use_xgb and predictions_xgb: models_used.append("xgb")
    if use_nn  and predictions_nn:  models_used.append("nn")
    if use_gnn and GNN_MODEL is not None and predictions_gnn and "error" not in predictions_gnn:
        models_used.append("gnn")

    return jsonify({
        "smiles":             smiles,
        "molecular_info":     metadata,
        "extracted_features": features_dict,
        "predictions":        predictions_ensemble,
        "predictions_gbm":    predictions_gbm,
        "predictions_xgb":    predictions_xgb,
        "predictions_nn":     predictions_nn,
        "predictions_gnn":    predictions_gnn,
        "analysis":           analysis,
        "models_used":        models_used,
        "model_info": {
            "gbm_available":  bool(predictions_gbm),
            "xgb_available":  bool(predictions_xgb),
            "nn_available":   bool(predictions_nn),
            "gnn_available":  bool(predictions_gnn) and "error" not in predictions_gnn,
            "ensemble_used":  len(models_used) > 0,
        }
    })


@app.route("/api/predict/qsar", methods=["POST"])
def api_predict_qsar():
    """
    Predict biodegradability using the QSAR-trained model.
    Accepts:
      JSON with "descriptors":
        - array of 41 floats (backward-compat positional)
        - dict of {name: value} (named descriptors, any set)
      JSON with "smiles" (compute RDKit descriptors on the fly)
      Multipart CSV upload (any descriptor columns)
    Returns SHAP explanations for each prediction.
    """
    if QSAR_MODEL is None or QSAR_ALIGNER is None:
        return jsonify({"error": "QSAR model not loaded. Run 'python models/train_qsar.py' first."}), 503

    thr = QSAR_THRESHOLD

    def _build_explanation(X_row, prob):
        entry = {
            "prediction": "RB" if prob >= thr else "NRB",
            "probability": round(prob, 4),
            "score": round(prob, 4),
            "class": int(prob >= thr),
            "threshold": thr,
        }
        if QSAR_EXPLAINER is not None and QSAR_FEATURE_NAMES:
            try:
                expl = QSAR_EXPLAINER.explain(X_row.reshape(1, -1), 0)
                if "shap_unavailable" not in expl:
                    entry["shap"] = {
                        "top_positive": expl.get("top_positive", [])[:5],
                        "top_negative": expl.get("top_negative", [])[:5],
                        "all_contributions": expl.get("all_contributions", [])[:10],
                    }
            except Exception:
                pass
        return entry

    # ── Handle CSV upload ──────────────────────────────────────────────────
    uploaded = request.files.get("file")
    if uploaded:
        t0 = time.time()
        sep = request.form.get("separator", ";")
        if sep == "\\t":
            sep = "\t"
        raw_text = uploaded.read().decode("utf-8", errors="replace")
        t1 = time.time()

        # Auto-detect header (mirrors load_descriptor_csv logic):
        # header only if ALL values in first row are non-numeric
        first_line = raw_text.split("\n")[0].strip()
        is_header_row = False
        if first_line:
            vals = first_line.split(sep)
            is_header_row = vals and all(not _is_numeric(v) for v in vals)

        if is_header_row:
            df = pd.read_csv(io.StringIO(raw_text), sep=sep)
        else:
            from utils.descriptor_registry import QSAR_POSITION_MAP
            df = pd.read_csv(io.StringIO(raw_text), sep=sep, header=None)
            col_names = []
            seen = {}
            for i in range(len(df.columns)):
                name = QSAR_POSITION_MAP.get(i)
                if name:
                    if name in seen:
                        seen[name] += 1
                        col_names.append(f"{name}_{seen[name]}")
                    else:
                        seen[name] = 0
                        col_names.append(name)
                else:
                    col_names.append(f"desc_{i}")
            df.columns = col_names
            # Last column is typically the label (RB/NRB) in headerless QSAR format
            if len(df.columns) > 1:
                df = df.iloc[:, :-1]

        df = df.apply(pd.to_numeric, errors="coerce")
        t2 = time.time()
        print(f"  QSAR CSV: read {len(df)} rows x {len(df.columns)} cols, parse={t1-t0:.3f}s load={t2-t1:.3f}s")

        X_aligned = QSAR_ALIGNER.transform(df)
        t3 = time.time()
        print(f"  QSAR CSV: align={t3-t2:.3f}s expected={len(QSAR_ALIGNER.expected_columns_)} cols")

        probs = QSAR_MODEL.predict_proba(X_aligned)[:, 1]
        t4 = time.time()
        print(f"  QSAR CSV: predict={t4-t3:.3f}s")

        results = []
        for i in range(len(probs)):
            p = float(probs[i])
            results.append({
                "prediction": "RB" if p >= thr else "NRB",
                "probability": round(p, 4),
                "score": round(p, 4),
                "class": int(p >= thr),
                "threshold": thr,
            })
        t5 = time.time()
        print(f"  QSAR CSV: build_results={t5-t4:.3f}s total={t5-t0:.3f}s")

        return jsonify({
            "total": len(results),
            "rb_count": sum(1 for r in results if r["prediction"] == "RB"),
            "nrb_count": sum(1 for r in results if r["prediction"] == "NRB"),
            "results": results,
        })

    # ── Handle JSON ────────────────────────────────────────────────────────
    data = request.get_json()
    if not data or "descriptors" not in data:
        return jsonify({"error": "Provide JSON with 'descriptors' (array or dict) or upload a CSV file"}), 400

    desc = data["descriptors"]

    # Named descriptors: {"MolLogP": 3.5, "TPSA": 80, ...}
    if isinstance(desc, dict):
        df = pd.DataFrame([desc])
    elif isinstance(desc, (list, tuple)):
        if QSAR_FEATURE_NAMES and len(desc) == len(QSAR_FEATURE_NAMES):
            df = pd.DataFrame([desc], columns=QSAR_FEATURE_NAMES)
        elif len(desc) >= 41:
            arr = list(desc[:len(QSAR_FEATURE_NAMES)]) if QSAR_FEATURE_NAMES else list(desc[:41])
            cols = QSAR_FEATURE_NAMES[:len(arr)] if QSAR_FEATURE_NAMES else None
            df = pd.DataFrame([arr], columns=cols)
        else:
            return jsonify({
                "error": f"Expected {len(QSAR_FEATURE_NAMES) if QSAR_FEATURE_NAMES else 41} descriptor values, got {len(desc)}",
                "hint": "Provide a dict of {descriptor_name: value} for automatic alignment"
            }), 400
    else:
        return jsonify({"error": "'descriptors' must be an array or object"}), 400

    X_aligned = QSAR_ALIGNER.transform(df)
    prob = float(QSAR_MODEL.predict_proba(X_aligned)[0, 1])
    result = _build_explanation(X_aligned[0], prob)

    return jsonify(result)


def _gnn_predict_from_features(features_dict: dict) -> dict:
    """
    Generate a representative SMILES from feature dict and run the GNN.
    Used when no SMILES is provided (slider-mode prediction).
    """
    if GNN_MODEL is None:
        return {}

    from utils.smiles_parser import SMILESParser

    # Choose representative SMILES based on features
    aromatic = float(features_dict.get("aromatic_rings", 0))
    bio      = float(features_dict.get("bio_based", 0))
    polar    = float(features_dict.get("polar_groups", 1))

    if bio and polar >= 2:
        smiles = "OCC(O)CO"               # glycerol-like (bio, polar)
    elif bio:
        smiles = "CC(O)C(=O)OCC(C)C(=O)O"  # PLA-like
    elif aromatic >= 2:
        smiles = "O=C(OCCO)c1ccccc1C(=O)OCCO"  # PET-like
    elif aromatic == 1:
        smiles = "C(c1ccccc1)CC(c1ccccc1)C"    # PS-like
    else:
        smiles = "CCCCCCCCCC"             # polyethylene-like

    parser = SMILESParser()
    result = parser.parse(smiles)
    if not result["valid"]:
        return {}

    raw = GNN_MODEL.predict_all(result["graph"])
    return clamp_predictions(raw)


@app.route("/api/model-comparison")
def api_model_comparison():
    """Return GBM vs XGBoost vs GNN metrics for comparison."""
    metrics_gbm = META.get("metrics", {})
    metrics_xgb = META.get("metrics_xgb", {})
    metrics_gnn = META.get("metrics", {}).get("gnn", {})

    targets = META.get("reg_targets", [])
    comparison = []
    for t in targets:
        entry = {
            "target": t,
            "label":  t.replace("_", " ").title(),
            "gbm":    metrics_gbm.get(t, {}),
            "xgb":    metrics_xgb.get(t, {}),
            "gnn":    metrics_gnn.get(t, {}),
        }
        comparison.append(entry)

    return jsonify({
        "comparison":       comparison,
        "xgb_available":    META.get("xgboost_available", False),
        "gnn_available":    GNN_MODEL is not None,
        "nn_metrics":       metrics_gbm.get("neural_network", {}),
    })


@app.route("/api/library")
def api_library():
    """Return the full plastic reference library."""
    from utils.recommender import PLASTIC_LIBRARY
    return jsonify(PLASTIC_LIBRARY)


@app.route("/api/rankings")
def api_rankings():
    """Return plastics ranked by sustainability score."""
    from utils.recommender import PLASTIC_LIBRARY
    ranked = sorted(
        [{"name": k, **v} for k, v in PLASTIC_LIBRARY.items()],
        key=lambda x: x["sustainability_score"],
        reverse=True,
    )
    return jsonify(ranked)


@app.route("/api/compare")
def api_compare():
    """
    Compare multiple plastics by name.
    Query param: ?names=PET,PLA,PHA
    """
    from utils.recommender import PLASTIC_LIBRARY
    names_param = request.args.get("names", "")
    names = [n.strip() for n in names_param.split(",") if n.strip()]

    if not names:
        return jsonify({"error": "Provide ?names=PET,PLA,..."}), 400

    result = {n: PLASTIC_LIBRARY[n] for n in names if n in PLASTIC_LIBRARY}
    missing = [n for n in names if n not in PLASTIC_LIBRARY]
    return jsonify({"plastics": result, "missing": missing})


@app.route("/static/<path:filename>")
def static_files(filename):
    return send_from_directory(STATIC, filename)


# ── Batch CSV helpers ──────────────────────────────────────────────────────────

def map_external_features(row_values, n_features):
    """Map arbitrary numerical descriptors to platform features."""
    vals = [float(v) for v in row_values[:n_features]]
    n = len(vals)

    # Normalize using column statistics
    mean_val = sum(vals) / max(n, 1)
    max_val = max(vals) if vals else 1
    min_val = min(vals) if vals else 0
    range_val = max_val - min_val if max_val != min_val else 1

    # Map to platform features using reasonable heuristics
    # These are approximations to test the pipeline
    return {
        'bio_based': 1 if mean_val < 2 else 0,
        'crystallinity': min(0.95, max(0.05, (vals[0] - min_val) / range_val)) if n > 0 else 0.4,
        'chain_length': min(400, max(50, 50 + vals[min(7, n-1)] * 5)) if n > 7 else 150,
        'polar_groups': min(4, max(0, round(vals[min(9, n-1)]))) if n > 9 else 1,
        'aromatic_rings': min(3, max(0, round(vals[min(4, n-1)]))) if n > 4 else 0,
        'cross_link': 1 if (n > 5 and vals[5] > 0.5) else 0,
        'additive_plasticizer': min(0.45, max(0, vals[min(3, n-1)] / 20)) if n > 3 else 0.05,
        'additive_filler': min(0.30, max(0, vals[min(6, n-1)] / 20)) if n > 6 else 0.05,
    }


@app.route("/api/batch-predict", methods=["POST"])
def api_batch_predict():
    """
    Batch predict from a CSV file upload.

    Accepts multipart/form-data with:
      - file: CSV file
      - separator: delimiter (default ';')
      - has_header: 'true'/'false' (default 'false')
      - label_column: index or -1 (last) or -2 (no labels), default '-1'
    """
    if not MODELS_DICT:
        return jsonify({"error": "Models not loaded. Run train_models.py first."}), 503

    t0 = time.time()

    # ── Parse form parameters ──────────────────────────────────────────────
    uploaded = request.files.get("file")
    if not uploaded:
        return jsonify({"error": "No file uploaded. Attach a CSV with field name 'file'."}), 400

    separator   = request.form.get("separator", ";")
    has_header  = request.form.get("has_header", "false").lower() == "true"
    label_col   = int(request.form.get("label_column", "-1"))

    # Handle tab literal
    if separator == "\\t":
        separator = "\t"

    # ── Read CSV ───────────────────────────────────────────────────────────
    try:
        raw_text = uploaded.read().decode("utf-8", errors="replace")
        reader   = csv.reader(io.StringIO(raw_text), delimiter=separator)
        rows     = list(reader)
    except Exception as e:
        return jsonify({"error": f"CSV parse error: {e}"}), 400

    if not rows:
        return jsonify({"error": "CSV file is empty."}), 400

    header = None
    if has_header:
        header = rows.pop(0)

    if not rows:
        return jsonify({"error": "CSV file has no data rows."}), 400

    # ── Determine feature / label split ─────────────────────────────────────
    n_cols       = len(rows[0])
    no_labels    = (label_col == -2)
    feature_names_meta = META.get("features", [])
    n_features   = len(feature_names_meta) if feature_names_meta else 11

    results      = []
    actuals      = []
    predictions_list = []

    for row_idx, row in enumerate(rows):
        # Skip empty / short rows
        if not row or all(c.strip() == "" for c in row):
            continue

        try:
            numeric_vals = [float(v.strip()) for v in row if v.strip() != ""]
        except ValueError:
            continue  # skip non-numeric rows

        if len(numeric_vals) == 0:
            continue

        # Extract label if present
        actual_label = None
        if not no_labels:
            if label_col == -1:
                actual_label = numeric_vals[-1]
                descriptor_vals = numeric_vals[:-1]
            elif 0 <= label_col < len(numeric_vals):
                actual_label = numeric_vals[label_col]
                descriptor_vals = numeric_vals[:label_col] + numeric_vals[label_col+1:]
            else:
                descriptor_vals = numeric_vals
        else:
            descriptor_vals = numeric_vals

        if len(descriptor_vals) == 0:
            continue

        # Map external descriptors → platform feature dict
        mapped = map_external_features(descriptor_vals, n_features)

        # Engineer features and predict
        features_vec = engineer_features(mapped)

        preds_gbm = predict_with_models(features_vec, feature_names_meta)
        preds_gbm = clamp_predictions(preds_gbm)

        preds_xgb = predict_with_xgb(features_vec, feature_names_meta)
        preds_xgb = clamp_predictions(preds_xgb)

        # Ensemble
        preds_ens = {}
        all_keys = set(preds_gbm) | set(preds_xgb)
        for k in all_keys:
            vals = [v for v in [preds_gbm.get(k), preds_xgb.get(k)] if v is not None]
            preds_ens[k] = round(sum(vals) / len(vals), 3)

        bio_score = preds_ens.get("biodegradability", 0)
        predicted_class = 1 if bio_score >= 0.5 else 0

        entry = {
            "row": row_idx,
            "biodegradability": bio_score,
            "predicted_class": predicted_class,
            "predictions": preds_ens,
        }

        if actual_label is not None:
            actual_class = int(round(float(actual_label)))
            entry["actual"] = actual_class
            entry["correct"] = (predicted_class == actual_class)
            actuals.append(actual_class)
        else:
            actuals.append(None)

        predictions_list.append(predicted_class)
        results.append(entry)

    elapsed = round(time.time() - t0, 2)

    if not results:
        return jsonify({"error": "No valid data rows found in CSV."}), 400

    # ── Compute metrics if labels exist ─────────────────────────────────────
    metrics = {}
    valid_actuals = [a for a in actuals if a is not None]
    if valid_actuals and not no_labels:
        y_true = [r["actual"] for r in results if "actual" in r]
        y_pred = [r["predicted_class"] for r in results if "actual" in r]

        n_total  = len(y_true)
        correct  = sum(1 for a, p in zip(y_true, y_pred) if a == p)
        accuracy = correct / n_total if n_total else 0

        # Confusion matrix components
        tp = sum(1 for a, p in zip(y_true, y_pred) if a == 1 and p == 1)
        tn = sum(1 for a, p in zip(y_true, y_pred) if a == 0 and p == 0)
        fp = sum(1 for a, p in zip(y_true, y_pred) if a == 0 and p == 1)
        fn = sum(1 for a, p in zip(y_true, y_pred) if a == 1 and p == 0)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        metrics = {
            "accuracy":  round(accuracy, 4),
            "precision": round(precision, 4),
            "recall":    round(recall, 4),
            "f1":        round(f1, 4),
            "confusion_matrix": {
                "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            },
            "total":     n_total,
        }

    # ── Summary stats ──────────────────────────────────────────────────────
    bio_scores = [r["biodegradability"] for r in results]
    summary = {
        "total_molecules":   len(results),
        "mean_biodeg":       round(sum(bio_scores) / len(bio_scores), 4),
        "predicted_rb":      sum(1 for r in results if r["predicted_class"] == 1),
        "predicted_nrb":     sum(1 for r in results if r["predicted_class"] == 0),
        "elapsed_seconds":   elapsed,
    }

    return jsonify({
        "predictions": results,
        "metrics":     metrics,
        "summary":     summary,
    })


# ── Dev entrypoint ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5050)
