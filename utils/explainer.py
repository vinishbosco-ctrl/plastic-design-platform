"""
explainer.py
-------------
Per-prediction explainability using SHAP.

For every prediction, identifies:
  - Most important positive features (pushing toward biodegradable)
  - Most important negative features (pushing toward non-biodegradable)
  - Feature contributions with chemical interpretations
"""

import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

from .descriptor_registry import describe_descriptor, get_impact


class PredictionExplainer:
    """
    Wraps SHAP to provide per-prediction explanations.
    Works with tree-based models (XGBoost, RandomForest, etc.).
    """

    def __init__(self, model, feature_names: list[str], background_data: np.ndarray | None = None):
        self.model = model
        self.feature_names = feature_names
        self.background_data = background_data
        self.explainer_ = None

        if SHAP_AVAILABLE:
            try:
                if hasattr(model, "predict_proba"):
                    predict_fn = model.predict_proba
                else:
                    predict_fn = model.predict
                self.explainer_ = shap.Explainer(predict_fn, background_data, feature_names=feature_names)
            except Exception:
                try:
                    self.explainer_ = shap.TreeExplainer(model, feature_names=feature_names)
                except Exception:
                    self.explainer_ = None

    def explain(self, X: np.ndarray, sample_idx: int = 0) -> dict:
        """
        Generate explanation for a single prediction.

        Returns:
        {
            "probability": float,
            "prediction": "RB" or "NRB",
            "top_positive": [{"name": str, "value": float, "impact": float, "interpretation": str, "effect": str}, ...],
            "top_negative": [{"name": str, "value": float, "impact": float, "interpretation": str, "effect": str}, ...],
            "shap_values": list[float],
            "feature_values": list[float],
        }
        """
        if self.explainer_ is None or not SHAP_AVAILABLE:
            return self._fallback_explanation(X, sample_idx)

        try:
            shap_values = self.explainer_(X)

            # Handle 3D SHAP output (predict_proba → [samples, features, classes])
            raw_vals = shap_values.values
            raw_base = shap_values.base_values
            is_multiclass = (raw_vals.ndim == 3)
            if is_multiclass:
                vals = raw_vals[sample_idx, :, 1]
                base = raw_base[sample_idx, 1] if raw_base.ndim == 2 else raw_base[sample_idx]
            elif isinstance(raw_vals, list):
                vals = raw_vals[1][sample_idx]
                base = raw_base[1] if isinstance(raw_base, list) else raw_base[sample_idx]
            else:
                vals = raw_vals[sample_idx]
                base = raw_base[sample_idx]

            # Get probability
            if hasattr(self.model, "predict_proba"):
                prob = float(self.model.predict_proba(X[sample_idx:sample_idx+1])[0, 1])
            else:
                prob = float(self.model.predict(X[sample_idx:sample_idx+1])[0])

            # Build feature contributions
            contributions = []
            for i, name in enumerate(self.feature_names):
                if i < len(vals):
                    contributions.append({
                        "name": name,
                        "value": float(X[sample_idx, i]) if X.shape[1] > i else 0.0,
                        "impact": float(vals[i]),
                        "interpretation": describe_descriptor(name),
                        "effect": "positive" if vals[i] > 0 else "negative",
                        "direction": get_impact(name),
                    })

            # Sort by absolute impact
            contributions.sort(key=lambda c: abs(c["impact"]), reverse=True)

            top_positive = [c for c in contributions if c["effect"] == "positive"][:5]
            top_negative = [c for c in contributions if c["effect"] == "negative"][:5]

            return {
                "probability": round(prob, 4),
                "prediction": "RB" if prob >= 0.5 else "NRB",
                "top_positive": top_positive,
                "top_negative": top_negative,
                "all_contributions": contributions[:15],
            }

        except Exception as e:
            return self._fallback_explanation(X, sample_idx, error=str(e))

    def _fallback_explanation(self, X, sample_idx=0, error=""):
        """Fallback when SHAP is not available."""
        if hasattr(self.model, "predict_proba"):
            prob = float(self.model.predict_proba(X[sample_idx:sample_idx+1])[0, 1])
        else:
            prob = 0.5

        # Try feature importances as a proxy
        importances = []
        if hasattr(self.model, "feature_importances_"):
            fi = self.model.feature_importances_
            for i, name in enumerate(self.feature_names):
                if i < len(fi):
                    importances.append({
                        "name": name,
                        "value": float(X[sample_idx, i]) if X.shape[1] > i else 0,
                        "importance": float(fi[i]),
                        "interpretation": describe_descriptor(name),
                    })
            importances.sort(key=lambda c: c["importance"], reverse=True)

        return {
            "probability": round(prob, 4),
            "prediction": "RB" if prob >= 0.5 else "NRB",
            "shap_unavailable": True,
            "note": "SHAP not available. Install with: pip install shap",
            "feature_importances": importances[:10] if importances else [],
        }

    def explain_batch(self, X: np.ndarray) -> list[dict]:
        """Generate explanations for all samples."""
        return [self.explain(X, i) for i in range(X.shape[0])]
