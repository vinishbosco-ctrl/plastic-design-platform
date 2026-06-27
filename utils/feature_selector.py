"""
feature_selector.py
--------------------
Automated feature selection using SHAP, mutual information, and model importance.

Determines the most useful molecular descriptors for biodegradability prediction.
"""

import warnings
from pathlib import Path

import numpy as np
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

warnings.filterwarnings("ignore")

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


def mutual_information_ranking(X, y, feature_names, k=20):
    """Rank features by mutual information with the target."""
    mi_scores = mutual_info_classif(X, y, random_state=42)
    indices = np.argsort(mi_scores)[::-1]
    ranked = [(feature_names[i], mi_scores[i]) for i in indices[:k]]
    return ranked, mi_scores


def xgboost_importance_ranking(X, y, feature_names, k=20):
    """Rank features using XGBoost feature importance."""
    if not XGBOOST_AVAILABLE:
        return [], np.array([])
    model = xgb.XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, verbosity=0, n_jobs=-1,
    )
    model.fit(X, y)
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    ranked = [(feature_names[i], importances[i]) for i in indices[:k]]
    return ranked, importances, model


def shap_ranking(model, X, feature_names, k=20):
    """Rank features using SHAP values."""
    if not SHAP_AVAILABLE:
        return []
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        indices = np.argsort(mean_abs_shap)[::-1]
        ranked = [(feature_names[i], mean_abs_shap[i]) for i in indices[:k]]
        return ranked
    except Exception:
        return []


def ensemble_feature_selection(X, y, feature_names, n_select=None):
    """
    Combine multiple selection methods to find the most robust features.
    Returns the names of selected features.
    """
    n_features = X.shape[1]
    if n_select is None:
        n_select = min(n_features, 30)

    # 1. Mutual information
    mi_ranked, mi_scores = mutual_information_ranking(X, y, feature_names, k=n_features)

    # 2. XGBoost importance
    xgb_ranked, xgb_importances, xgb_model = xgboost_importance_ranking(
        X, y, feature_names, k=n_features
    )

    # 3. SHAP (needs a model)
    shap_ranked = shap_ranking(xgb_model, X, feature_names, k=n_features)

    # Score each feature by its average rank across methods
    scores = {name: 0.0 for name in feature_names}
    n = len(feature_names)

    for rank, (name, _) in enumerate(mi_ranked):
        scores[name] += (1 - rank / n) * 0.4
    for rank, (name, _) in enumerate(xgb_ranked):
        scores[name] += (1 - rank / n) * 0.35
    for rank, (name, _) in enumerate(shap_ranked):
        scores[name] += (1 - rank / n) * 0.25

    sorted_features = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    selected = [f[0] for f in sorted_features[:n_select]]

    print(f"  Feature selection: {len(selected)}/{n_features} selected")
    top5 = sorted_features[:5]
    for name, score in top5:
        print(f"    {name}: {score:.4f}")

    return selected, xgb_model


def select_features_cv(X, y, feature_names, min_features=10, max_features=40, step=5, cv_folds=5):
    """
    Find optimal number of features via cross-validation.
    """
    n_features = X.shape[1]
    max_features = min(max_features, n_features)
    selected_names, _ = ensemble_feature_selection(X, y, feature_names, n_select=max_features)
    name_to_idx = {name: i for i, name in enumerate(feature_names)}

    best_score = 0
    best_n = min_features
    scores = []

    for n in range(min_features, max_features + 1, step):
        n = min(n, len(selected_names))
        subset = [name_to_idx[name] for name in selected_names[:n]]
        X_subset = X[:, subset]
        if XGBOOST_AVAILABLE:
            model = xgb.XGBClassifier(
                n_estimators=100, max_depth=4, learning_rate=0.05,
                random_state=42, verbosity=0, n_jobs=-1,
            )
        else:
            from sklearn.ensemble import RandomForestClassifier
            model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        try:
            aucs = cross_val_score(model, X_subset, y, cv=cv, scoring="roc_auc")
            mean_auc = aucs.mean()
        except Exception:
            mean_auc = 0
        scores.append((n, mean_auc))
        if mean_auc > best_score:
            best_score = mean_auc
            best_n = n

    for n, s in scores:
        print(f"    {n:3d} features: CV AUC = {s:.4f}")
    print(f"  Optimal: {best_n} features (AUC={best_score:.4f})")

    return selected_names[:best_n]
