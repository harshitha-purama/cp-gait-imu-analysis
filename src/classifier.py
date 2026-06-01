"""
Gait Classification Pipeline
==============================
Leave-One-Subject-Out (LOSO) cross-validation with:
  - Random Forest   (ensemble, handles non-linear boundaries)
  - SVM + RBF       (margin-based, good for high-dim features)
  - Gradient Boost  (sequential boosting, best single-model baseline)

LOSO ensures there is zero data leakage across subjects — critical
for medical ML validation.

Post-processing:
  - Feature importance ranking (RF + GB)
  - Per-class precision / recall / F1
  - Confusion matrix
  - ROC-AUC (one-vs-rest)
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.base import clone
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from joblib import Parallel, delayed
import warnings

warnings.filterwarnings("ignore")

LABEL_ORDER = ["healthy", "hemiplegic_cp", "diplegic_cp", "ataxic_cp"]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_xy(df: pd.DataFrame):
    """Split feature DataFrame into X (features), y (labels), groups (subjects)."""
    meta_cols = {"label", "subject_id", "window_idx"}
    feature_cols = [c for c in df.columns if c not in meta_cols]

    X = df[feature_cols].values.astype(float)
    y = df["label"].values
    groups = df["subject_id"].values if "subject_id" in df.columns else None

    return X, y, groups, feature_cols


# ── LOSO Cross-Validation ────────────────────────────────────────────────────

def loso_cross_validate(
    feature_df: pd.DataFrame,
    models: Dict,
    verbose: bool = True
) -> Dict:
    """
    Leave-One-Subject-Out cross-validation.

    Each fold: train on all subjects except one, test on that subject.
    This is the gold-standard evaluation protocol for wearable gait studies.

    Parameters
    ----------
    feature_df : DataFrame from extract_all_features (all subjects combined)
    models     : dict name → sklearn estimator
    verbose    : print per-fold progress

    Returns
    -------
    results : dict with per-model metrics, predictions, and fold-level scores
    """
    X, y, groups, feat_names = _get_xy(feature_df)
    le = LabelEncoder()
    le.fit(LABEL_ORDER)
    y_enc = le.transform(y)

    subjects = np.unique(groups)

    def _run_fold(test_subj):
        mask_test  = groups == test_subj
        mask_train = ~mask_test
        X_train, y_train = X[mask_train], y_enc[mask_train]
        X_test,  y_true  = X[mask_test],  y_enc[mask_test]
        fold_results = {}
        for name, clf_template in models.items():
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler",  StandardScaler()),
                ("clf",     clone(clf_template)),
            ])
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            fold_results[name] = {
                "preds": y_pred.tolist(),
                "trues": y_true.tolist(),
                "acc":   float(np.mean(y_pred == y_true)),
            }
        return fold_results

    if verbose:
        print(f"  Running {len(subjects)} LOSO folds …")

    fold_outputs = [_run_fold(s) for s in subjects]

    results = {name: {"preds": [], "trues": [], "fold_acc": []} for name in models}
    for fold_out in fold_outputs:
        for name in models:
            results[name]["preds"].extend(fold_out[name]["preds"])
            results[name]["trues"].extend(fold_out[name]["trues"])
            results[name]["fold_acc"].append(fold_out[name]["acc"])

    if verbose:
        for name in models:
            print(f"    {name}: mean fold acc = "
                  f"{np.mean(results[name]['fold_acc']):.2%}")

    # Compute aggregate metrics
    for name in models:
        trues = np.array(results[name]["trues"])
        preds = np.array(results[name]["preds"])

        results[name]["mean_acc"] = float(np.mean(results[name]["fold_acc"]))
        results[name]["std_acc"]  = float(np.std(results[name]["fold_acc"]))
        results[name]["cm"]       = confusion_matrix(trues, preds,
                                                     labels=range(len(le.classes_)))
        results[name]["report"]   = classification_report(
            trues, preds,
            target_names=le.classes_,
            output_dict=True,
            zero_division=0
        )

        # ROC-AUC (one-vs-rest, macro)
        try:
            from sklearn.preprocessing import label_binarize
            y_bin = label_binarize(trues, classes=range(len(le.classes_)))
            p_bin = label_binarize(preds, classes=range(len(le.classes_)))
            results[name]["roc_auc"] = float(
                roc_auc_score(y_bin, p_bin, multi_class="ovr", average="macro"))
        except Exception:
            results[name]["roc_auc"] = float("nan")

    results["label_encoder"] = le
    results["feature_names"] = feat_names
    return results


# ── Feature Importance ────────────────────────────────────────────────────────

def compute_feature_importance(
    feature_df: pd.DataFrame,
    top_n: int = 20
) -> pd.DataFrame:
    """
    Train a Random Forest and Gradient Boosting on the full dataset
    and return ranked feature importances.

    Used for clinical interpretability — identifying which gait parameters
    most distinguish CP sub-types from healthy gait.
    """
    X, y, _, feat_names = _get_xy(feature_df)
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    pipe_rf = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("clf",     RandomForestClassifier(n_estimators=200, random_state=42,
                                           n_jobs=-1)),
    ])
    pipe_gb = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("clf",     GradientBoostingClassifier(n_estimators=100,
                                               random_state=42)),
    ])

    pipe_rf.fit(X, y_enc)
    pipe_gb.fit(X, y_enc)

    imp_rf = pipe_rf.named_steps["clf"].feature_importances_
    imp_gb = pipe_gb.named_steps["clf"].feature_importances_

    importance_df = pd.DataFrame({
        "feature":    feat_names,
        "RF_importance": imp_rf,
        "GB_importance": imp_gb,
        "mean_importance": (imp_rf + imp_gb) / 2,
    }).sort_values("mean_importance", ascending=False).reset_index(drop=True)

    return importance_df.head(top_n)


# ── Default model definitions ─────────────────────────────────────────────────

def default_models() -> Dict:
    """
    RF + LinearSVM only for LOSO (both fast in parallel processes).
    GradientBoosting is used separately in compute_feature_importance.
    """
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=100, max_depth=None,
            min_samples_leaf=2, random_state=42, n_jobs=1),
        "LinearSVM": LinearSVC(
            C=1.0, max_iter=2000, random_state=42),
    }
