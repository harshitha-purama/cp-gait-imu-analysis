"""
Visualisation Module
=====================
Publication-quality plots for the CP gait analysis pipeline:
  1.  Raw vs filtered IMU signals (Butterworth effect)
  2.  SMV comparison across 4 gait classes
  3.  CP-specific feature distributions (violin plots)
  4.  Confusion matrices (per model)
  5.  Feature importance bar chart
  6.  LOSO accuracy summary
  7.  Symmetry Index radar chart (per class)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless backend for server / CI
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional

SAVE_DIR = Path("results")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

CLASS_COLORS = {
    "healthy":        "#2ecc71",
    "hemiplegic_cp":  "#e74c3c",
    "diplegic_cp":    "#3498db",
    "ataxic_cp":      "#f39c12",
}
LABEL_ORDER = ["healthy", "hemiplegic_cp", "diplegic_cp", "ataxic_cp"]
LABEL_NICE  = {
    "healthy":        "Healthy",
    "hemiplegic_cp":  "Hemiplegic CP",
    "diplegic_cp":    "Diplegic CP",
    "ataxic_cp":      "Ataxic CP",
}

plt.rcParams.update({
    "figure.dpi":      120,
    "font.family":     "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ── 1. Raw vs Filtered ────────────────────────────────────────────────────────

def plot_raw_vs_filtered(raw_df: pd.DataFrame, filt_df: pd.DataFrame,
                         subject_id=None, duration_s: float = 4.0,
                         fs: float = 100):
    """Compare raw and Butterworth-filtered Z-axis acceleration."""
    n = int(duration_s * fs)
    t = raw_df["time"].values[:n]
    raw_sig  = raw_df["acc_z_R"].values[:n]
    filt_sig = filt_df["acc_z_R"].values[:n]

    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    axes[0].plot(t, raw_sig,  color="#c0392b", lw=0.8, label="Raw")
    axes[0].set_ylabel("Acc Z (g)")
    axes[0].set_title(f"Raw IMU Signal — Subject {subject_id}")
    axes[0].legend(loc="upper right")

    axes[1].plot(t, filt_sig, color="#2980b9", lw=1.0, label="Butterworth LP")
    axes[1].set_ylabel("Acc Z (g)")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_title("After Butterworth Low-Pass (20 Hz)")
    axes[1].legend(loc="upper right")

    plt.tight_layout()
    path = SAVE_DIR / f"01_raw_vs_filtered_s{subject_id}.png"
    plt.savefig(path);  plt.close()
    print(f"  ✓ Saved {path}")


# ── 2. SMV per Class ──────────────────────────────────────────────────────────

def plot_smv_per_class(class_windows: Dict[str, pd.DataFrame],
                       duration_s: float = 4.0, fs: float = 100):
    """Plot SMV (right side) for 4 gait classes side-by-side."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    axes = axes.flatten()

    for ax, cls in zip(axes, LABEL_ORDER):
        if cls not in class_windows:
            continue
        w   = class_windows[cls]
        n   = min(int(duration_s * fs), len(w))
        t   = np.linspace(0, duration_s, n)
        smv = w["smv_R"].values[:n]
        ax.plot(t, smv, color=CLASS_COLORS[cls], lw=1.0)
        ax.set_title(LABEL_NICE[cls], fontweight="bold",
                     color=CLASS_COLORS[cls])
        ax.set_ylabel("SMV (g)")
        ax.set_xlabel("Time (s)")

    fig.suptitle("Signal Magnitude Vector — Bilateral Ankle IMU", y=1.01,
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = SAVE_DIR / "02_smv_per_class.png"
    plt.savefig(path, bbox_inches="tight");  plt.close()
    print(f"  ✓ Saved {path}")


# ── 3. CP Feature Distributions ──────────────────────────────────────────────

def plot_cp_feature_distributions(feature_df: pd.DataFrame):
    """Violin plots of the 6 key CP-specific features across classes."""
    cp_feats = [
        ("cadence_spm",          "Cadence (steps/min)"),
        ("cadence_variability",  "Cadence Variability (CV)"),
        ("stride_asym",          "Stride Length Asymmetry"),
        ("double_support_frac",  "Double Support Fraction"),
        ("symmetry_index_accel", "Symmetry Index — Accel (%)"),
        ("sample_entropy_R",     "Sample Entropy (right)"),
    ]

    df_plot = feature_df[["label"] + [f for f, _ in cp_feats]].copy()
    # Map to nice names for plotting
    df_plot["Gait Type"] = df_plot["label"].map(LABEL_NICE)

    palette = {v: CLASS_COLORS[k] for k, v in LABEL_NICE.items()}
    order   = [LABEL_NICE[c] for c in LABEL_ORDER if LABEL_NICE[c]
               in df_plot["Gait Type"].values]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    for ax, (feat, label) in zip(axes, cp_feats):
        if feat not in df_plot.columns:
            continue
        sns.violinplot(data=df_plot, x="Gait Type", y=feat,
                       palette=palette, order=order,
                       inner="quartile", ax=ax, cut=0, linewidth=0.8)
        ax.set_title(label, fontsize=10, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis="x", rotation=30, labelsize=8)

    fig.suptitle("CP-Specific Gait Feature Distributions", fontsize=13,
                 fontweight="bold", y=1.01)
    plt.tight_layout()
    path = SAVE_DIR / "03_cp_feature_distributions.png"
    plt.savefig(path, bbox_inches="tight");  plt.close()
    print(f"  ✓ Saved {path}")


# ── 4. Confusion Matrices ────────────────────────────────────────────────────

def plot_confusion_matrices(results: Dict):
    """One normalised confusion matrix per model in a single figure."""
    model_names = [k for k in results if k not in
                   ("label_encoder", "feature_names")]
    n_models = len(model_names)
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5))
    if n_models == 1:
        axes = [axes]

    le     = results["label_encoder"]
    labels = [LABEL_NICE.get(c, c) for c in le.classes_]

    for ax, name in zip(axes, model_names):
        cm  = results[name]["cm"].astype(float)
        cm_norm = cm / (cm.sum(axis=1, keepdims=True) + 1e-10)
        acc = results[name]["mean_acc"]
        auc = results[name].get("roc_auc", float("nan"))

        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ax.set_xticks(range(len(labels)));  ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(len(labels)));  ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Predicted");  ax.set_ylabel("True")
        ax.set_title(f"{name}\nAcc={acc:.2%}  AUC={auc:.3f}",
                     fontweight="bold")

        for i in range(len(labels)):
            for j in range(len(labels)):
                val = cm_norm[i, j]
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=7,
                        color="white" if val > 0.6 else "black")

    plt.tight_layout()
    path = SAVE_DIR / "04_confusion_matrices.png"
    plt.savefig(path, bbox_inches="tight");  plt.close()
    print(f"  ✓ Saved {path}")


# ── 5. Feature Importance ────────────────────────────────────────────────────

def plot_feature_importance(importance_df: pd.DataFrame, top_n: int = 20):
    """Horizontal bar chart of top-N features by mean importance (RF + GB)."""
    df = importance_df.head(top_n).copy()
    df = df.sort_values("mean_importance")

    fig, ax = plt.subplots(figsize=(9, 0.4 * top_n + 2))
    bars = ax.barh(df["feature"], df["RF_importance"],
                   label="Random Forest", color="#3498db", alpha=0.7)
    ax.barh(df["feature"], df["GB_importance"],
            left=df["RF_importance"],
            label="Gradient Boosting", color="#e74c3c", alpha=0.7)

    ax.set_xlabel("Feature Importance")
    ax.set_title(f"Top {top_n} Gait Features — RF + GB Importance",
                 fontweight="bold")
    ax.legend(loc="lower right")

    # Highlight CP-specific features
    cp_specific = {"cadence_spm", "cadence_variability", "stride_asym",
                   "double_support_frac", "symmetry_index_accel",
                   "symmetry_index_smv", "sample_entropy_R", "sample_entropy_L",
                   "freeze_index_R", "freeze_index_L", "step_regularity",
                   "stride_regularity", "inter_limb_lag_s", "gait_symmetry_index"}
    for label in ax.get_yticklabels():
        if label.get_text() in cp_specific:
            label.set_color("#c0392b")
            label.set_fontweight("bold")

    ax.text(0.98, 0.02, "Red = CP-specific feature",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, color="#c0392b")

    plt.tight_layout()
    path = SAVE_DIR / "05_feature_importance.png"
    plt.savefig(path, bbox_inches="tight");  plt.close()
    print(f"  ✓ Saved {path}")


# ── 6. LOSO Accuracy Summary ─────────────────────────────────────────────────

def plot_loso_summary(results: Dict):
    """Box + strip plot of per-fold accuracy for each classifier."""
    model_names = [k for k in results if k not in
                   ("label_encoder", "feature_names")]
    data, labels = [], []
    for name in model_names:
        data.append(results[name]["fold_acc"])
        labels.append(name)

    fig, ax = plt.subplots(figsize=(8, 5))
    bp = ax.boxplot(data, labels=labels, patch_artist=True, notch=True,
                    medianprops=dict(color="black", linewidth=2))
    colors = ["#3498db", "#e74c3c", "#2ecc71"]
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c);  patch.set_alpha(0.6)

    # Overlay individual fold accuracies
    for i, (d, c) in enumerate(zip(data, colors), 1):
        jitter = np.random.default_rng(42).uniform(-0.15, 0.15, len(d))
        ax.scatter(np.full(len(d), i) + jitter, d,
                   color=c, alpha=0.4, s=15, zorder=3)

    ax.set_ylabel("LOSO Fold Accuracy")
    ax.set_title("Leave-One-Subject-Out Accuracy — CP Gait Classification",
                 fontweight="bold")
    ax.axhline(0.25, color="grey", ls="--", lw=0.8, label="Chance (4 classes)")
    ax.set_ylim(0, 1.05)
    ax.legend()
    plt.tight_layout()
    path = SAVE_DIR / "06_loso_accuracy.png"
    plt.savefig(path, bbox_inches="tight");  plt.close()
    print(f"  ✓ Saved {path}")


# ── 7. Symmetry Radar Chart ───────────────────────────────────────────────────

def plot_symmetry_radar(feature_df: pd.DataFrame):
    """Radar / spider chart comparing CP classes across key clinical features."""
    feats = ["cadence_spm", "stride_asym", "double_support_frac",
             "symmetry_index_accel", "cadence_variability",
             "sample_entropy_R", "step_regularity"]
    nice  = ["Cadence", "Stride\nAsymmetry", "Dbl Support\nFrac",
             "Symmetry\nIndex", "Cadence\nVariability",
             "Sample\nEntropy", "Step\nRegularity"]

    # Per-class medians, then min-max normalise across classes
    medians = {}
    for cls in LABEL_ORDER:
        sub = feature_df[feature_df["label"] == cls][feats]
        medians[cls] = sub.median().values

    mat = np.array([medians[c] for c in LABEL_ORDER])    # (4, 7)
    lo, hi = mat.min(axis=0), mat.max(axis=0)
    mat_norm = (mat - lo) / (hi - lo + 1e-10)

    N     = len(feats)
    theta = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    theta += theta[:1]

    fig, ax = plt.subplots(figsize=(8, 8),
                           subplot_kw=dict(polar=True))
    for i, cls in enumerate(LABEL_ORDER):
        vals = mat_norm[i].tolist() + mat_norm[i][:1].tolist()
        ax.plot(theta, vals, color=CLASS_COLORS[cls], lw=2, label=LABEL_NICE[cls])
        ax.fill(theta, vals, color=CLASS_COLORS[cls], alpha=0.12)

    ax.set_xticks(theta[:-1])
    ax.set_xticklabels(nice, size=9)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["", "", "", ""], fontsize=6)
    ax.set_title("Clinical Gait Feature Radar\n(normalised across classes)",
                 fontsize=12, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.12), fontsize=9)

    plt.tight_layout()
    path = SAVE_DIR / "07_symmetry_radar.png"
    plt.savefig(path, bbox_inches="tight");  plt.close()
    print(f"  ✓ Saved {path}")


# ── 8. Print Classification Report ───────────────────────────────────────────

def print_classification_reports(results: Dict):
    model_names = [k for k in results if k not in
                   ("label_encoder", "feature_names")]
    for name in model_names:
        acc = results[name]["mean_acc"]
        std = results[name]["std_acc"]
        auc = results[name].get("roc_auc", float("nan"))
        print(f"\n{'='*55}")
        print(f"  {name}")
        print(f"  LOSO Accuracy : {acc:.2%} ± {std:.2%}")
        print(f"  ROC-AUC       : {auc:.4f}")
        print(f"{'='*55}")
        rep = results[name]["report"]
        hdr = f"{'Class':<20}  {'Prec':>6}  {'Rec':>6}  {'F1':>6}  {'Supp':>6}"
        print(hdr)
        print("-" * len(hdr))
        for cls_key, nice in LABEL_NICE.items():
            if cls_key in rep:
                r = rep[cls_key]
                print(f"  {nice:<18}  {r['precision']:>6.3f}  "
                      f"{r['recall']:>6.3f}  {r['f1-score']:>6.3f}  "
                      f"{int(r['support']):>6d}")
        if "macro avg" in rep:
            r = rep["macro avg"]
            print(f"\n  {'Macro avg':<18}  {r['precision']:>6.3f}  "
                  f"{r['recall']:>6.3f}  {r['f1-score']:>6.3f}")
