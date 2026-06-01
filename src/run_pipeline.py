"""
Main Pipeline Runner
=====================
Orchestrates the full CP gait analysis workflow:

  Step 1: Generate synthetic IMU dataset (4 gait classes × 30 subjects)
  Step 2: Preprocess all recordings (Butterworth filter + windowing)
  Step 3: Extract CP-specific + general features per window
  Step 4: LOSO cross-validation with 3 classifiers
  Step 5: Feature importance ranking
  Step 6: Generate all visualisations

Run:
  python src/run_pipeline.py [--n-subjects N] [--duration D] [--verbose]
"""

import argparse
import json
import time
import numpy as np
import pandas as pd
from pathlib import Path

# ── Project imports ──────────────────────────────────────────────────────────
import sys
sys.path.insert(0, str(Path(__file__).parent))

from data_generator    import generate_dataset, generate_subject, GAIT_CLASSES
from signal_processing import preprocess
from feature_extraction import extract_all_features
from classifier         import loso_cross_validate, compute_feature_importance, default_models
from visualisation      import (plot_raw_vs_filtered, plot_smv_per_class,
                                plot_cp_feature_distributions,
                                plot_confusion_matrices, plot_feature_importance,
                                plot_loso_summary, plot_symmetry_radar,
                                print_classification_reports)


SAMPLE_RATE = 100
RESULTS_DIR = Path("results")
DATA_DIR    = Path("data/raw")


def banner(text: str):
    width = 60
    print("\n" + "═" * width)
    print(f"  {text}")
    print("═" * width)


def run_pipeline(n_per_class: int = 30,
                 duration_s:   int = 60,
                 verbose:      bool = True,
                 skip_gen:     bool = False):

    t_start = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    saved_features = RESULTS_DIR / "feature_matrix.csv"

    # ══════════════════════════════════════════════════════════
    # STEP 1: Data Generation  (skipped if CSVs already exist)
    # ══════════════════════════════════════════════════════════
    if skip_gen and saved_features.exists():
        banner("STEP 1 — Loading existing feature matrix (skip-gen)")
        feature_df = pd.read_csv(saved_features)
        n_windows  = len(feature_df)
        n_features = feature_df.shape[1] - 3
        total_subjects = feature_df["subject_id"].nunique()
        print(f"  Loaded {n_windows} windows × {n_features} features "
              f"({total_subjects} subjects)")

        # Build sample windows for visualisation from saved CSVs
        class_sample_windows: dict = {}
        for cls in GAIT_CLASSES:
            f = next(DATA_DIR.glob(f"subject_*_{cls}.csv"), None)
            if f:
                df_raw = pd.read_csv(f)
                ws = preprocess(df_raw)
                if ws:
                    class_sample_windows[cls] = ws[0]
    else:
        banner("STEP 1 — Generating Synthetic IMU Dataset")
        meta_list = generate_dataset(n_per_class=n_per_class,
                                     duration_s=duration_s,
                                     output_dir=str(DATA_DIR),
                                     seed=42)
        total_subjects = len(meta_list)
        print(f"  Total subjects: {total_subjects}  ({n_per_class} × {len(GAIT_CLASSES)} classes)")

        # ══════════════════════════════════════════════════════
        # STEP 2 + 3: Preprocessing & Feature Extraction
        # ══════════════════════════════════════════════════════
        banner("STEP 2+3 — Preprocessing & Feature Extraction")

        all_feat_dfs  = []
        class_sample_windows = {}

        csv_files = sorted(DATA_DIR.glob("subject_*.csv"))
        for i, csv_path in enumerate(csv_files):
            df_raw = pd.read_csv(csv_path)
            label  = df_raw["label"].iloc[0]

            windows = preprocess(df_raw)
            feat_df = extract_all_features(windows, verbose=False)
            all_feat_dfs.append(feat_df)

            if label not in class_sample_windows and windows:
                class_sample_windows[label] = windows[0]

            if verbose and (i % 20 == 0 or i == len(csv_files) - 1):
                print(f"  [{i+1:3d}/{len(csv_files)}]  {csv_path.name}  "
                      f"→  {len(feat_df)} windows, {feat_df.shape[1]-3} features")

        feature_df = pd.concat(all_feat_dfs, ignore_index=True)
        n_windows  = len(feature_df)
        n_features = feature_df.shape[1] - 3
        print(f"\n  Feature matrix: {n_windows} windows × {n_features} features")
        feature_df.to_csv(saved_features, index=False)
        print(f"  ✓ Saved results/feature_matrix.csv")

    # ══════════════════════════════════════════════════════════
    # STEP 4: Classification (LOSO)
    # ══════════════════════════════════════════════════════════
    banner("STEP 4 — LOSO Cross-Validation")
    models  = default_models()
    results = loso_cross_validate(feature_df, models, verbose=verbose)
    print_classification_reports(results)

    # Save summary JSON
    summary = {}
    for name in [k for k in results if k not in ("label_encoder", "feature_names")]:
        summary[name] = {
            "mean_accuracy": results[name]["mean_acc"],
            "std_accuracy":  results[name]["std_acc"],
            "roc_auc":       results[name]["roc_auc"],
            "per_class_f1":  {
                cls: results[name]["report"][cls]["f1-score"]
                for cls in results[name]["report"]
                if cls not in ("accuracy", "macro avg", "weighted avg")
            }
        }
    with open(RESULTS_DIR / "classification_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  ✓ Saved results/classification_results.json")

    # ══════════════════════════════════════════════════════════
    # STEP 5: Feature Importance
    # ══════════════════════════════════════════════════════════
    banner("STEP 5 — Feature Importance")
    importance_df = compute_feature_importance(feature_df, top_n=25)
    importance_df.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)
    print("  Top 10 features by mean importance:")
    for _, row in importance_df.head(10).iterrows():
        bar = "█" * int(row["mean_importance"] * 300)
        print(f"    {row['feature']:<35}  {row['mean_importance']:.4f}  {bar}")

    # ══════════════════════════════════════════════════════════
    # STEP 6: Visualisations
    # ══════════════════════════════════════════════════════════
    banner("STEP 6 — Generating Visualisations")

    # Raw vs filtered (first healthy subject)
    healthy_csv = next(DATA_DIR.glob("subject_*_healthy.csv"), None)
    if healthy_csv:
        from signal_processing import filter_dataframe
        df_raw_vis  = pd.read_csv(healthy_csv)
        df_filt_vis = filter_dataframe(df_raw_vis)
        plot_raw_vs_filtered(df_raw_vis, df_filt_vis,
                             subject_id=df_raw_vis["subject_id"].iloc[0])

    # SMV per class
    plot_smv_per_class(class_sample_windows)

    # CP feature distributions
    plot_cp_feature_distributions(feature_df)

    # Confusion matrices
    plot_confusion_matrices(results)

    # Feature importance
    plot_feature_importance(importance_df, top_n=20)

    # LOSO accuracy boxplot
    plot_loso_summary(results)

    # Symmetry radar
    plot_symmetry_radar(feature_df)

    # ══════════════════════════════════════════════════════════
    # Summary
    # ══════════════════════════════════════════════════════════
    elapsed = time.time() - t_start
    banner("PIPELINE COMPLETE")
    print(f"  Elapsed time     : {elapsed:.1f} s")
    print(f"  Subjects         : {total_subjects}")
    print(f"  Windows          : {n_windows}")
    print(f"  Features         : {n_features}")
    print()
    print(f"  {'Model':<22}  {'LOSO Acc':>10}  {'ROC-AUC':>10}")
    print(f"  {'-'*46}")
    for name in [k for k in results if k not in ("label_encoder", "feature_names")]:
        acc = results[name]["mean_acc"]
        auc = results[name]["roc_auc"]
        print(f"  {name:<22}  {acc:>9.2%}  {auc:>10.4f}")
    print()
    print(f"  Figures → results/")
    print(f"    01_raw_vs_filtered.png")
    print(f"    02_smv_per_class.png")
    print(f"    03_cp_feature_distributions.png")
    print(f"    04_confusion_matrices.png")
    print(f"    05_feature_importance.png")
    print(f"    06_loso_accuracy.png")
    print(f"    07_symmetry_radar.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="CP Gait IMU Analysis Pipeline")
    parser.add_argument("--n-subjects", type=int, default=30,
                        help="Subjects per gait class (default 30)")
    parser.add_argument("--duration",   type=int, default=60,
                        help="Recording duration in seconds (default 60)")
    parser.add_argument("--skip-gen",   action="store_true", default=False,
                        help="Skip data generation/feature extraction; load saved feature_matrix.csv")
    parser.add_argument("--verbose",    action="store_true", default=True)
    args = parser.parse_args()

    run_pipeline(n_per_class=args.n_subjects,
                 duration_s=args.duration,
                 verbose=args.verbose,
                 skip_gen=args.skip_gen)
