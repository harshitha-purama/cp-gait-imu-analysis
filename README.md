# IMU Gait Analysis Pipeline for Cerebral Palsy (synthetic data)

> **All data here is simulated.** No participant was recorded. The pipeline is a tested scaffold, and its classification results say nothing about real patients.

End-to-end pipeline for classifying pathological gait patterns from bilateral ankle-worn IMU sensors (accelerometer + gyroscope), with a focus on Cerebral Palsy sub-types.

## Pipeline Overview

```
Raw IMU data  →  Butterworth filter  →  Feature extraction  →  LOSO classification
(100 Hz)         (20 Hz low-pass)       (117 features)         (RF + LinearSVM)
```

**Five stages:**

| Stage | Script | Description |
|-------|--------|-------------|
| Data generation | `src/data_generator.py` | Synthetic IMU data for 4 gait classes |
| Signal processing | `src/signal_processing.py` | Butterworth LP filter, gravity removal, SMV, windowing |
| Feature extraction | `src/feature_extraction.py` | 117 features: time-domain, frequency-domain, CP-specific |
| Classification | `src/classifier.py` | Leave-One-Subject-Out cross-validation |
| Visualisation | `src/visualisation.py` | 7 figures |

## Gait Classes

| Class | Description |
|-------|-------------|
| `healthy` | Normal bilateral gait, cadence ~110 steps/min |
| `hemiplegic_cp` | One-sided motor impairment, high Symmetry Index |
| `diplegic_cp` | Bilateral lower-limb involvement, prolonged double support |
| `ataxic_cp` | Coordination disorder, high cadence variability + Sample Entropy |

## CP-Specific Features

| Feature | Clinical Relevance |
|---------|-------------------|
| Cadence (steps/min) | Speed & motor control proxy |
| Cadence Variability (CV) | Rhythm regulation — elevated in ataxic CP |
| Stride Length Asymmetry | Hemiplegic pattern detection |
| Double Support Fraction | Balance deficit proxy |
| Symmetry Index | Left/right amplitude balance |
| Step / Stride Regularity | Autocorrelation periodicity |
| Sample Entropy | Signal complexity — motor disorder severity |
| Freeze Index | Freezing of gait proxy |
| Inter-limb Lag | Timing offset between limbs |

## Results

| Model | LOSO Accuracy | ROC-AUC |
|-------|-------------|---------|
| Random Forest | 100% ± 0% | 1.0000 |
| Linear SVM | 100% ± 0% | 1.0000 |

> **Note:** 100% is expected, not an achievement. The generator gives each class different parameters, so this only checks that the code runs and that features separate what was built to be separate. It predicts nothing about real IMU data.

## Output Figures

| Figure | Content |
|--------|---------|
| `01_raw_vs_filtered_s5.png` | Butterworth filter effect on Z-axis acceleration |
| `02_smv_per_class.png` | Signal Magnitude Vector across 4 gait types |
| `03_cp_feature_distributions.png` | Violin plots — cadence, asymmetry, double support time |
| `04_confusion_matrices.png` | Per-model normalised confusion matrices |
| `05_feature_importance.png` | Feature importance ranking |
| `06_loso_accuracy.png` | Per-fold accuracy distribution (boxplot) |
| `07_symmetry_radar.png` | Radar chart comparing all 4 gait classes |

![SMV per class](results/02_smv_per_class.png)
![CP Feature Distributions](results/03_cp_feature_distributions.png)
![Feature Importance](results/05_feature_importance.png)
![Symmetry Radar](results/07_symmetry_radar.png)

## Installation

```bash
pip install numpy scipy scikit-learn pandas matplotlib seaborn
```

## Usage

**Full run (generates data + features + trains + plots):**
```bash
python src/run_pipeline.py
```

**Skip data generation (use saved feature_matrix.csv):**
```bash
python src/run_pipeline.py --skip-gen
```

**Options:**
```
--n-subjects N   Subjects per gait class (default 30, total = 4×N)
--duration D     Recording duration in seconds (default 60)
--skip-gen       Load existing results/feature_matrix.csv instead of regenerating
```

## Note on Real Data

No standard free public IMU dataset exists specifically for Cerebral Palsy gait classification. The closest available real datasets are:

- **[Daphnet Freezing of Gait](https://archive.ics.uci.edu/dataset/45/daphnet+freezing+of+gait)** — Parkinson's patients, triaxial accelerometers, freely downloadable
- **[GaitMotion](https://doi.org/10.5683/SP3/V6C59O)** — Normal / Parkinsonian / Post-stroke, bilateral ankle IMU

To plug in real data, replace `src/data_generator.py` with a loader that outputs a DataFrame with columns:
`time, acc_x_R, acc_y_R, acc_z_R, acc_x_L, acc_y_L, acc_z_L, gyr_x_R, gyr_y_R, gyr_z_R, gyr_x_L, gyr_y_L, gyr_z_L, label, subject_id`

## References

- Patterson et al., *Gait & Posture* 2010 — Symmetry Index
- Moe-Nilssen & Helbostad 2004 — Step/stride regularity via autocorrelation
- Richman & Moorman 2000 — Sample Entropy
- Moore et al. 2008 — Freeze Index
- Tao et al., *Sensors* 2012 — IMU gait feature review
- Beynon et al., *Gait & Posture* 2010 — CP gait IMU review
