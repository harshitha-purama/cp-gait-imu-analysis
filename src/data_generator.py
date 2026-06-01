"""
Synthetic IMU Gait Data Generator for Cerebral Palsy Research
=============================================================
Generates realistic IMU (accelerometer + gyroscope) data simulating:
  - Healthy gait patterns
  - Hemiplegic CP gait (one-sided motor impairment)
  - Diplegic CP gait (bilateral lower-limb involvement)
  - Ataxic CP gait (coordination/balance disorder)

Signal characteristics are based on published IMU gait literature:
  - Tao et al., Sensors 2012
  - Preece et al., Gait & Posture 2009
  - Beynon et al., Gait & Posture 2010
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json

SAMPLE_RATE = 100  # Hz — standard wearable IMU rate
GAIT_CLASSES = ["healthy", "hemiplegic_cp", "diplegic_cp", "ataxic_cp"]

# ── Physiological parameters per class ────────────────────────────────────────
CLASS_PARAMS = {
    "healthy": {
        "cadence_spm":       110,    # steps per minute
        "cadence_std":         3,
        "stride_asym":        0.02,  # low asymmetry
        "double_support_pct": 0.12,  # 12 % of gait cycle
        "noise_scale":        0.05,
        "accel_amp":          1.0,   # normalised
        "gyro_amp":           1.0,
        "left_delay":         0.0,   # seconds offset vs right
        "amplitude_ratio":    1.0,   # left/right amplitude ratio
        "tremor_freq":        0.0,   # Hz of superimposed tremor (0 = none)
        "tremor_amp":         0.0,
    },
    "hemiplegic_cp": {
        "cadence_spm":        95,
        "cadence_std":         6,
        "stride_asym":        0.25,  # large asymmetry (affected side shorter)
        "double_support_pct": 0.22,
        "noise_scale":        0.12,
        "accel_amp":          0.75,
        "gyro_amp":           0.65,
        "left_delay":         0.08,  # timing lag on affected side
        "amplitude_ratio":    0.60,  # affected limb weaker
        "tremor_freq":        0.0,
        "tremor_amp":         0.0,
    },
    "diplegic_cp": {
        "cadence_spm":        85,
        "cadence_std":         8,
        "stride_asym":        0.10,  # moderate symmetric bilateral
        "double_support_pct": 0.30,  # prolonged double support
        "noise_scale":        0.18,
        "accel_amp":          0.55,
        "gyro_amp":           0.50,
        "left_delay":         0.03,
        "amplitude_ratio":    0.85,
        "tremor_freq":        3.5,   # mild spastic tremor
        "tremor_amp":         0.15,
    },
    "ataxic_cp": {
        "cadence_spm":        78,
        "cadence_std":        15,    # high variability — hallmark of ataxia
        "stride_asym":        0.18,
        "double_support_pct": 0.35,
        "noise_scale":        0.35,  # wide-base, irregular pattern
        "accel_amp":          0.65,
        "gyro_amp":           0.80,
        "left_delay":         0.04,
        "amplitude_ratio":    0.90,
        "tremor_freq":        4.5,   # intention tremor
        "tremor_amp":         0.30,
    },
}


def _stride_times(cadence_mean, cadence_std, n_strides, rng):
    """Return per-stride durations (seconds) with realistic variability."""
    spm_samples = rng.normal(cadence_mean, cadence_std, n_strides).clip(40, 160)
    return 60.0 / spm_samples  # step → stride (*2 implicit in cadence definition)


def _gait_waveform(t_stride, amp, phase_offset=0.0):
    """
    Single-axis accelerometer waveform for one stride.
    Approximated as a double-bump (heel-strike + toe-off) sinusoidal model.
    """
    t = np.linspace(0, 1, len(t_stride))
    # two heel-strikes per stride at 0 % and 50 % of cycle
    wave = (amp * np.sin(2 * np.pi * t + phase_offset)
            + 0.4 * amp * np.sin(4 * np.pi * t + phase_offset)
            + 0.15 * amp * np.sin(6 * np.pi * t + phase_offset))
    return wave


def generate_subject(subject_id, gait_class, duration_s=60, seed=None):
    """
    Generate one subject's bilateral IMU recording.

    Returns
    -------
    df : pd.DataFrame
        Columns: time, acc_x_L/R, acc_y_L/R, acc_z_L/R,
                 gyr_x_L/R, gyr_y_L/R, gyr_z_L/R, label
    metadata : dict
        Ground-truth gait features for this subject
    """
    rng = np.random.default_rng(seed)
    p = CLASS_PARAMS[gait_class]

    n_samples = int(duration_s * SAMPLE_RATE)
    time = np.linspace(0, duration_s, n_samples)

    # ── Build continuous signal from stride segments ──────────────────────────
    est_strides = int(duration_s * p["cadence_spm"] / 60)
    stride_durations = _stride_times(p["cadence_spm"], p["cadence_std"],
                                     est_strides + 10, rng)

    def _build_axis(amp, phase, delay_samples, axis_weight, stride_durs):
        sig = np.zeros(n_samples)
        cursor = 0
        for dur in stride_durs:
            n = int(dur * SAMPLE_RATE)
            if cursor + n > n_samples:
                break
            seg_t = np.linspace(0, dur, n)
            wave = _gait_waveform(seg_t, amp * axis_weight, phase)
            sig[cursor: cursor + n] = wave
            cursor += n
        # apply inter-limb delay (circular shift)
        if delay_samples:
            sig = np.roll(sig, delay_samples)
        return sig

    # Vertical (Z) axis carries most gait energy
    axis_weights = {"x": 0.3, "y": 0.2, "z": 1.0}

    right_signals, left_signals = {}, {}
    for axis, w in axis_weights.items():
        right_signals[axis] = _build_axis(
            p["accel_amp"], 0.0, 0, w, stride_durations)
        left_signals[axis] = _build_axis(
            p["accel_amp"] * p["amplitude_ratio"],
            np.pi,                          # 180° phase offset (contralateral)
            int(p["left_delay"] * SAMPLE_RATE),
            w, stride_durations)

    # Gyroscope: roughly derivative of acceleration
    gyr_right, gyr_left = {}, {}
    for axis in axis_weights:
        gyr_right[axis] = np.gradient(right_signals[axis]) * p["gyro_amp"] * 200
        gyr_left[axis]  = np.gradient(left_signals[axis])  * p["gyro_amp"] * 200

    # ── Add physiological noise + tremor ─────────────────────────────────────
    def _add_noise(sig, scale):
        return sig + rng.normal(0, scale, len(sig))

    def _add_tremor(sig, freq, amp):
        if freq > 0 and amp > 0:
            tremor = amp * np.sin(2 * np.pi * freq * time)
            return sig + tremor
        return sig

    for axis in axis_weights:
        right_signals[axis] = _add_tremor(
            _add_noise(right_signals[axis], p["noise_scale"]),
            p["tremor_freq"], p["tremor_amp"])
        left_signals[axis]  = _add_tremor(
            _add_noise(left_signals[axis],   p["noise_scale"]),
            p["tremor_freq"], p["tremor_amp"] * p["amplitude_ratio"])
        gyr_right[axis] = _add_noise(gyr_right[axis], p["noise_scale"] * 50)
        gyr_left[axis]  = _add_noise(gyr_left[axis],  p["noise_scale"] * 50)

    df = pd.DataFrame({
        "time":     time,
        "acc_x_R":  right_signals["x"], "acc_y_R": right_signals["y"],
        "acc_z_R":  right_signals["z"],
        "acc_x_L":  left_signals["x"],  "acc_y_L": left_signals["y"],
        "acc_z_L":  left_signals["z"],
        "gyr_x_R":  gyr_right["x"],     "gyr_y_R": gyr_right["y"],
        "gyr_z_R":  gyr_right["z"],
        "gyr_x_L":  gyr_left["x"],      "gyr_y_L": gyr_left["y"],
        "gyr_z_L":  gyr_left["z"],
        "label":    gait_class,
        "subject_id": subject_id,
    })

    metadata = {
        "subject_id":          subject_id,
        "gait_class":          gait_class,
        "cadence_spm":         float(p["cadence_spm"]),
        "stride_asym_gt":      float(p["stride_asym"]),
        "double_support_pct":  float(p["double_support_pct"]),
        "duration_s":          duration_s,
        "sample_rate":         SAMPLE_RATE,
    }
    return df, metadata


def generate_dataset(n_per_class=30, duration_s=60, output_dir="data/raw",
                     seed=42):
    """
    Generate a balanced multi-class dataset and persist to CSV + JSON.

    Parameters
    ----------
    n_per_class : int   — subjects per gait class
    duration_s  : int   — recording length per subject
    output_dir  : str
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    all_dfs, all_meta = [], []
    subject_id = 0

    for cls in GAIT_CLASSES:
        print(f"  Generating {n_per_class} × '{cls}' subjects …")
        for i in range(n_per_class):
            df, meta = generate_subject(subject_id, cls,
                                        duration_s=duration_s,
                                        seed=seed + subject_id)
            filepath = out / f"subject_{subject_id:03d}_{cls}.csv"
            df.to_csv(filepath, index=False)
            all_meta.append(meta)
            subject_id += 1

    # Save metadata index
    meta_path = out / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(all_meta, f, indent=2)

    print(f"\n✓ Dataset saved to '{out}/'  ({subject_id} subjects total)")
    print(f"  Metadata → {meta_path}")
    return all_meta


if __name__ == "__main__":
    print("=== Generating CP Gait IMU Dataset ===")
    generate_dataset(n_per_class=30, duration_s=60)
