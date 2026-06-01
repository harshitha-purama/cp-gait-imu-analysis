"""
Signal Processing Pipeline
===========================
Butterworth low-pass filter + normalisation + windowing for IMU gait signals.

Pipeline stages
---------------
1. Zero-phase Butterworth low-pass filter (removes high-freq noise)
2. Gravity removal on Z-axis (subtract mean over sliding window)
3. Signal magnitude vector (SMV) computation
4. Fixed-length windowing with configurable overlap
"""

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from typing import Tuple, List


SAMPLE_RATE   = 100          # Hz
WINDOW_SEC    = 4.0          # seconds per analysis window
OVERLAP_FRAC  = 0.5          # 50 % overlap between consecutive windows
FILTER_CUTOFF = 20.0         # Hz  — gait energy < 20 Hz
FILTER_ORDER  = 4

IMU_AXES = [
    "acc_x_R", "acc_y_R", "acc_z_R",
    "acc_x_L", "acc_y_L", "acc_z_L",
    "gyr_x_R", "gyr_y_R", "gyr_z_R",
    "gyr_x_L", "gyr_y_L", "gyr_z_L",
]


# ── 1. Butterworth Filter ─────────────────────────────────────────────────────

def design_lowpass_filter(cutoff: float = FILTER_CUTOFF,
                          fs: float = SAMPLE_RATE,
                          order: int = FILTER_ORDER):
    """
    Design a zero-phase Butterworth low-pass filter.

    Returns second-order sections (SOS) representation for numerical stability.
    """
    nyq = fs / 2.0
    normal_cutoff = cutoff / nyq
    sos = butter(order, normal_cutoff, btype="low", analog=False, output="sos")
    return sos


def apply_lowpass_filter(signal: np.ndarray, sos=None) -> np.ndarray:
    """Apply zero-phase (forward-backward) Butterworth filter to a 1-D signal."""
    if sos is None:
        sos = design_lowpass_filter()
    return sosfiltfilt(sos, signal)


def filter_dataframe(df: pd.DataFrame,
                     axes: List[str] = IMU_AXES,
                     cutoff: float = FILTER_CUTOFF) -> pd.DataFrame:
    """
    Apply Butterworth low-pass filter to all IMU axes in a DataFrame.

    Operates on a copy; original is not mutated.
    """
    df_filt = df.copy()
    sos = design_lowpass_filter(cutoff)
    for col in axes:
        if col in df_filt.columns:
            df_filt[col] = apply_lowpass_filter(df_filt[col].values, sos)
    return df_filt


# ── 2. Gravity Removal ────────────────────────────────────────────────────────

def remove_gravity(df: pd.DataFrame,
                   accel_cols: List[str] = None,
                   window_sec: float = 1.0,
                   fs: float = SAMPLE_RATE) -> pd.DataFrame:
    """
    Subtract slow-varying mean (≈ gravity) from accelerometer channels.

    Uses a rolling mean with a 1-second window as a high-pass proxy.
    """
    if accel_cols is None:
        accel_cols = [c for c in df.columns if c.startswith("acc_")]
    df_out = df.copy()
    win = int(window_sec * fs)
    for col in accel_cols:
        gravity = df_out[col].rolling(win, min_periods=1, center=True).mean()
        df_out[col] = df_out[col] - gravity
    return df_out


# ── 3. Signal Magnitude Vector ────────────────────────────────────────────────

def compute_smv(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Signal Magnitude Vector for each side:
      SMV_R = sqrt(acc_x_R² + acc_y_R² + acc_z_R²)
      SMV_L = sqrt(acc_x_L² + acc_y_L² + acc_z_L²)

    Also adds gyroscope magnitude (GMV) for each side.
    """
    df = df.copy()
    df["smv_R"] = np.sqrt(df["acc_x_R"]**2 + df["acc_y_R"]**2 + df["acc_z_R"]**2)
    df["smv_L"] = np.sqrt(df["acc_x_L"]**2 + df["acc_y_L"]**2 + df["acc_z_L"]**2)
    df["gmv_R"] = np.sqrt(df["gyr_x_R"]**2 + df["gyr_y_R"]**2 + df["gyr_z_R"]**2)
    df["gmv_L"] = np.sqrt(df["gyr_x_L"]**2 + df["gyr_y_L"]**2 + df["gyr_z_L"]**2)
    return df


# ── 4. Windowing ──────────────────────────────────────────────────────────────

def create_windows(df: pd.DataFrame,
                   window_sec: float = WINDOW_SEC,
                   overlap_frac: float = OVERLAP_FRAC,
                   fs: float = SAMPLE_RATE) -> List[pd.DataFrame]:
    """
    Segment a continuous recording into overlapping fixed-length windows.

    Parameters
    ----------
    df           : DataFrame with IMU columns + 'label' + 'subject_id'
    window_sec   : window duration in seconds
    overlap_frac : fraction of window that overlaps with next window (0–1)
    fs           : sampling frequency

    Returns
    -------
    List of DataFrames, each `window_sec * fs` rows long.
    """
    win_len  = int(window_sec * fs)
    step_len = int(win_len * (1 - overlap_frac))
    windows  = []

    for start in range(0, len(df) - win_len + 1, step_len):
        w = df.iloc[start: start + win_len].copy()
        windows.append(w)

    return windows


# ── Full preprocessing pipeline ───────────────────────────────────────────────

def preprocess(df: pd.DataFrame,
               cutoff: float    = FILTER_CUTOFF,
               window_sec: float = WINDOW_SEC,
               overlap_frac: float = OVERLAP_FRAC) -> List[pd.DataFrame]:
    """
    End-to-end preprocessing:
      filter → gravity removal → SMV/GMV → windowing

    Returns list of windowed DataFrames ready for feature extraction.
    """
    df = filter_dataframe(df, cutoff=cutoff)
    df = remove_gravity(df)
    df = compute_smv(df)
    windows = create_windows(df, window_sec=window_sec,
                             overlap_frac=overlap_frac)
    return windows
