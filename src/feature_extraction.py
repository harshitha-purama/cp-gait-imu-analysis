"""
Feature Extraction for CP Gait Analysis
=========================================
Two layers of features:

Layer 1 — General IMU features (time & frequency domain)
  Statistical moments, energy, entropy, dominant frequency, spectral centroid

Layer 2 — CP-specific clinical gait features
  ┌─────────────────────────────────────────────────────────────────────────┐
  │  Feature                 │  Clinical relevance                         │
  ├─────────────────────────────────────────────────────────────────────────┤
  │  Cadence (steps/min)     │  Speed & motor control proxy                │
  │  Cadence Variability     │  Rhythm regulation — elevated in ataxic CP  │
  │  Stride Asymmetry (SI)   │  Hemiplegic pattern detection               │
  │  Double Support Time     │  Balance deficit proxy                      │
  │  Step Regularity         │  Auto-correlation peak — periodicity        │
  │  Stride Regularity       │  Half-period auto-correlation               │
  │  Gait Symmetry Index     │  Left/right amplitude balance               │
  │  Jerk (RMS)              │  Smoothness of movement                     │
  │  Sample Entropy          │  Signal complexity / CP motor disorder      │
  │  Freeze Index            │  Freezing of gait proxy                     │
  └─────────────────────────────────────────────────────────────────────────┘

References
----------
  Patterson et al., Gait & Posture 2010 — Symmetry Index
  Buckley et al., Sensors 2019 — step/stride regularity via autocorrelation
  Tao et al., Sensors 2012 — IMU gait feature review
  Richman & Moorman 2000 — Sample Entropy
"""

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, periodogram
from typing import Dict, List, Optional, Tuple
import warnings

# Alias for backward-compat with in-file usage before Optional import
Tuple_ = Tuple

warnings.filterwarnings("ignore", category=RuntimeWarning)

SAMPLE_RATE = 100   # Hz


# ═══════════════════════════════════════════════════════════════════════════════
#  LAYER 1: Time & Frequency Domain Features
# ═══════════════════════════════════════════════════════════════════════════════

def time_domain_features(sig: np.ndarray, prefix: str = "") -> Dict[str, float]:
    """
    Standard statistical descriptors for a single signal window.

    Returns
    -------
    dict with keys: mean, std, min, max, rms, skewness, kurtosis,
                    zero_crossings, peak_count, rms_jerk
    """
    sig = np.asarray(sig, dtype=float)
    n   = len(sig)
    if n < 2:
        return {}

    mean_  = float(np.mean(sig))
    std_   = float(np.std(sig))
    rms_   = float(np.sqrt(np.mean(sig**2)))

    # Normalised central moments
    if std_ > 1e-10:
        skew_  = float(np.mean(((sig - mean_) / std_)**3))
        kurt_  = float(np.mean(((sig - mean_) / std_)**4) - 3)
    else:
        skew_ = 0.0
        kurt_ = 0.0

    # Zero-crossings (normalised)
    zc = float(np.sum(np.diff(np.sign(sig - mean_)) != 0)) / n

    # Peak count (per second)
    height_thresh = mean_ + 0.5 * std_
    peaks, _ = find_peaks(sig, height=height_thresh,
                          distance=int(0.3 * SAMPLE_RATE))
    peak_rate = float(len(peaks)) / (n / SAMPLE_RATE)   # peaks/sec

    # Jerk: RMS of first derivative
    jerk_rms = float(np.sqrt(np.mean(np.diff(sig)**2)))

    p = prefix + "_" if prefix else ""
    return {
        f"{p}mean":       mean_,
        f"{p}std":        std_,
        f"{p}min":        float(np.min(sig)),
        f"{p}max":        float(np.max(sig)),
        f"{p}rms":        rms_,
        f"{p}skewness":   skew_,
        f"{p}kurtosis":   kurt_,
        f"{p}zero_cross": zc,
        f"{p}peak_rate":  peak_rate,
        f"{p}jerk_rms":   jerk_rms,
    }


def frequency_domain_features(sig: np.ndarray, fs: float = SAMPLE_RATE,
                               prefix: str = "") -> Dict[str, float]:
    """
    Power spectral descriptors using Welch periodogram.

    Returns
    -------
    dict with keys: dominant_freq, spectral_centroid, spectral_entropy,
                    band_power_0_3, band_power_3_6, band_power_6_12,
                    spectral_flatness
    """
    sig = np.asarray(sig, dtype=float)
    if len(sig) < 8:
        return {}

    freqs, psd = periodogram(sig, fs=fs)
    psd_sum = np.sum(psd) + 1e-12

    dom_idx = int(np.argmax(psd))
    dom_freq = float(freqs[dom_idx])

    centroid = float(np.sum(freqs * psd) / psd_sum)

    # Normalised PSD for entropy
    psd_norm  = psd / psd_sum
    sp_entropy = float(-np.sum(psd_norm[psd_norm > 0] *
                               np.log2(psd_norm[psd_norm > 0])))

    def _band_power(f_low, f_high):
        mask = (freqs >= f_low) & (freqs < f_high)
        return float(np.sum(psd[mask]) / psd_sum)

    geo_mean = np.exp(np.mean(np.log(psd + 1e-12)))
    arith_mean = np.mean(psd) + 1e-12
    flatness = float(geo_mean / arith_mean)

    p = prefix + "_" if prefix else ""
    return {
        f"{p}dom_freq":       dom_freq,
        f"{p}sp_centroid":    centroid,
        f"{p}sp_entropy":     sp_entropy,
        f"{p}bp_0_3":         _band_power(0.5, 3.0),
        f"{p}bp_3_6":         _band_power(3.0, 6.0),
        f"{p}bp_6_12":        _band_power(6.0, 12.0),
        f"{p}sp_flatness":    flatness,
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  LAYER 2: CP-Specific Clinical Gait Features
# ═══════════════════════════════════════════════════════════════════════════════

def symmetry_index(left: np.ndarray, right: np.ndarray) -> float:
    """
    Patterson Symmetry Index (SI):
        SI = |X_L - X_R| / (0.5 * (X_L + X_R)) × 100

    Applied to RMS amplitude.  SI = 0 → perfect symmetry.
    Hemiplegic CP typically SI > 15–20 %.
    """
    rms_L = float(np.sqrt(np.mean(left**2)))
    rms_R = float(np.sqrt(np.mean(right**2)))
    denom = 0.5 * (rms_L + rms_R) + 1e-10
    return abs(rms_L - rms_R) / denom * 100.0


def estimate_cadence(smv: np.ndarray, fs: float = SAMPLE_RATE
                     ) -> Tuple_[float, float]:
    """
    Estimate cadence (steps/min) from vertical SMV using peak detection.

    Returns
    -------
    cadence_spm : float  — mean cadence (steps per minute)
    cadence_cv  : float  — coefficient of variation (std / mean) — variability
    """
    min_dist = int(0.3 * fs)  # minimum 300 ms between steps
    peaks, _ = find_peaks(smv,
                          height=np.mean(smv) + 0.3 * np.std(smv),
                          distance=min_dist)

    if len(peaks) < 2:
        return 0.0, 1.0   # fallback: undetectable gait

    inter_step_intervals = np.diff(peaks) / fs          # seconds
    cadence_spm = 60.0 / np.mean(inter_step_intervals)  # steps per minute
    cadence_cv  = float(np.std(inter_step_intervals) / (np.mean(inter_step_intervals) + 1e-10))

    return float(cadence_spm), float(cadence_cv)


def estimate_stride_asymmetry(smv_L: np.ndarray, smv_R: np.ndarray,
                               fs: float = SAMPLE_RATE) -> float:
    """
    Stride Length Asymmetry via step interval comparison.

    Uses peak timing difference between contralateral limbs as proxy for
    stride length difference (valid under constant speed assumption).

    Returns symmetry index (0 = symmetric, higher = more asymmetric).
    """
    min_dist = int(0.3 * fs)

    peaks_L, _ = find_peaks(smv_L,
                             height=np.mean(smv_L) + 0.3 * np.std(smv_L),
                             distance=min_dist)
    peaks_R, _ = find_peaks(smv_R,
                             height=np.mean(smv_R) + 0.3 * np.std(smv_R),
                             distance=min_dist)

    if len(peaks_L) < 2 or len(peaks_R) < 2:
        return 0.0

    mean_int_L = np.mean(np.diff(peaks_L))
    mean_int_R = np.mean(np.diff(peaks_R))

    denom = 0.5 * (mean_int_L + mean_int_R) + 1e-10
    return float(abs(mean_int_L - mean_int_R) / denom)


def estimate_double_support_time(smv: np.ndarray,
                                 fs: float = SAMPLE_RATE) -> float:
    """
    Double Support Time (DST) as a fraction of the gait cycle.

    Approximated by the ratio of time the signal stays below a
    'stance threshold' (both feet on ground → lower acceleration magnitude)
    relative to total gait cycle duration.

    Normal walking: ~12 %.  CP gait: 20–40 %.
    """
    if len(smv) < 2:
        return 0.0

    # Stance phase proxy: SMV below mean (low magnitude = quiet stance)
    threshold = np.mean(smv)
    below = smv < threshold

    # Find alternating stance/swing bouts
    transitions = np.diff(below.astype(int))
    stance_starts = np.where(transitions == 1)[0]
    stance_ends   = np.where(transitions == -1)[0]

    if len(stance_starts) == 0 or len(stance_ends) == 0:
        return float(np.mean(below))

    # Align starts/ends
    if stance_ends[0] < stance_starts[0]:
        stance_ends = stance_ends[1:]
    n_pairs = min(len(stance_starts), len(stance_ends))
    if n_pairs == 0:
        return float(np.mean(below))

    durations = stance_ends[:n_pairs] - stance_starts[:n_pairs]
    # Double support ≈ the shortest 50 % of stance bouts (rough heuristic)
    short_stances = np.sort(durations)[:max(1, n_pairs // 2)]
    total_samples = len(smv)
    dst_fraction  = float(np.sum(short_stances) / total_samples)
    return min(dst_fraction, 1.0)


def step_stride_regularity(smv: np.ndarray,
                            fs: float = SAMPLE_RATE) -> Tuple_[float, float]:
    """
    Step and Stride Regularity via autocorrelation (Moe-Nilssen 2004).

    AD1 = autocorrelation at ~1 step period   → step regularity
    AD2 = autocorrelation at ~1 stride period → stride regularity

    Perfect periodicity → AD1, AD2 ≈ 1.  Irregular/ataxic gait → lower.
    """
    n = len(smv)
    if n < 4 * fs:
        return 0.0, 0.0

    # Normalised autocorrelation
    smv_norm = smv - np.mean(smv)
    auto = np.correlate(smv_norm, smv_norm, mode="full")
    auto = auto[n - 1:]                 # keep positive lags
    auto /= (auto[0] + 1e-10)           # normalise to [−1, 1]

    # Rough step period estimate from peak detection in autocorrelation
    peaks_ac, _ = find_peaks(auto[:int(2 * fs)],
                             height=0.1, distance=int(0.25 * fs))

    if len(peaks_ac) < 2:
        # fallback: use 0.55 s (step) and 1.1 s (stride) as typical values
        p1 = int(0.55 * fs)
        p2 = int(1.10 * fs)
    else:
        p1 = int(peaks_ac[0])
        p2 = int(peaks_ac[1]) if len(peaks_ac) > 1 else 2 * p1

    p1 = max(1, min(p1, len(auto) - 1))
    p2 = max(1, min(p2, len(auto) - 1))

    return float(auto[p1]), float(auto[p2])


def sample_entropy(sig: np.ndarray, m: int = 2, r_frac: float = 0.2) -> float:
    """
    Sample Entropy (SampEn) — Richman & Moorman 2000.

    Measures signal complexity.  Higher SampEn → more irregular.
    Useful for distinguishing ataxic CP (high) from healthy (moderate).

    Parameters
    ----------
    sig    : signal array
    m      : template length (2 is standard)
    r_frac : tolerance as fraction of signal std
    """
    sig = np.asarray(sig, dtype=float)
    N   = len(sig)
    if N < 2 * (m + 1):
        return 0.0

    r = r_frac * np.std(sig)
    if r < 1e-10:
        return 0.0

    def _count_templates(length):
        count = 0
        for i in range(N - length):
            template = sig[i: i + length]
            matches  = np.sum(
                np.max(np.abs(
                    np.lib.stride_tricks.sliding_window_view(
                        sig, length) - template), axis=1) < r
            ) - 1  # exclude self-match
            count += max(0, matches)
        return count

    # Downsample for speed (use every 2nd sample on long windows)
    if N > 400:
        sig = sig[::2]
        N   = len(sig)

    A = _count_templates(m + 1)
    B = _count_templates(m)

    if B == 0:
        return 0.0
    return float(-np.log((A + 1e-10) / (B + 1e-10)))


def freeze_index(smv: np.ndarray, fs: float = SAMPLE_RATE) -> float:
    """
    Freeze Index (FI) — Moore et al. 2008.

    Ratio of high-frequency (freeze band: 3–8 Hz) to
    locomotion-band (0.5–3 Hz) power in the vertical acceleration.

    FI > ~2.0 indicates potential gait freezing episode.
    """
    freqs, psd = periodogram(smv, fs=fs)
    loco_mask   = (freqs >= 0.5) & (freqs < 3.0)
    freeze_mask = (freqs >= 3.0) & (freqs < 8.0)
    loco_power  = np.sum(psd[loco_mask])  + 1e-12
    freeze_power = np.sum(psd[freeze_mask])
    return float(freeze_power / loco_power)




# ═══════════════════════════════════════════════════════════════════════════════
#  COMBINED FEATURE VECTOR
# ═══════════════════════════════════════════════════════════════════════════════

def extract_window_features(window: pd.DataFrame) -> Optional[Dict[str, float]]:
    """
    Extract the full feature vector from one analysis window.

    Returns None if the window is too short or malformed.
    """
    required = ["smv_R", "smv_L", "gmv_R", "gmv_L",
                "acc_z_R", "acc_z_L", "gyr_z_R", "gyr_z_L"]
    if not all(c in window.columns for c in required):
        return None

    feats: Dict[str, float] = {}

    smv_R = window["smv_R"].values
    smv_L = window["smv_L"].values
    gmv_R = window["gmv_R"].values
    gmv_L = window["gmv_L"].values
    acc_R = window["acc_z_R"].values
    acc_L = window["acc_z_L"].values

    # ── Layer 1: time & frequency per channel ─────────────────────────────────
    for sig, name in [(smv_R, "smv_R"), (smv_L, "smv_L"),
                      (gmv_R, "gmv_R"), (gmv_L, "gmv_L"),
                      (acc_R, "acc_R"), (acc_L, "acc_L")]:
        feats.update(time_domain_features(sig, prefix=name))
        feats.update(frequency_domain_features(sig, prefix=name))

    # ── Layer 2: CP-specific clinical features ────────────────────────────────

    # Symmetry Index (acceleration RMS)
    feats["symmetry_index_accel"] = symmetry_index(acc_L, acc_R)
    feats["symmetry_index_smv"]   = symmetry_index(smv_L, smv_R)

    # Cadence (from combined bilateral signal)
    smv_combined = 0.5 * (smv_R + smv_L)
    cad, cad_cv = estimate_cadence(smv_combined)
    feats["cadence_spm"]         = cad
    feats["cadence_variability"] = cad_cv

    # Stride length asymmetry
    feats["stride_asym"] = estimate_stride_asymmetry(smv_L, smv_R)

    # Double support time
    feats["double_support_frac"] = estimate_double_support_time(smv_combined)

    # Step / stride regularity
    step_reg, stride_reg = step_stride_regularity(smv_combined)
    feats["step_regularity"]   = step_reg
    feats["stride_regularity"] = stride_reg

    # Gait Symmetry Index (temporal, via autocorrelation at half period)
    feats["gait_symmetry_index"] = float(
        1.0 - abs(step_reg - stride_reg) / (abs(step_reg) + abs(stride_reg) + 1e-10)
    )

    # Sample Entropy (complexity)
    feats["sample_entropy_R"] = sample_entropy(smv_R[:200])   # subsample for speed
    feats["sample_entropy_L"] = sample_entropy(smv_L[:200])

    # Freeze Index
    feats["freeze_index_R"] = freeze_index(smv_R)
    feats["freeze_index_L"] = freeze_index(smv_L)

    # Cross-correlation lag (timing offset between limbs — hemiplegic marker)
    corr = np.correlate(smv_R - np.mean(smv_R),
                        smv_L - np.mean(smv_L), mode="full")
    lags  = np.arange(-(len(smv_R) - 1), len(smv_R))
    lag_s = float(lags[np.argmax(corr)]) / SAMPLE_RATE
    feats["inter_limb_lag_s"] = lag_s
    feats["inter_limb_lag_abs"] = abs(lag_s)

    return feats


def extract_all_features(windows: List[pd.DataFrame],
                         verbose: bool = False) -> pd.DataFrame:
    """
    Run feature extraction over all windows for one subject.

    Returns a DataFrame where each row is one window's feature vector
    plus 'label' and 'subject_id' columns.
    """
    rows = []
    for i, w in enumerate(windows):
        feats = extract_window_features(w)
        if feats is None:
            continue
        if "label" in w.columns:
            feats["label"] = w["label"].iloc[0]
        if "subject_id" in w.columns:
            feats["subject_id"] = w["subject_id"].iloc[0]
        feats["window_idx"] = i
        rows.append(feats)
        if verbose and i % 10 == 0:
            print(f"    window {i}/{len(windows)}")

    return pd.DataFrame(rows)
