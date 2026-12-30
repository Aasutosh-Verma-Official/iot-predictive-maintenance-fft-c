"""
bearing_sim.py - Physics-based synthetic vibration generator for a standard 6205 ball bearing
Author: Aasutosh Verma
License: MIT

Standard 6205 deep-groove ball bearing geometry:
  Nb = 9 balls, Bd = 7.9375 mm, Pd = 39.04 mm, contact angle phi = 0 deg
  FTF  = 0.39834 * fr
  BSF  = 2.35742 * fr  (ball defects also strongly excite 2*BSF = 4.71485 * fr)
  BPFO = 3.58507 * fr
  BPFI = 5.41493 * fr
"""

from __future__ import annotations

import numpy as np
from python.c_bridge import FS_HZ, LSB_PER_G, RAW_WIN_LEN

NB = 9
BD_MM = 7.9375
PD_MM = 39.04
R_RATIO = BD_MM / PD_MM

ORD_FTF = 0.5 * (1.0 - R_RATIO)
ORD_BSF = (PD_MM / (2.0 * BD_MM)) * (1.0 - R_RATIO * R_RATIO)
ORD_BPFO = (NB / 2.0) * (1.0 - R_RATIO)
ORD_BPFI = (NB / 2.0) * (1.0 + R_RATIO)

T_VEC = np.arange(RAW_WIN_LEN, dtype=np.float64) / FS_HZ


def fault_freqs_hz(rpm: float) -> dict[str, float]:
    fr = rpm / 60.0
    return {
        "fr": fr,
        "FTF": ORD_FTF * fr,
        "BSF": ORD_BSF * fr,
        "BPFO": ORD_BPFO * fr,
        "BPFI": ORD_BPFI * fr,
    }


def _build_impact_train(
    rng: np.random.Generator,
    fault_class: int,
    rpm: float,
    severity_g: float,
    load: float,
) -> np.ndarray:
    """Vectorized damped structural-resonance impact train with slip jitter & modulation."""
    if fault_class == 0 or severity_g <= 0.0:
        return np.zeros(RAW_WIN_LEN, dtype=np.float64)

    fr = rpm / 60.0
    freqs = fault_freqs_hz(rpm)
    f_res = rng.uniform(3250.0, 3850.0)
    zeta = rng.uniform(0.038, 0.062)
    tau_decay = 1.0 / (2.0 * np.pi * f_res * zeta)

    # Impulse kernel length ~ 64 samples (5 ms, plenty for damped resonance decay)
    k_len = 64
    tk = np.arange(k_len, dtype=np.float64) / FS_HZ
    kernel = np.exp(-tk / tau_decay) * np.sin(2.0 * np.pi * f_res * tk)
    kernel /= np.max(np.abs(kernel)) + 1e-12

    if fault_class == 1:  # Outer race: stationary in load zone -> BPFO
        f_imp = freqs["BPFO"]
    elif fault_class == 2:  # Inner race: rotates through load zone -> BPFI modulated at fr
        f_imp = freqs["BPFI"]
    else:  # Ball fault: strikes both races (2*BSF) with alternate asymmetry, modulated at FTF
        f_imp = 2.0 * freqs["BSF"]

    period_s = 1.0 / f_imp
    n_imp = int(np.ceil((RAW_WIN_LEN / FS_HZ) / period_s)) + 2
    t0 = rng.uniform(0.0, period_s)
    # Slip jitter: +/- 1.5% timing jitter around nominal period
    jitter = rng.normal(0.0, 0.014 * period_s, size=n_imp)
    t_imp = t0 + np.arange(n_imp, dtype=np.float64) * period_s + jitter
    idx_imp = np.round(t_imp * FS_HZ).astype(np.int64)
    valid = (idx_imp >= 0) & (idx_imp < RAW_WIN_LEN)
    idx_imp = idx_imp[valid]
    t_imp = t_imp[valid]

    phi_mod = rng.uniform(0.0, 2.0 * np.pi)
    if fault_class == 1:
        # Outer race: nearly constant amplitude with slight random load ripple
        amps = severity_g * (0.85 + 0.30 * load) * rng.uniform(0.88, 1.12, size=len(idx_imp))
    elif fault_class == 2:
        # Inner race: strong load-zone modulation at shaft speed fr
        mod = 1.0 + 0.68 * np.cos(2.0 * np.pi * fr * t_imp + phi_mod)
        amps = severity_g * (0.85 + 0.30 * load) * mod * rng.uniform(0.90, 1.10, size=len(idx_imp))
    else:
        # Ball fault: alternating inner/outer race hit asymmetry (excites both 1x BSF and 2x BSF)
        # plus cage frequency FTF load-zone modulation
        alt = np.where((np.arange(len(idx_imp)) % 2) == 0, 1.15, 0.68)
        mod = 1.0 + 0.58 * np.cos(2.0 * np.pi * freqs["FTF"] * t_imp + phi_mod)
        amps = severity_g * (0.85 + 0.30 * load) * alt * mod * rng.uniform(0.88, 1.12, size=len(idx_imp))

    # Build sparse impulse train and convolve with structural resonance kernel (fast vectorized FFT/conv)
    imp_train = np.zeros(RAW_WIN_LEN, dtype=np.float64)
    np.add.at(imp_train, idx_imp, amps)
    sig = np.convolve(imp_train, kernel, mode="full")[:RAW_WIN_LEN]
    return sig


def generate_window(
    rng: np.random.Generator,
    fault_class: int,
    rpm: float,
    load: float = 0.7,
    snr_db: float = 3.0,
    severity_g: float | None = None,
    add_random_knock: bool = False,
) -> np.ndarray:
    """
    Generate one 4096-sample int16 vibration window at 12.8 kHz (+/- 16 g full scale).
    fault_class: 0=Healthy, 1=Outer Race, 2=Inner Race, 3=Ball Fault.
    snr_db: SNR of the bearing impact train relative to broadband Gaussian noise (for faulty classes);
            for healthy windows, controls the broadband noise level realistically.
    """
    fr = rpm / 60.0
    p1, p2, p3 = rng.uniform(0.0, 2.0 * np.pi, size=3)

    # 1. Shaft harmonics (imbalance 1x, misalignment 2x & 3x) in g
    # Keep 1x velocity in realistic ISO Zone A/B (~0.6 - 1.5 mm/s) for healthy machines
    a1 = rng.uniform(0.015, 0.045) * (0.7 + 0.5 * load)
    a2 = rng.uniform(0.008, 0.025) * (0.7 + 0.5 * load)
    a3 = rng.uniform(0.004, 0.014) * (0.7 + 0.5 * load)
    shaft = (
        a1 * np.sin(2.0 * np.pi * fr * T_VEC + p1)
        + a2 * np.sin(2.0 * np.pi * 2.0 * fr * T_VEC + p2)
        + a3 * np.sin(2.0 * np.pi * 3.0 * fr * T_VEC + p3)
    )

    # 2. Structural background hum (mild motor electromagnetic 100/120 Hz + gear/housing tone)
    hum = rng.uniform(0.005, 0.015) * np.sin(2.0 * np.pi * 100.0 * T_VEC + rng.uniform(0, 6.28))

    # 3. Bearing defect impact train
    if severity_g is None:
        severity_g = 0.0 if fault_class == 0 else rng.uniform(0.45, 1.35)

    impacts = _build_impact_train(rng, fault_class, rpm, severity_g, load)

    # 4. Broadband Gaussian noise calibrated to target SNR relative to impact RMS
    if fault_class != 0 and severity_g > 0.0:
        imp_rms = float(np.sqrt(np.mean(impacts * impacts))) + 1e-9
        noise_rms = imp_rms / (10.0 ** (snr_db / 20.0))
        # Clamp noise to physically plausible sensor/machine floor
        noise_rms = float(np.clip(noise_rms, 0.03, 0.85))
    else:
        # Healthy machine noise varies across the same realistic sensor floor
        base_imp = 0.14
        noise_rms = float(np.clip(base_imp / (10.0 ** (snr_db / 20.0)), 0.05, 0.45))

    noise = rng.normal(0.0, noise_rms, size=RAW_WIN_LEN)

    # 5. Occasional non-periodic impulsive mechanical knock (tests robustness of kurtosis baselines)
    if add_random_knock or rng.random() < 0.08:
        n_knocks = rng.integers(1, 3)
        for _ in range(n_knocks):
            k_pos = int(rng.integers(64, RAW_WIN_LEN - 64))
            k_amp = rng.uniform(0.6, 1.6) * (1.0 if rng.random() < 0.5 else -1.0)
            tk = np.arange(32, dtype=np.float64) / FS_HZ
            knock = k_amp * np.exp(-tk / 0.0006) * np.sin(2.0 * np.pi * rng.uniform(1200.0, 2400.0) * tk)
            noise[k_pos : k_pos + 32] += knock

    sig_g = shaft + hum + impacts + noise
    sig_lsb = np.round(sig_g * LSB_PER_G)
    return np.clip(sig_lsb, -32768, 32767).astype(np.int16)


def generate_dataset(
    seed: int,
    n_per_class: int = 600,
    snr_grid: tuple[float, ...] = (-14.0, -11.0, -8.0, -5.0, -2.0, 2.0, 6.0, 10.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a balanced 4-class dataset across speeds (900-1800 RPM), loads, and SNRs."""
    rng = np.random.default_rng(seed)
    total = n_per_class * 4
    X = np.empty((total, RAW_WIN_LEN), dtype=np.int16)
    y = np.empty(total, dtype=np.int32)
    rpms = np.empty(total, dtype=np.float64)
    snrs = np.empty(total, dtype=np.float64)

    idx = 0
    for cls in range(4):
        for i in range(n_per_class):
            rpm = float(rng.uniform(900.0, 1800.0))
            load = float(rng.uniform(0.3, 1.0))
            snr = float(snr_grid[i % len(snr_grid)])
            X[idx] = generate_window(rng, cls, rpm, load=load, snr_db=snr)
            y[idx] = cls
            rpms[idx] = rpm
            snrs[idx] = snr
            idx += 1

    # Deterministic shuffle
    perm = rng.permutation(total)
    return X[perm], y[perm], rpms[perm], snrs[perm]
