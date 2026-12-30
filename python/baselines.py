"""
baselines.py - Fair trained baselines for the 4-class bearing-fault benchmark
Author: Aasutosh Verma
License: MIT

Both baselines use the same classifier type as the C99 node (L2-regularised multinomial
logistic regression, trained with the same routine) and the same training data
(seed=100, 2,400 windows). They differ from the C99 classifier only in their features:

  * Raw FFT baseline: band energies of the raw (not demodulated) 2048-point spectrum plus
    peak magnitudes and peak-to-floor ratios at 1x, 2x and 3x the bearing fault frequencies
    (BPFO, BPFI, BSF, 2*BSF) in that raw spectrum. No envelope demodulation step.
  * Time-domain baseline: RMS, crest factor, kurtosis, skewness, peak, ISO velocity RMS,
    resonance-band energy ratio and spectral kurtosis. No spectral fault-frequency features.
"""

from __future__ import annotations

import numpy as np

from python.c_bridge import FS_HZ, FFT_2048
from python.bearing_sim import ORD_BPFO, ORD_BPFI, ORD_BSF
from python.train_classifier import train_softmax_l2

RAW_BANDS_HZ = ((10, 500), (500, 1500), (1500, 2500), (2500, 3500), (3500, 4500), (4500, 6000))
RAW_ORDERS = (ORD_BPFO, ORD_BPFI, ORD_BSF, 2.0 * ORD_BSF)

RAW_FEATURE_NAMES = (
    [f"log_band_energy_{lo}_{hi}Hz" for lo, hi in RAW_BANDS_HZ]
    + [f"{name}_{h}x_{kind}" for name in ("BPFO", "BPFI", "BSF", "2BSF") for h in (1, 2, 3)
       for kind in ("log_peak", "peak_to_floor")]
)
TD_FEATURE_NAMES = [
    "log_rms", "crest_factor", "kurtosis", "skewness", "log_peak",
    "log_velocity_rms", "high_band_ratio", "spectral_kurtosis",
]


def raw_fft_features(X: np.ndarray, rpms: np.ndarray) -> np.ndarray:
    """Features from the raw 2048-point spectrum (centre 2048 samples, Hann window), no envelope."""
    nfft = FFT_2048
    hann = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(nfft) / nfft))
    df = FS_HZ / nfft
    Xc = X[:, 1024 : 1024 + nfft].astype(np.float64)
    Xc = (Xc - Xc.mean(axis=1, keepdims=True)) * hann[None, :]
    mag = np.abs(np.fft.rfft(Xc, axis=1))
    power = mag * mag
    feats = np.zeros((len(X), len(RAW_FEATURE_NAMES)), dtype=np.float64)
    band_slices = [(int(lo / df), int(hi / df)) for lo, hi in RAW_BANDS_HZ]
    floor_lo = int(200 / df)
    for i in range(len(X)):
        col = 0
        for a, b in band_slices:
            feats[i, col] = np.log(power[i, a:b].sum() + 1.0)
            col += 1
        floor = float(np.median(mag[i, floor_lo:])) + 1e-9
        fr = float(rpms[i]) / 60.0
        for order in RAW_ORDERS:
            for h in (1, 2, 3):
                b = int(round(order * fr * h / df))
                if b < 3 or b >= mag.shape[1] - 3:
                    feats[i, col] = 0.0
                    feats[i, col + 1] = 0.0
                else:
                    pk = float(mag[i, b - 2 : b + 3].max())
                    feats[i, col] = np.log(pk + 1.0)
                    feats[i, col + 1] = pk / floor
                col += 2
    return feats


def time_domain_features(res_arr) -> np.ndarray:
    """Time-domain features computed by the C99 vib_features module (no fault-frequency spectra)."""
    feats = np.empty((len(res_arr), len(TD_FEATURE_NAMES)), dtype=np.float64)
    for i, w in enumerate(res_arr):
        v = w.vib
        feats[i] = [
            np.log(v.rms_q4 + 1.0),
            v.crest_factor_q8 / 256.0,
            v.kurtosis_q8 / 256.0,
            v.skewness_q8 / 256.0,
            np.log(v.peak_abs + 1.0),
            np.log(v.vel_rms_um_s + 1.0),
            v.high_band_ratio_q8 / 256.0,
            v.spectral_kurt_q8 / 256.0,
        ]
    return feats


class SoftmaxBaseline:
    """Same multinomial logistic regression used to train the C99 classifier."""

    def __init__(self) -> None:
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None

    def fit(self, F: np.ndarray, y: np.ndarray) -> "SoftmaxBaseline":
        self.W, self.b = train_softmax_l2(F.astype(np.float64), y)
        return self

    def predict(self, F: np.ndarray) -> np.ndarray:
        assert self.W is not None and self.b is not None
        return (F @ self.W.T + self.b).argmax(axis=1).astype(np.int32)
