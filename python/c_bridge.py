"""
c_bridge.py - ctypes bridge to the zero-heap C99 predictive maintenance core (libpdm_fft.so)
Author: Aasutosh Verma
License: MIT
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LIB_PATH = ROOT / "c_core" / "libpdm_fft.so"

FS_HZ = 12800
RAW_WIN_LEN = 4096
FFT_1024 = 1024
FFT_2048 = 2048
ENV_LEN = 1024
ENV_FS_HZ = 3200
ENV_SPEC_BINS = 513
RAW_SPEC_BINS = 1025
NUM_CLASSES = 4
NUM_FEATURES = 12
LSB_PER_G = 2048

CLASS_NAMES = ["Healthy", "Outer Race", "Inner Race", "Ball Fault"]
ALARM_NAMES = ["NORMAL", "WATCH", "WARNING", "CRITICAL"]
ISO_ZONE_NAMES = ["A (Good)", "B (Satisfactory)", "C (Unsatisfactory)", "D (Unacceptable)"]

I16P = ctypes.POINTER(ctypes.c_int16)
U32P = ctypes.POINTER(ctypes.c_uint32)
I32P = ctypes.POINTER(ctypes.c_int32)


class VibFeatures(ctypes.Structure):
    _fields_ = [
        ("mean_lsb", ctypes.c_int32),
        ("rms_q4", ctypes.c_int32),
        ("peak_abs", ctypes.c_int32),
        ("crest_factor_q8", ctypes.c_int32),
        ("skewness_q8", ctypes.c_int32),
        ("kurtosis_q8", ctypes.c_int32),
        ("vel_rms_um_s", ctypes.c_int32),
        ("iso_zone", ctypes.c_uint32),
        ("band_low_e", ctypes.c_uint32),
        ("band_mid_e", ctypes.c_uint32),
        ("band_high_e", ctypes.c_uint32),
        ("high_band_ratio_q8", ctypes.c_int32),
        ("spectral_kurt_q8", ctypes.c_int32),
    ]


class EnvResult(ctypes.Structure):
    _fields_ = [
        ("bpfo_snr_q8", ctypes.c_int32),
        ("bpfi_snr_q8", ctypes.c_int32),
        ("bsf_snr_q8", ctypes.c_int32),
        ("ftf_snr_q8", ctypes.c_int32),
        ("bpfi_sideband_q8", ctypes.c_int32),
        ("bsf_sideband_q8", ctypes.c_int32),
        ("env_crest_q8", ctypes.c_int32),
        ("env_fault_energy_q8", ctypes.c_int32),
        ("env_rms_q4", ctypes.c_int32),
        ("bin_bpfo", ctypes.c_uint16),
        ("bin_bpfi", ctypes.c_uint16),
        ("bin_bsf", ctypes.c_uint16),
        ("bin_ftf", ctypes.c_uint16),
    ]


class ClassResult(ctypes.Structure):
    _fields_ = [
        ("features", ctypes.c_int32 * NUM_FEATURES),
        ("logits", ctypes.c_int32 * NUM_CLASSES),
        ("probs_permille", ctypes.c_int32 * NUM_CLASSES),
        ("pred_class", ctypes.c_uint32),
        ("confidence_permille", ctypes.c_int32),
    ]


class WindowResult(ctypes.Structure):
    _fields_ = [
        ("vib", VibFeatures),
        ("env", EnvResult),
        ("cls", ClassResult),
    ]


class RulOutput(ctypes.Structure):
    _fields_ = [
        ("health_index", ctypes.c_int32),
        ("alarm_state", ctypes.c_uint32),
        ("rul_est_h", ctypes.c_int32),
        ("rul_low_h", ctypes.c_int32),
        ("rul_high_h", ctypes.c_int32),
        ("trend_slope_q8", ctypes.c_int32),
    ]


class LatencyStats(ctypes.Structure):
    _fields_ = [
        ("p50_ns", ctypes.c_uint32),
        ("mean_ns", ctypes.c_uint32),
        ("p99_ns", ctypes.c_uint32),
        ("min_ns", ctypes.c_uint32),
        ("max_ns", ctypes.c_uint32),
    ]


class PdmBridge:
    def __init__(self, lib_path: Path | str = LIB_PATH) -> None:
        self.lib = ctypes.CDLL(str(lib_path))
        self._bind()

    def _bind(self) -> None:
        L = self.lib
        L.pdm_process_window.argtypes = [
            I16P, ctypes.c_uint32, ctypes.POINTER(WindowResult), U32P, U32P
        ]
        L.pdm_process_window.restype = None

        L.pdm_process_batch.argtypes = [
            I16P, U32P, ctypes.c_uint32, ctypes.POINTER(WindowResult)
        ]
        L.pdm_process_batch.restype = None

        L.pdm_ffi_fft_1024.argtypes = [I16P, I16P, I16P, ctypes.c_int]
        L.pdm_ffi_fft_1024.restype = None

        L.pdm_ffi_fft_2048.argtypes = [I16P, I16P, I16P, ctypes.c_int]
        L.pdm_ffi_fft_2048.restype = None

        L.pdm_ffi_rul_reset.argtypes = []
        L.pdm_ffi_rul_reset.restype = None

        L.pdm_ffi_rul_step.argtypes = [
            ctypes.c_int32, ctypes.POINTER(VibFeatures), ctypes.POINTER(EnvResult),
            ctypes.c_uint32, ctypes.POINTER(RulOutput)
        ]
        L.pdm_ffi_rul_step.restype = None

        L.pdm_ffi_bench_latency.argtypes = [
            I16P, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(LatencyStats), ctypes.POINTER(LatencyStats),
            ctypes.POINTER(LatencyStats), ctypes.POINTER(LatencyStats),
            ctypes.POINTER(LatencyStats),
        ]
        L.pdm_ffi_bench_latency.restype = None

        L.pdm_ffi_sizeof_rul_state.argtypes = []
        L.pdm_ffi_sizeof_rul_state.restype = ctypes.c_uint32
        L.pdm_ffi_sizeof_window_result.argtypes = []
        L.pdm_ffi_sizeof_window_result.restype = ctypes.c_uint32

    def fft_1024(self, x: np.ndarray, apply_hann: bool = False) -> tuple[np.ndarray, np.ndarray]:
        arr = np.ascontiguousarray(x, dtype=np.int16)
        assert arr.shape == (FFT_1024,)
        out_re = np.empty(FFT_1024, dtype=np.int16)
        out_im = np.empty(FFT_1024, dtype=np.int16)
        self.lib.pdm_ffi_fft_1024(
            arr.ctypes.data_as(I16P),
            out_re.ctypes.data_as(I16P),
            out_im.ctypes.data_as(I16P),
            1 if apply_hann else 0,
        )
        return out_re, out_im

    def fft_2048(self, x: np.ndarray, apply_hann: bool = False) -> tuple[np.ndarray, np.ndarray]:
        arr = np.ascontiguousarray(x, dtype=np.int16)
        assert arr.shape == (FFT_2048,)
        out_re = np.empty(FFT_2048, dtype=np.int16)
        out_im = np.empty(FFT_2048, dtype=np.int16)
        self.lib.pdm_ffi_fft_2048(
            arr.ctypes.data_as(I16P),
            out_re.ctypes.data_as(I16P),
            out_im.ctypes.data_as(I16P),
            1 if apply_hann else 0,
        )
        return out_re, out_im

    def process_window(
        self, raw: np.ndarray, rpm: float, return_spectra: bool = False
    ) -> tuple[WindowResult, np.ndarray | None, np.ndarray | None]:
        arr = np.ascontiguousarray(raw, dtype=np.int16)
        assert arr.shape == (RAW_WIN_LEN,)
        res = WindowResult()
        rpm_x10 = int(round(rpm * 10.0))
        if return_spectra:
            raw_spec = np.empty(RAW_SPEC_BINS, dtype=np.uint32)
            env_spec = np.empty(ENV_SPEC_BINS, dtype=np.uint32)
            self.lib.pdm_process_window(
                arr.ctypes.data_as(I16P),
                rpm_x10,
                ctypes.byref(res),
                raw_spec.ctypes.data_as(U32P),
                env_spec.ctypes.data_as(U32P),
            )
            return res, raw_spec, env_spec
        self.lib.pdm_process_window(
            arr.ctypes.data_as(I16P), rpm_x10, ctypes.byref(res), None, None
        )
        return res, None, None

    def process_batch(self, raw_batch: np.ndarray, rpms: np.ndarray) -> ctypes.Array:
        arr = np.ascontiguousarray(raw_batch, dtype=np.int16)
        n_win = arr.shape[0]
        assert arr.shape == (n_win, RAW_WIN_LEN)
        rpm_x10 = np.ascontiguousarray(np.round(rpms * 10.0), dtype=np.uint32)
        out = (WindowResult * n_win)()
        self.lib.pdm_process_batch(
            arr.ctypes.data_as(I16P),
            rpm_x10.ctypes.data_as(U32P),
            n_win,
            out,
        )
        return out

    def rul_reset(self) -> None:
        self.lib.pdm_ffi_rul_reset()

    def rul_step(self, t_hours: float, win_res: WindowResult) -> RulOutput:
        out = RulOutput()
        t_q4 = int(round(t_hours * 16.0))
        self.lib.pdm_ffi_rul_step(
            t_q4,
            ctypes.byref(win_res.vib),
            ctypes.byref(win_res.env),
            win_res.cls.pred_class,
            ctypes.byref(out),
        )
        return out

    def bench_latency(self, raw: np.ndarray, rpm: float, n_iters: int = 500) -> dict[str, dict[str, int]]:
        arr = np.ascontiguousarray(raw, dtype=np.int16)
        s_f1 = LatencyStats()
        s_f2 = LatencyStats()
        s_env = LatencyStats()
        s_cls = LatencyStats()
        s_full = LatencyStats()
        self.lib.pdm_ffi_bench_latency(
            arr.ctypes.data_as(I16P),
            int(round(rpm * 10.0)),
            int(n_iters),
            ctypes.byref(s_f1),
            ctypes.byref(s_f2),
            ctypes.byref(s_env),
            ctypes.byref(s_cls),
            ctypes.byref(s_full),
        )
        def to_dict(s: LatencyStats) -> dict[str, int]:
            return {
                "p50_ns": int(s.p50_ns),
                "mean_ns": int(s.mean_ns),
                "p99_ns": int(s.p99_ns),
                "min_ns": int(s.min_ns),
                "max_ns": int(s.max_ns),
            }
        return {
            "fft_1024": to_dict(s_f1),
            "fft_2048": to_dict(s_f2),
            "envelope": to_dict(s_env),
            "classifier": to_dict(s_cls),
            "full_pipeline": to_dict(s_full),
        }
