"""
run_benchmark.py - Seeded (seed=42) benchmark for iot-predictive-maintenance-fft-c
Author: Aasutosh Verma
License: MIT

Evaluates:
  1. 4-class bearing fault classification (2,400 held-out windows, 900-1800 RPM, -6 to +10 dB SNR):
     - (a) Trained time-domain baseline (RMS, kurtosis, crest factor, ...; same softmax classifier)
     - (b) Trained raw FFT baseline (raw-spectrum band energies + peaks at 1x/2x/3x fault
           frequencies, no envelope demodulation; same softmax classifier)
     - (c) C99 fixed-point envelope + integer classifier
  2. Q15 FFT accuracy vs float64 (N=1024 and N=2048) & bit-exact integer classifier parity
  3. 30-day compressed degradation run-to-failure + 30-day healthy control run (lead time, false alarms, RUL error)
  4. Edge vs cloud uplink bandwidth reduction at 12.8 kHz
  5. Exact module footprint (.text, .rodata, static RAM) and clock_gettime latency
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from python.c_bridge import (
    CLASS_NAMES,
    ENV_FS_HZ,
    ENV_SPEC_BINS,
    FFT_1024,
    FFT_2048,
    FS_HZ,
    NUM_CLASSES,
    NUM_FEATURES,
    RAW_SPEC_BINS,
    RAW_WIN_LEN,
    PdmBridge,
)
from python.bearing_sim import (
    ORD_BPFI,
    ORD_BPFO,
    ORD_BSF,
    generate_dataset,
    generate_window,
)
from python.baselines import SoftmaxBaseline, raw_fft_features, time_domain_features

ROOT = Path(__file__).resolve().parent.parent


def read_failure_threshold() -> int:
    """Read the one failure threshold from the C header."""
    txt = (ROOT / "c_core" / "include" / "pdm_types.h").read_text(encoding="utf-8")
    return int(re.search(r"#define\s+PDM_HI_FAIL_TH\s+(\d+)", txt).group(1))


HI_FAIL_THRESHOLD = read_failure_threshold()
OUT_JSON = ROOT / "outputs" / "benchmark_summary.json"
WEIGHTS_H = ROOT / "c_core" / "include" / "pdm_model_weights.h"


def parse_exported_weights() -> tuple[np.ndarray, np.ndarray]:
    """Parse exact integer W and B from c_core/include/pdm_model_weights.h for bit-exact parity."""
    txt = WEIGHTS_H.read_text(encoding="utf-8")
    w_sec = txt.split("k_pdm_cls_weights")[1].split(";")[0]
    w_body = w_sec[w_sec.index("{") + 1 : w_sec.rindex("}")]
    rows = []
    for part in w_body.split("{")[1:]:
        nums = part.split("}")[0]
        rows.append([int(x.strip()) for x in nums.split(",") if x.strip()])
    b_sec = txt.split("k_pdm_cls_bias")[1].split(";")[0]
    b_body = b_sec[b_sec.index("{") + 1 : b_sec.rindex("}")]
    B = np.array([int(x.strip()) for x in b_body.split(",") if x.strip()], dtype=np.int64)
    return np.array(rows, dtype=np.int64), B


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    acc = float((y_true == y_pred).mean())
    recalls = []
    f1s = []
    for c in range(NUM_CLASSES):
        tp = cm[c, c]
        fn = cm[c, :].sum() - tp
        fp = cm[:, c].sum() - tp
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        recalls.append(float(rec))
        f1s.append(float(f1))
    return {
        "accuracy": acc,
        "macro_f1": float(np.mean(f1s)),
        "per_class_recall": {CLASS_NAMES[c]: recalls[c] for c in range(NUM_CLASSES)},
        "per_class_f1": {CLASS_NAMES[c]: f1s[c] for c in range(NUM_CLASSES)},
        "confusion_matrix": cm.tolist(),
    }


def eval_q15_fft_accuracy(bridge: PdmBridge) -> dict:
    """Compare Q15 FFT (N=1024 and N=2048) against float64 numpy.fft on analytic multi-tone signals."""
    results = {}
    for n_fft, fn in [(FFT_1024, bridge.fft_1024), (FFT_2048, bridge.fft_2048)]:
        idx = np.arange(n_fft, dtype=np.float64)
        # Analytic 3-tone signal with exact bin frequencies (bins 17, 73, 211)
        x_f = (
            14000.0 * np.cos(2.0 * np.pi * 17.0 * idx / n_fft)
            + 8000.0 * np.sin(2.0 * np.pi * 73.0 * idx / n_fft)
            + 5000.0 * np.cos(2.0 * np.pi * 211.0 * idx / n_fft + 0.4)
        )
        x_q15 = np.round(x_f).astype(np.int16)
        re_q, im_q = fn(x_q15, apply_hann=False)
        # Per-stage scaling divides by N
        c_q = (re_q.astype(np.float64) + 1j * im_q.astype(np.float64)) * n_fft
        c_ref = np.fft.fft(x_q15.astype(np.float64))

        err = c_q - c_ref
        sig_pow = float(np.sum(np.abs(c_ref) ** 2))
        err_pow = float(np.sum(np.abs(err) ** 2)) + 1e-12
        snr_db = 10.0 * np.log10(sig_pow / err_pow)
        rel_l2 = float(np.sqrt(err_pow / sig_pow))

        # Check peak bin exactness
        mag_q = np.abs(c_q[: n_fft // 2 + 1])
        top3 = sorted(np.argsort(mag_q)[-3:].tolist())
        results[f"fft_{n_fft}"] = {
            "n_fft": n_fft,
            "snr_db": round(snr_db, 2),
            "rel_l2_error": round(rel_l2, 6),
            "expected_bins": [17, 73, 211],
            "detected_top3_bins": top3,
            "bins_exact": top3 == [17, 73, 211],
        }
    return results



def compute_rul_metrics(trace: list, warn_day: float | None, fail_day: float) -> dict:
    """RUL accuracy from Warning onset to the nominal failure day, plus monotonicity checks."""
    if warn_day is None:
        return {}
    sel = [p for p in trace if p["t_days"] >= warn_day - 1e-9 and p["t_days"] <= fail_day + 1e-9]
    n_missing = sum(1 for p in sel if p["rul_est_h"] < 0)
    ev = [p for p in sel if p["rul_est_h"] >= 0]
    abs_err = [abs(p["rul_est_h"] - p["true_rul_h"]) for p in ev]
    pct = [abs(p["rul_est_h"] - p["true_rul_h"]) / p["true_rul_h"] * 100.0 for p in ev if p["true_rul_h"] > 0]
    alpha = 0.2
    # alpha-lambda: prediction within +/-20% of the true RUL (with a +/-10 h floor near end of life)
    within = [
        abs(p["rul_est_h"] - p["true_rul_h"]) <= max(alpha * p["true_rul_h"], 10.0)
        for p in ev if p["true_rul_h"] > 0
    ]
    in_band = [p["rul_low_h"] <= p["true_rul_h"] <= p["rul_high_h"] for p in ev]
    rises = 0
    max_rise = 0
    prev = None
    for p in trace:
        if p["rul_est_h"] < 0:
            continue
        if prev is not None and p["rul_est_h"] > prev:
            rises += 1
            max_rise = max(max_rise, p["rul_est_h"] - prev)
        prev = p["rul_est_h"]
    first = next((p for p in trace if p["rul_est_h"] >= 0), None)
    return {
        "window": f"Warning onset (Day {warn_day:.2f}) to failure (Day {fail_day:.1f})",
        "n_snapshots": len(sel),
        "n_without_estimate": n_missing,
        "first_rul_day": first["t_days"] if first else None,
        "mae_h": round(float(np.mean(abs_err)), 2) if abs_err else None,
        "mean_abs_pct_error": round(float(np.mean(pct)), 2) if pct else None,
        "alpha": alpha,
        "alpha_lambda_pct": round(100.0 * float(np.mean(within)), 2) if within else None,
        "confidence_band_coverage_pct": round(100.0 * float(np.mean(in_band)), 2) if in_band else None,
        "rul_upward_steps": rises,
        "max_upward_step_h": max_rise,
    }


def simulate_30day_run(
    bridge: PdmBridge, seed: int, faulty: bool, rfft_model: SoftmaxBaseline
) -> dict:
    """
    30-day compressed run (360 snapshots, 1 every 2 hours, t = 0..718 h).
    Faulty run: outer-race defect initiates around Day 6 and grows exponentially to failure at Day 28 (672 h).
    Healthy control run: identical speed/load/noise profile + occasional non-periodic knocks, no bearing defect.
    """
    rng = np.random.default_rng(seed)
    n_steps = 360  # 30 days * 12 snapshots/day (every 2 h)
    t_hours = np.arange(n_steps, dtype=np.float64) * 2.0
    t_days = t_hours / 24.0
    fail_day = 28.0
    fail_hour = fail_day * 24.0

    # Realistic varying shaft speed (1150..1720 RPM) and load (0.45..0.95)
    rpms = 1440.0 + 210.0 * np.sin(2.0 * np.pi * t_days / 3.5) + 60.0 * np.cos(2.0 * np.pi * t_days / 1.0)
    loads = 0.70 + 0.18 * np.sin(2.0 * np.pi * t_days / 1.0 + 0.5)

    X = np.empty((n_steps, RAW_WIN_LEN), dtype=np.int16)
    severities = np.zeros(n_steps, dtype=np.float64)

    for i in range(n_steps):
        d = t_days[i]
        # Occasional non-periodic external mechanical knock (~5% of snapshots in both runs)
        knock = bool(rng.random() < 0.05)
        if faulty and d >= 5.5:
            # Smooth exponential spall growth from incipient (0.04 g at Day 6) to severe failure (~2.2 g at Day 28)
            sev = 0.045 * np.exp(0.175 * (d - 5.5))
            severities[i] = min(sev, 3.5)
            # Fixed realistic machine background noise (~0.11 g) so SNR naturally improves as fault grows
            noise_g = 0.11
            # Convert to approximate snr_db for generate_window, or pass explicit severity + snr calibrated to noise floor
            # Estimate impact RMS ~ 0.19 * sev
            imp_rms_est = 0.19 * severities[i]
            snr_db = float(20.0 * np.log10((imp_rms_est + 1e-6) / noise_g))
            X[i] = generate_window(
                rng, fault_class=1, rpm=float(rpms[i]), load=float(loads[i]),
                snr_db=snr_db, severity_g=float(severities[i]), add_random_knock=knock,
            )
        else:
            X[i] = generate_window(
                rng, fault_class=0, rpm=float(rpms[i]), load=float(loads[i]),
                snr_db=2.0, severity_g=0.0, add_random_knock=knock,
            )

    res_arr = bridge.process_batch(X, rpms)
    raw_fft_preds = rfft_model.predict(raw_fft_features(X, rpms))

    bridge.rul_reset()
    trace = []
    c99_first_watch_day = None
    c99_first_warn_day = None
    c99_first_crit_day = None
    td_first_warn_day = None
    rfft_first_warn_day = None

    c99_false_alarms = 0
    td_false_alarms = 0
    rfft_false_alarms = 0

    td_consec = 0
    rfft_consec = 0

    for i in range(n_steps):
        w = res_arr[i]
        rul = bridge.rul_step(float(t_hours[i]), w)
        d = float(t_days[i])
        true_rul_h = max(0.0, fail_hour - float(t_hours[i])) if faulty else -1.0

        # Baseline (a): Time-domain warning (kurtosis > 4.5 or vel_rms > 2.8 mm/s ISO Zone C)
        kurt = w.vib.kurtosis_q8 / 256.0
        vel_mm_s = w.vib.vel_rms_um_s / 1000.0
        td_flag = (kurt > 4.5) or (vel_mm_s >= 2.8)
        if td_flag:
            td_consec += 1
        else:
            td_consec = 0
        td_alarm = td_consec >= 2

        # Baseline (b): trained raw FFT classifier warning (3 consecutive fault detections)
        rfft_flag = int(raw_fft_preds[i]) != 0
        if rfft_flag:
            rfft_consec += 1
        else:
            rfft_consec = 0
        rfft_alarm = rfft_consec >= 3

        if faulty:
            if c99_first_watch_day is None and rul.alarm_state >= 1:
                c99_first_watch_day = d
            if c99_first_warn_day is None and rul.alarm_state >= 2:
                c99_first_warn_day = d
            if c99_first_crit_day is None and rul.alarm_state >= 3:
                c99_first_crit_day = d
            if td_first_warn_day is None and td_alarm:
                td_first_warn_day = d
            if rfft_first_warn_day is None and rfft_alarm:
                rfft_first_warn_day = d
        else:
            if rul.alarm_state >= 2:
                c99_false_alarms += 1
            if td_alarm:
                td_false_alarms += 1
            if rfft_alarm:
                rfft_false_alarms += 1

        trace.append({
            "step": i,
            "t_hours": round(float(t_hours[i]), 2),
            "t_days": round(d, 3),
            "rpm": round(float(rpms[i]), 1),
            "severity_g": round(float(severities[i]), 4),
            "health_index": int(rul.health_index),
            "alarm_state": int(rul.alarm_state),
            "rul_est_h": int(rul.rul_est_h),
            "rul_low_h": int(rul.rul_low_h),
            "rul_high_h": int(rul.rul_high_h),
            "true_rul_h": round(true_rul_h, 1),
            "pred_class": int(w.cls.pred_class),
            "confidence": round(w.cls.confidence_permille / 10.0, 1),
            "bpfo_snr": round(w.env.bpfo_snr_q8 / 256.0, 2),
            "vel_rms_mm_s": round(vel_mm_s, 3),
            "iso_zone": int(w.vib.iso_zone),
            "kurtosis": round(kurt, 2),
            "td_alarm": td_alarm,
            "rfft_alarm": rfft_alarm,
        })

    # RUL checkpoints at Days 18, 21, 24, 26 for faulty run
    checkpoints = []
    rul_metrics: dict = {}
    if faulty:
        for cp_day in [18.0, 21.0, 24.0, 26.0]:
            idx = int(round(cp_day * 12))
            pt = trace[idx]
            err_h = abs(pt["rul_est_h"] - pt["true_rul_h"]) if pt["rul_est_h"] >= 0 else None
            in_band = (
                (pt["rul_low_h"] <= pt["true_rul_h"] <= pt["rul_high_h"])
                if pt["rul_est_h"] >= 0
                else False
            )
            checkpoints.append({
                "day": cp_day,
                "true_rul_h": pt["true_rul_h"],
                "rul_est_h": pt["rul_est_h"],
                "rul_low_h": pt["rul_low_h"],
                "rul_high_h": pt["rul_high_h"],
                "abs_error_h": round(err_h, 1) if err_h is not None else None,
                "in_confidence_band": in_band,
            })
        rul_metrics = compute_rul_metrics(trace, c99_first_warn_day, fail_day)

    fail_pt = next((p for p in trace if p["health_index"] <= HI_FAIL_THRESHOLD), None)
    return {
        "faulty": faulty,
        "fail_day": fail_day if faulty else None,
        "failure_threshold_hi": HI_FAIL_THRESHOLD,
        "c99_first_failure_day": fail_pt["t_days"] if fail_pt else None,
        "c99_first_failure_hi": fail_pt["health_index"] if fail_pt else None,
        "post_failure_hi_policy": "HI is non-increasing after the first time it reaches <= failure_threshold_hi, until reset.",
        "c99_first_watch_day": round(c99_first_watch_day, 2) if c99_first_watch_day is not None else None,
        "c99_first_warning_day": round(c99_first_warn_day, 2) if c99_first_warn_day is not None else None,
        "c99_first_critical_day": round(c99_first_crit_day, 2) if c99_first_crit_day is not None else None,
        "c99_lead_time_days": round(fail_day - c99_first_warn_day, 2) if (faulty and c99_first_warn_day is not None) else None,
        "td_first_warning_day": round(td_first_warn_day, 2) if td_first_warn_day is not None else None,
        "td_lead_time_days": round(fail_day - td_first_warn_day, 2) if (faulty and td_first_warn_day is not None) else None,
        "rfft_first_warning_day": round(rfft_first_warn_day, 2) if rfft_first_warn_day is not None else None,
        "rfft_lead_time_days": round(fail_day - rfft_first_warn_day, 2) if (faulty and rfft_first_warn_day is not None) else None,
        "c99_false_alarms": c99_false_alarms,
        "td_false_alarms": td_false_alarms,
        "rfft_false_alarms": rfft_false_alarms,
        "rul_checkpoints": checkpoints,
        "rul_metrics": rul_metrics,
        "trace": trace if faulty else [],  # keep JSON compact
    }


def measure_footprint(bridge: PdmBridge) -> dict:
    """Parse exact .text, .rodata, .data, .bss per C99 module using size -A."""
    modules = ["fft_q15", "vib_features", "envelope", "fault_classifier", "health_rul", "pdm_ffi"]
    mod_sizes = {}
    core_text = 0
    core_rodata = 0

    for m in modules:
        obj = ROOT / "c_core" / "src" / f"{m}.o"
        out = subprocess.check_output(["size", "-A", str(obj)], text=True)
        sec = {"text": 0, "rodata": 0, "data": 0, "bss": 0}
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 2:
                name = parts[0]
                try:
                    val = int(parts[1])
                except ValueError:
                    continue
                if name == ".text":
                    sec["text"] += val
                elif name.startswith(".rodata"):
                    sec["rodata"] += val
                elif name == ".data":
                    sec["data"] += val
                elif name == ".bss":
                    sec["bss"] += val
        mod_sizes[m] = sec
        if m != "pdm_ffi":
            core_text += sec["text"]
            core_rodata += sec["rodata"]

    # Static RAM on device: pdm_rul_state_t + pdm_window_result_t + envelope/FFT working buffers
    rul_state_b = int(bridge.lib.pdm_ffi_sizeof_rul_state())
    win_res_b = int(bridge.lib.pdm_ffi_sizeof_window_result())
    # Working buffers during pdm_process_window:
    #   raw_4096 (8192 B) + fft_re/im_2048 (8192 B) + raw_mag2 (4100 B)
    #   or envelope stack: env_decim[1024] (4096 B) + fft_re/im_1024 (4096 B) + env_mag2 (2052 B) + env_scaled (2048 B)
    device_working_ram_b = 8192 + 4096 + 4100 + rul_state_b + win_res_b

    return {
        "modules": mod_sizes,
        "core_text_bytes": core_text,
        "core_rodata_bytes": core_rodata,
        "core_flash_total_bytes": core_text + core_rodata,
        "sizeof_rul_state_bytes": rul_state_b,
        "sizeof_window_result_bytes": win_res_b,
        "device_static_ram_bytes": device_working_ram_b,
    }


def main() -> None:
    t0 = time.perf_counter()
    bridge = PdmBridge()

    # 1. Held-out classification benchmark (seed=42, 2,400 windows)
    print("Generating held-out test set (seed=42, 2400 windows)...")
    X_te, y_te, rpms_te, snrs_te = generate_dataset(seed=42, n_per_class=600)

    print("Running C99 envelope + integer classifier on 2400 windows...")
    res_arr = bridge.process_batch(X_te, rpms_te)
    c99_preds = np.array([res_arr[i].cls.pred_class for i in range(len(X_te))], dtype=np.int32)

    # Verify bit-exact integer parity between Python and C99
    W_int, B_int = parse_exported_weights()
    exact_class_matches = 0
    exact_logit_matches = 0
    for i in range(len(X_te)):
        f = np.array(list(res_arr[i].cls.features), dtype=np.int64)
        c_logits = np.array(list(res_arr[i].cls.logits), dtype=np.int64)
        py_logits = np.zeros(NUM_CLASSES, dtype=np.int64)
        for c in range(NUM_CLASSES):
            acc = int(B_int[c])
            for j in range(NUM_FEATURES):
                acc += (int(W_int[c, j]) * int(f[j])) >> 8
            py_logits[c] = acc
        if np.array_equal(py_logits, c_logits):
            exact_logit_matches += 1
        if int(py_logits.argmax()) == int(c99_preds[i]):
            exact_class_matches += 1

    print("Training fair baselines on the same training set (seed=100) and classifier type...")
    X_tr, y_tr, rpms_tr, _ = generate_dataset(seed=100, n_per_class=600)
    res_tr = bridge.process_batch(X_tr, rpms_tr)
    td_model = SoftmaxBaseline().fit(time_domain_features(res_tr), y_tr)
    rfft_model = SoftmaxBaseline().fit(raw_fft_features(X_tr, rpms_tr), y_tr)
    td_preds = td_model.predict(time_domain_features(res_arr))
    rfft_preds = rfft_model.predict(raw_fft_features(X_te, rpms_te))

    cls_summary = {
        "n_windows": int(len(X_te)),
        "time_domain_baseline": compute_metrics(y_te, td_preds),
        "raw_fft_baseline": compute_metrics(y_te, rfft_preds),
        "c99_envelope_classifier": compute_metrics(y_te, c99_preds),
        "baseline_training": {
            "train_seed": 100,
            "classifier": "L2-regularised multinomial logistic regression (same routine as the C99 classifier)",
            "time_domain_features": "RMS, crest factor, kurtosis, skewness, peak, velocity RMS, high-band ratio, spectral kurtosis",
            "raw_fft_features": "6 raw-spectrum band energies + log peak and peak-to-floor ratio at 1x/2x/3x BPFO, BPFI, BSF, 2*BSF (no envelope)",
        },
        "accuracy_vs_snr": [],
        "parity": {
            "n_windows": int(len(X_te)),
            "exact_class_matches": exact_class_matches,
            "exact_logit_matches": exact_logit_matches,
            "bit_exact": (exact_class_matches == len(X_te)) and (exact_logit_matches == len(X_te)),
        },
    }
    for snr in sorted(set(float(s) for s in snrs_te)):
        m = snrs_te == snr
        cls_summary["accuracy_vs_snr"].append({
            "snr_db": snr,
            "time_domain": round(float((td_preds[m] == y_te[m]).mean()), 4),
            "raw_fft": round(float((rfft_preds[m] == y_te[m]).mean()), 4),
            "c99_envelope": round(float((c99_preds[m] == y_te[m]).mean()), 4),
        })

    # 2. Q15 FFT accuracy vs float64
    print("Evaluating Q15 FFT accuracy vs float64...")
    fft_acc = eval_q15_fft_accuracy(bridge)

    # 3. 30-day degradation run-to-failure + 30-day healthy control run
    print("Running 30-day degradation run-to-failure & healthy control...")
    deg_run = simulate_30day_run(bridge, seed=4201, faulty=True, rfft_model=rfft_model)
    ctrl_run = simulate_30day_run(bridge, seed=4202, faulty=False, rfft_model=rfft_model)

    # 4. Edge vs Cloud bandwidth at 12.8 kHz
    # Raw streaming: 12,800 samples/s * 2 bytes/sample = 25,600 B/s
    # Edge summary packet: 48 bytes sent once per 10 s (or per analysis cycle, e.g. every 1.0 s = 48 B/s)
    # Using 1 summary packet of 48 bytes per 0.32 s window (150 B/s) or per 1.0 s (48 B/s)
    raw_bps = FS_HZ * 2  # 25,600 B/s
    edge_pkt_bytes = 48  # timestamp, rpm, features, class, confidence, HI, alarm, RUL
    edge_interval_s = 1.0
    edge_bps = edge_pkt_bytes / edge_interval_s  # 48 B/s
    bw_reduction_pct = (1.0 - edge_bps / raw_bps) * 100.0
    edge_vs_cloud = {
        "raw_fs_hz": FS_HZ,
        "raw_bytes_per_sec": raw_bps,
        "raw_mb_per_day": round(raw_bps * 86400 / (1024 * 1024), 2),
        "edge_packet_bytes": edge_pkt_bytes,
        "edge_interval_s": edge_interval_s,
        "edge_bytes_per_sec": edge_bps,
        "edge_mb_per_day": round(edge_bps * 86400 / (1024 * 1024), 3),
        "reduction_pct": round(bw_reduction_pct, 4),
        "compression_ratio": round(raw_bps / edge_bps, 1),
    }

    # 5. Footprint & clock_gettime latency
    print("Measuring footprint and C99 clock_gettime latency...")
    footprint = measure_footprint(bridge)
    latency = bridge.bench_latency(X_te[0], float(rpms_te[0]), n_iters=600)

    # 6. Representative spectra for Figure 1 (Outer-race fault at 1500 RPM vs Healthy at 1500 RPM)
    rng_fig = np.random.default_rng(4242)
    w_outer = generate_window(rng_fig, fault_class=1, rpm=1500.0, load=0.8, snr_db=2.0, severity_g=0.95)
    w_health = generate_window(rng_fig, fault_class=0, rpm=1500.0, load=0.8, snr_db=2.0, severity_g=0.0)
    res_o, raw_spec_o, env_spec_o = bridge.process_window(w_outer, 1500.0, return_spectra=True)
    res_h, raw_spec_h, env_spec_h = bridge.process_window(w_health, 1500.0, return_spectra=True)

    fig1_data = {
        "rpm": 1500.0,
        "outer_waveform_512": w_outer[:512].tolist(),
        "healthy_waveform_512": w_health[:512].tolist(),
        "outer_raw_mag2": raw_spec_o.tolist(),
        "healthy_raw_mag2": raw_spec_h.tolist(),
        "outer_env_mag2": env_spec_o[:256].tolist(),  # 0..800 Hz (df=3.125 Hz)
        "healthy_env_mag2": env_spec_h[:256].tolist(),
        "outer_bpfo_snr": round(res_o.env.bpfo_snr_q8 / 256.0, 2),
        "healthy_bpfo_snr": round(res_h.env.bpfo_snr_q8 / 256.0, 2),
    }

    elapsed_s = time.perf_counter() - t0
    summary = {
        "seed": 42,
        "elapsed_s": round(elapsed_s, 2),
        "classification": cls_summary,
        "q15_fft_accuracy": fft_acc,
        "degradation_30d": deg_run,
        "healthy_control_30d": ctrl_run,
        "edge_vs_cloud": edge_vs_cloud,
        "footprint": footprint,
        "latency": latency,
        "fig1_spectra": fig1_data,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    size_kb = OUT_JSON.stat().st_size / 1024.0
    print(f"Saved {OUT_JSON} ({size_kb:.1f} KB) in {elapsed_s:.2f} s")

    # Print key results summary
    print("\n=== CLASSIFICATION (2400 windows, seed=42) ===")
    for k in ["time_domain_baseline", "raw_fft_baseline", "c99_envelope_classifier"]:
        m = cls_summary[k]
        print(f"  {k:26s}: acc={m['accuracy']*100:.2f}%, macro_f1={m['macro_f1']*100:.2f}%")
    print("  Bit-exact parity:", cls_summary["parity"])
    print("\n=== Q15 FFT ACCURACY ===")
    print(" ", json.dumps(fft_acc))
    print("\n=== 30-DAY DEGRADATION & CONTROL ===")
    print(f"  C99 first watch/warn/crit: Day {deg_run['c99_first_watch_day']} / {deg_run['c99_first_warning_day']} / {deg_run['c99_first_critical_day']} (lead={deg_run['c99_lead_time_days']} d)")
    print(f"  TD  first warn: Day {deg_run['td_first_warning_day']} (lead={deg_run['td_lead_time_days']} d)")
    print(f"  Raw FFT first warn: Day {deg_run['rfft_first_warning_day']} (lead={deg_run['rfft_lead_time_days']} d)")
    print(f"  30d Healthy false alarms -> C99: {ctrl_run['c99_false_alarms']}, TD: {ctrl_run['td_false_alarms']}, RawFFT: {ctrl_run['rfft_false_alarms']}")
    print("  RUL checkpoints:", deg_run["rul_checkpoints"])
    print("  RUL metrics:", deg_run["rul_metrics"])
    print("\n=== FOOTPRINT & LATENCY ===")
    print(f"  Core .text: {footprint['core_text_bytes']} B, .rodata: {footprint['core_rodata_bytes']} B, Static RAM: {footprint['device_static_ram_bytes']} B")
    for k, v in latency.items():
        print(f"  {k:15s}: p50={v['p50_ns']} ns, mean={v['mean_ns']} ns, p99={v['p99_ns']} ns")


if __name__ == "__main__":
    main()
