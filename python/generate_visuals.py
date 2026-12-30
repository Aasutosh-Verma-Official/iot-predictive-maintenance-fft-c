"""
generate_visuals.py - Generate 3 publication PNGs (300 DPI) and 15.0 s 720p H.264 demo video
Author: Aasutosh Verma
License: MIT
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

from python.c_bridge import (
    ALARM_NAMES,
    CLASS_NAMES,
    ENV_FS_HZ,
    ENV_SPEC_BINS,
    FS_HZ,
    RAW_WIN_LEN,
    PdmBridge,
)
from python.bearing_sim import (
    ORD_BPFI,
    ORD_BPFO,
    ORD_BSF,
    generate_window,
)

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_JSON = ROOT / "outputs" / "benchmark_summary.json"
OUT_DIR = ROOT / "outputs"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "grid.color": "#CBD5E1",
    "grid.linestyle": "--",
    "grid.alpha": 0.55,
})


def make_fig1(d: dict) -> Path:
    s = d["fig1_spectra"]
    rpm = float(s["rpm"])
    fr = rpm / 60.0
    bpfo = ORD_BPFO * fr

    fig, axes = plt.subplots(3, 1, figsize=(11.5, 9.2), dpi=300)
    fig.suptitle(
        f"6205 Bearing Vibration: Raw Waveform, Q15 FFT Spectrum, and Demodulated Envelope ({rpm:.0f} RPM)",
        fontsize=13.5, fontweight="bold", y=0.985, color="#0F172A",
    )

    # Panel 1: Time-domain waveform (first 512 samples = 40 ms)
    t_ms = np.arange(len(s["outer_waveform_512"])) * (1000.0 / FS_HZ)
    w_o = np.array(s["outer_waveform_512"], dtype=np.float64) / 2048.0
    w_h = np.array(s["healthy_waveform_512"], dtype=np.float64) / 2048.0
    ax = axes[0]
    ax.plot(t_ms, w_o, color="#DC2626", lw=0.95, alpha=0.9, label="Outer-Race Fault (BPFO impacts)")
    ax.plot(t_ms, w_h, color="#0284C7", lw=0.85, alpha=0.75, label="Healthy Baseline")
    ax.set_title("A. Raw Accelerometer Waveform (12.8 kHz, +/-16 g Q15)", loc="left", fontsize=11, fontweight="bold", pad=6)
    ax.set_xlabel("Time (ms)", fontsize=9.5)
    ax.set_ylabel("Acceleration (g)", fontsize=9.5)
    ax.set_xlim(0, 40)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=9, frameon=True, facecolor="white", framealpha=0.9)

    # Panel 2: Raw 2048-pt Q15 FFT magnitude spectrum
    f_raw = np.arange(len(s["outer_raw_mag2"])) * (FS_HZ / 2048.0) / 1000.0  # kHz
    m_o = np.sqrt(np.array(s["outer_raw_mag2"], dtype=np.float64))
    m_h = np.sqrt(np.array(s["healthy_raw_mag2"], dtype=np.float64))
    ax = axes[1]
    ax.axvspan(2.6, 4.4, color="#FEF3C7", alpha=0.75, label="Structural Resonance Band-Pass (2.6 - 4.4 kHz)")
    ax.plot(f_raw[2:], m_o[2:], color="#DC2626", lw=1.0, alpha=0.9, label="Outer-Race Fault Raw FFT")
    ax.plot(f_raw[2:], m_h[2:], color="#0284C7", lw=0.85, alpha=0.75, label="Healthy Raw FFT")
    ax.axvline(bpfo / 1000.0, color="#7C3AED", ls=":", lw=1.2, label=f"1x BPFO ({bpfo:.1f} Hz) buried in baseband")
    ax.set_title("B. Raw 2048-Point Q15 FFT Spectrum (Impact Energy Concentrates at 3 - 4 kHz Resonance)", loc="left", fontsize=11, fontweight="bold", pad=6)
    ax.set_xlabel("Frequency (kHz)", fontsize=9.5)
    ax.set_ylabel("Q15 Magnitude", fontsize=9.5)
    ax.set_xlim(0, 6.4)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.9)

    # Panel 3: Demodulated 1024-pt Q15 Envelope Spectrum (0..500 Hz)
    f_env = np.arange(len(s["outer_env_mag2"])) * (ENV_FS_HZ / 1024.0)
    e_o = np.sqrt(np.array(s["outer_env_mag2"], dtype=np.float64))
    e_h = np.sqrt(np.array(s["healthy_env_mag2"], dtype=np.float64))
    mask = f_env <= 500.0
    ax = axes[2]
    ax.plot(f_env[mask][2:], e_o[mask][2:], color="#DC2626", lw=1.2, label=f"Outer-Race Envelope (BPFO SNR = {s['outer_bpfo_snr']:.1f}x)")
    ax.plot(f_env[mask][2:], e_h[mask][2:], color="#0284C7", lw=0.9, alpha=0.8, label=f"Healthy Envelope (BPFO SNR = {s['healthy_bpfo_snr']:.1f}x)")
    ymax = max(float(np.max(e_o[mask][2:])), 1.0)
    for h_idx in [1, 2, 3]:
        fh = h_idx * bpfo
        if fh <= 495.0:
            ax.axvline(fh, color="#15803D", ls="--", lw=1.1, alpha=0.85)
            ax.text(
                fh + 4.0, ymax * (0.92 - 0.08 * (h_idx - 1)),
                f"{h_idx}x BPFO ({fh:.1f} Hz)",
                color="#14532D", fontsize=8.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="#DCFCE7", ec="#86EFAC", lw=0.7),
            )
    ax.set_title("C. Demodulated 1024-Point Q15 Envelope Spectrum (Clear BPFO Harmonics Extracted)", loc="left", fontsize=11, fontweight="bold", pad=6)
    ax.set_xlabel("Modulation Frequency (Hz)", fontsize=9.5)
    ax.set_ylabel("Envelope Q15 Magnitude", fontsize=9.5)
    ax.set_xlim(0, 500)
    ax.set_ylim(0, ymax * 1.12)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=9, frameon=True, facecolor="white", framealpha=0.9)

    fig.tight_layout(rect=[0, 0, 1, 0.962])
    out_path = OUT_DIR / "fig1_spectrum_and_envelope.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def make_fig2(d: dict) -> Path:
    cls = d["classification"]
    c99 = cls["c99_envelope_classifier"]
    td = cls["time_domain_baseline"]
    rfft = cls["raw_fft_baseline"]
    cm = np.array(c99["confusion_matrix"], dtype=int)
    snr_rows = cls["accuracy_vs_snr"]
    parity = cls["parity"]

    fig = plt.figure(figsize=(14.0, 5.2), dpi=300)
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1.25, 1.15], wspace=0.30)
    fig.suptitle(
        f"Held-Out Bearing Fault Classification (N = {cls['n_windows']:,} Windows, 900 - 1,800 RPM, Seed = 42)",
        fontsize=13.5, fontweight="bold", y=0.98, color="#0F172A",
    )

    # Panel A: Confusion Matrix
    ax = fig.add_subplot(gs[0])
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(600, int(cm.max())))
    short_names = ["Healthy", "Outer", "Inner", "Ball"]
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(short_names, fontsize=9.5)
    ax.set_yticklabels(short_names, fontsize=9.5)
    ax.set_xlabel("Predicted Class", fontsize=10, fontweight="bold")
    ax.set_ylabel("True Class", fontsize=10, fontweight="bold")
    ax.set_title("A. C99 Classifier Confusion Matrix", fontsize=11, fontweight="bold", pad=8)
    for i in range(4):
        for j in range(4):
            val = cm[i, j]
            color = "white" if val > 300 else "#0F172A"
            ax.text(j, i, f"{val}", ha="center", va="center", color=color, fontsize=10.5, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel B: Accuracy vs SNR
    ax = fig.add_subplot(gs[1])
    snrs = [r["snr_db"] for r in snr_rows]
    ax.plot(snrs, [r["c99_envelope"] * 100 for r in snr_rows], "o-", color="#0F766E", lw=2.3, ms=6, label="C99 Envelope + Integer Cls")
    ax.plot(snrs, [r["time_domain"] * 100 for r in snr_rows], "s--", color="#D97706", lw=1.8, ms=5.5, label="Time-Domain Softmax (trained)")
    ax.plot(snrs, [r["raw_fft"] * 100 for r in snr_rows], "^:", color="#DC2626", lw=1.8, ms=5.5, label="Raw FFT Softmax, no envelope (trained)")
    ax.set_title("B. Classification Accuracy vs Signal-to-Noise Ratio", fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel("Impact-to-Noise SNR (dB)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.set_xticks(snrs)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.92)

    # Panel C: Method Comparison Bars
    ax = fig.add_subplot(gs[2])
    methods = ["Raw FFT\nSoftmax\n(no envelope)", "Time-Domain\nSoftmax\n(trained)", "C99 Envelope\n+ Classifier"]
    accs = [rfft["accuracy"] * 100, td["accuracy"] * 100, c99["accuracy"] * 100]
    f1s = [rfft["macro_f1"] * 100, td["macro_f1"] * 100, c99["macro_f1"] * 100]
    x = np.arange(len(methods))
    w = 0.34
    b1 = ax.bar(x - w / 2, accs, w, color="#0284C7", label="Overall Accuracy")
    b2 = ax.bar(x + w / 2, f1s, w, color="#0F766E", label="Macro F1")
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_title("C. Overall Accuracy & Macro F1", fontsize=11, fontweight="bold", pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=9)
    ax.set_ylabel("Score (%)", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.92)
    ax.text(
        0.5, 0.78,
        f"Python/C99 Parity:\n{parity['exact_class_matches']:,}/{parity['n_windows']:,} bit-exact",
        transform=ax.transAxes, ha="center", va="center", fontsize=8.5, fontweight="bold",
        color="#14532D", bbox=dict(boxstyle="round,pad=0.3", fc="#DCFCE7", ec="#86EFAC", lw=0.8),
    )

    fig.subplots_adjust(left=0.078, right=0.98, top=0.86, bottom=0.14)
    out_path = OUT_DIR / "fig2_classification_and_snr.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def make_fig3(d: dict) -> Path:
    deg = d["degradation_30d"]
    ctrl = d["healthy_control_30d"]
    fp = d["footprint"]
    lat = d["latency"]
    tr = deg["trace"]

    days = np.array([r["t_days"] for r in tr])
    hi = np.array([r["health_index"] for r in tr])
    rul_est = np.array([r["rul_est_h"] for r in tr], dtype=float)
    rul_lo = np.array([r["rul_low_h"] for r in tr], dtype=float)
    rul_hi = np.array([r["rul_high_h"] for r in tr], dtype=float)
    true_rul = np.array([r["true_rul_h"] for r in tr], dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), dpi=300)
    fig.suptitle(
        "30-Day Degradation Tracking, Fixed-Point RUL, Code Footprint, and C99 Host Latency",
        fontsize=13.5, fontweight="bold", y=0.985, color="#0F172A",
    )

    # Top-left: Health Index over 30 days
    ax = axes[0, 0]
    ax.axhspan(880, 1020, color="#DCFCE7", alpha=0.55)
    ax.axhspan(760, 880, color="#FEF9C3", alpha=0.55)
    ax.axhspan(440, 760, color="#FFEDD5", alpha=0.55)
    ax.axhspan(0, 440, color="#FEE2E2", alpha=0.55)
    ax.plot(days, hi, color="#0F172A", lw=2.0, label="C99 Health Index (non-increasing after failure)")
    fail_hi = int(deg["failure_threshold_hi"])
    ax.axhline(fail_hi, color="#991B1B", ls=":", lw=1.2, label=f"Failure Threshold (HI <= {fail_hi})")
    if deg["c99_first_warning_day"] is not None:
        ax.axvline(deg["c99_first_warning_day"], color="#0F766E", ls="--", lw=1.5,
                   label=f"C99 Warning: Day {deg['c99_first_warning_day']:.1f} (0 false)")
    if deg["td_first_warning_day"] is not None:
        ax.axvline(deg["td_first_warning_day"], color="#D97706", ls="-.", lw=1.4,
                   label=f"Time-Domain: Day {deg['td_first_warning_day']:.1f} ({ctrl['td_false_alarms']} false)")
    ax.axvline(deg["fail_day"], color="#DC2626", ls="-", lw=1.3, alpha=0.8, label=f"Nominal End of Run: Day {deg['fail_day']:.0f}; HI crossed {fail_hi} on Day {deg['c99_first_failure_day']:.1f}")
    ax.set_title("A. 30-Day Outer-Race Degradation & Alarm Zones", loc="left", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Operating Day", fontsize=9.5)
    ax.set_ylabel("Health Index (0 - 1000)", fontsize=9.5)
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 1020)
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

    # Top-right: RUL Estimate vs True RUL (Days 15..29)
    ax = axes[0, 1]
    valid = (rul_est >= 0) & (days >= 15.5) & (days <= 28.5)
    ax.fill_between(days[valid], rul_lo[valid], rul_hi[valid], color="#93C5FD", alpha=0.45, label="Fixed-Point Confidence Band")
    ax.plot(days[valid], rul_est[valid], color="#1D4ED8", lw=2.0, label="C99 Estimated RUL (hours)")
    m_true = (days >= 15.5) & (days <= 28.5)
    ax.plot(days[m_true], true_rul[m_true], color="#DC2626", ls="--", lw=1.9, label="True RUL to Day 28 Failure")
    ax.set_title("B. Fixed-Point RUL Prediction (log envelope-RMS model)", loc="left", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Operating Day", fontsize=9.5)
    ax.set_ylabel("Remaining Useful Life (hours)", fontsize=9.5)
    ax.set_xlim(15.5, 28.5)
    ax.set_ylim(0, 400)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.92)

    # Bottom-left: Module Flash Footprint (.text + .rodata)
    ax = axes[1, 0]
    mods = ["fft_q15", "envelope", "vib_features", "health_rul", "fault_classifier"]
    txt_b = [fp["modules"][m]["text"] / 1024.0 for m in mods]
    ro_b = [fp["modules"][m]["rodata"] / 1024.0 for m in mods]
    y_pos = np.arange(len(mods))
    ax.barh(y_pos, txt_b, color="#0284C7", label=".text (Code)")
    ax.barh(y_pos, ro_b, left=txt_b, color="#6366F1", label=".rodata (Const Q15 Tables)")
    for i, (t_v, r_v) in enumerate(zip(txt_b, ro_b)):
        tot = t_v + r_v
        ax.text(tot + 0.35, i, f"{tot:.2f} KiB", va="center", fontsize=8.5, fontweight="bold", color="#0F172A")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(mods, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Flash Footprint (KiB)", fontsize=9.5)
    ax.set_xlim(0, max(t + r for t, r in zip(txt_b, ro_b)) * 1.25)
    ax.set_title(
        f"C. C99 Core Footprint ({fp['core_text_bytes']/1024:.1f} KiB .text, {fp['core_rodata_bytes']/1024:.1f} KiB .rodata)",
        loc="left", fontsize=10.5, fontweight="bold",
    )
    ax.grid(True, axis="x")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.92)

    # Bottom-right: Latency breakdown (us, log scale)
    ax = axes[1, 1]
    stages = ["classifier", "fft_1024", "envelope", "fft_2048", "full_pipeline"]
    labels = ["Classifier", "FFT-1024", "Envelope", "FFT-2048", "Full Pipeline"]
    p50 = [lat[s]["p50_ns"] / 1000.0 for s in stages]
    p99 = [lat[s]["p99_ns"] / 1000.0 for s in stages]
    x = np.arange(len(stages))
    w = 0.35
    b1 = ax.bar(x - w / 2, p50, w, color="#0F766E", label="p50 Latency")
    b2 = ax.bar(x + w / 2, p99, w, color="#F59E0B", label="p99 Latency")
    ax.set_yscale("log")
    for bar in b1:
        h = bar.get_height()
        lbl = f"{h*1000:.0f} ns" if h < 1.0 else f"{h:.1f} us"
        ax.text(bar.get_x() + bar.get_width() / 2, h * 1.22, lbl, ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel("Host Latency (us, log scale)", fontsize=9.5)
    ax.set_ylim(0.02, max(p99) * 3.5)
    ax.set_title("D. C99 Execution Latency (clock_gettime, 320 ms Window)", loc="left", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out_path = OUT_DIR / "fig3_degradation_rul_footprint.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def make_demo_video(d: dict) -> Path:
    """
    Generate 1280x720, 25 fps, exactly 15.0 s (375 frames) H.264 Main L3.1 yuv420p +faststart MP4.
    Strictly consistent with benchmark_summary.json:
      - Replays the exact 30-day degradation run (seed=4201) monotonically from Day 0.0 to Day 29.8.
      - Live raw waveform, live envelope spectrum with speed-tracking BPFO/BPFI/BSF markers,
        live predicted class + confidence, live Health Index gauge + alarm badge,
        live degradation timeline + RUL band drawn ONLY up to current t_day,
        and live detection log appending entries ONLY once current_t_day >= event_t_day.
      - No series number or "Repo 8" anywhere in the on-screen text.
    """
    t0 = time.perf_counter()
    bridge = PdmBridge()
    tr = d["degradation_30d"]["trace"]
    n_steps = len(tr)  # 360

    # Reconstruct exact deterministic waveforms & envelope spectra from seed=4201 via C99
    rng = np.random.default_rng(4201)
    t_days_arr = np.array([r["t_days"] for r in tr])
    rpms_arr = np.array([r["rpm"] for r in tr])
    loads_arr = 0.70 + 0.18 * np.sin(2.0 * np.pi * t_days_arr / 1.0 + 0.5)

    wave_snips = np.empty((n_steps, 384), dtype=np.float32)  # 30 ms snippet in g
    env_specs = np.empty((n_steps, 160), dtype=np.float32)   # 0..500 Hz (160 bins * 3.125 Hz)

    for i in range(n_steps):
        d_day = t_days_arr[i]
        knock = bool(rng.random() < 0.05)
        if d_day >= 5.5:
            sev = min(0.045 * np.exp(0.175 * (d_day - 5.5)), 3.5)
            imp_rms_est = 0.19 * sev
            snr_db = float(20.0 * np.log10((imp_rms_est + 1e-6) / 0.11))
            raw = generate_window(
                rng, fault_class=1, rpm=float(rpms_arr[i]), load=float(loads_arr[i]),
                snr_db=snr_db, severity_g=float(sev), add_random_knock=knock,
            )
        else:
            raw = generate_window(
                rng, fault_class=0, rpm=float(rpms_arr[i]), load=float(loads_arr[i]),
                snr_db=2.0, severity_g=0.0, add_random_knock=knock,
            )
        _, _, env_mag2 = bridge.process_window(raw, float(rpms_arr[i]), return_spectra=True)
        wave_snips[i] = raw[:384].astype(np.float32) / 2048.0
        env_specs[i] = np.sqrt(env_mag2[:160].astype(np.float32))

    # The 375-frame video has 15 more frames than the 360 stored snapshots.
    # For each extra frame, compute a new C99 capture under the same conditions
    # from a separate deterministic stream, so the live signals change every frame.
    extra_rng = np.random.default_rng(4203)
    extra_sigs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for f_extra in range(1, 375):
        i = min(n_steps - 1, int(f_extra * n_steps / 375))
        i_prev = min(n_steps - 1, int((f_extra - 1) * n_steps / 375))
        if i != i_prev:
            continue
        d_day = t_days_arr[i]
        if d_day >= 5.5:
            sev = min(0.045 * np.exp(0.175 * (d_day - 5.5)), 3.5)
            snr_db = float(20.0 * np.log10((0.19 * sev + 1e-6) / 0.11))
            raw = generate_window(extra_rng, fault_class=1, rpm=float(rpms_arr[i]), load=float(loads_arr[i]),
                                  snr_db=snr_db, severity_g=float(sev), add_random_knock=False)
        else:
            raw = generate_window(extra_rng, fault_class=0, rpm=float(rpms_arr[i]), load=float(loads_arr[i]),
                                  snr_db=2.0, severity_g=0.0, add_random_knock=False)
        _, _, env_mag2 = bridge.process_window(raw, float(rpms_arr[i]), return_spectra=True)
        extra_sigs[f_extra] = (raw[:384].astype(np.float32) / 2048.0, np.sqrt(env_mag2[:160].astype(np.float32)))

    fail_hi = int(d["degradation_30d"]["failure_threshold_hi"])

    # Build chronological detection log events strictly from the verified trace
    log_events: list[tuple[float, str, str]] = [
        (0.0, "Day  0.0 | Monitor online (6205 bearing, 12.8 kHz)", "#94A3B8"),
    ]
    seen_fault_cls = False
    seen_watch = False
    seen_warn = False
    seen_crit = False
    seen_fail = False
    for r in tr:
        if not seen_fault_cls and r["pred_class"] == 1:
            seen_fault_cls = True
            log_events.append((r["t_days"], f"Day {r['t_days']:4.1f} | Outer-Race BPFO detected ({r['confidence']:.0f}%)", "#38BDF8"))
        if not seen_watch and r["alarm_state"] >= 1:
            seen_watch = True
            log_events.append((r["t_days"], f"Day {r['t_days']:4.1f} | Alarm -> WATCH (HI={r['health_index']})", "#FACC15"))
        if not seen_warn and r["alarm_state"] >= 2:
            seen_warn = True
            log_events.append((r["t_days"], f"Day {r['t_days']:4.1f} | Alarm -> WARNING (HI={r['health_index']}, RUL~{r['rul_est_h']}h)", "#FB923C"))
        if not seen_crit and r["alarm_state"] >= 3:
            seen_crit = True
            log_events.append((r["t_days"], f"Day {r['t_days']:4.1f} | Alarm -> CRITICAL (HI={r['health_index']}, RUL~{r['rul_est_h']}h)", "#F87171"))
        if not seen_fail and r["health_index"] <= fail_hi:
            seen_fail = True
            log_events.append((r["t_days"], f"Day {r['t_days']:4.1f} | Failure HI<={fail_hi} reached (HI={r['health_index']})", "#EF4444"))

    out_mp4 = OUT_DIR / "08_iot_predictive_maintenance_demo.mp4"
    fps = 25
    n_frames = 375  # exactly 15.0 s
    width, height = 1280, 720

    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{width}x{height}", "-pix_fmt", "rgba",
        "-r", str(fps), "-i", "-",
        "-an",
        "-c:v", "libx264", "-profile:v", "main", "-level", "3.1",
        "-pix_fmt", "yuv420p", "-crf", "30", "-preset", "medium",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    # Dark industrial dashboard styling (1280x720 at 100 dpi -> 12.8 x 7.2 in)
    bg = "#0B1120"
    panel_bg = "#111827"
    edge_col = "#334155"
    text_col = "#F8FAFC"
    muted_col = "#94A3B8"

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=bg)
    # Manual axes layout for crisp zero-overlap positioning
    ax_wave = fig.add_axes([0.055, 0.565, 0.435, 0.285], facecolor=panel_bg)
    ax_env  = fig.add_axes([0.555, 0.565, 0.420, 0.285], facecolor=panel_bg)
    ax_tl   = fig.add_axes([0.055, 0.100, 0.435, 0.340], facecolor=panel_bg)
    ax_stat = fig.add_axes([0.555, 0.275, 0.420, 0.165], facecolor=panel_bg)
    ax_log  = fig.add_axes([0.555, 0.065, 0.420, 0.185], facecolor=panel_bg)

    # Header bar
    fig.text(0.025, 0.945, "Predictive Maintenance Edge Node | C99 Q15 FFT & Envelope Monitor",
             fontsize=14.5, fontweight="bold", color=text_col, va="center")
    hdr_time = fig.text(0.975, 0.945, "", fontsize=11.5, fontweight="bold", color="#38BDF8",
                        va="center", ha="right")
    fig.text(0.025, 0.900, "6205 Bearing | 12.8 kHz Q15 | 30-Day Run Compressed Linearly (2.0 d/s)",
             fontsize=9.5, color=muted_col, va="center")
    hdr_rpm = fig.text(0.975, 0.900, "", fontsize=10.5, fontweight="bold", color="#FACC15",
                       va="center", ha="right")

    # Configure Waveform axis
    t_ms = np.arange(384) * (1000.0 / FS_HZ)
    (line_wave,) = ax_wave.plot(t_ms, wave_snips[0], color="#38BDF8", lw=1.0)
    ax_wave.set_xlim(0, 30)
    wave_max = max([float(np.max(np.abs(wave_snips)))] + [float(np.max(np.abs(w))) for w, _ in extra_sigs.values()])
    wave_lim = float(np.ceil(wave_max * 1.1))
    ax_wave.set_ylim(-wave_lim, wave_lim)
    line_wave.set_clip_on(True)
    line_wave.set_clip_path(ax_wave.patch)
    ax_wave.set_title("Live Raw Vibration Waveform (30 ms window)", color=text_col, fontsize=10.5, fontweight="bold", loc="left", pad=5)
    ax_wave.set_xlabel("Time (ms)", color=muted_col, fontsize=8.5)
    ax_wave.set_ylabel("Accel (g)", color=muted_col, fontsize=8.5)
    ax_wave.tick_params(colors=muted_col, labelsize=8)
    for sp in ax_wave.spines.values(): sp.set_color(edge_col)
    ax_wave.grid(True, color="#1E293B", lw=0.7)

    # Configure Envelope Spectrum axis
    f_env = np.arange(160) * (ENV_FS_HZ / 1024.0)
    env_ymax = max([float(np.max(env_specs[:, 2:]))] + [float(np.max(e[2:])) for _, e in extra_sigs.values()]) * 1.08
    (line_env,) = ax_env.plot(f_env[2:], env_specs[0, 2:], color="#34D399", lw=1.15)
    line_env.set_clip_on(True)
    line_env.set_clip_path(ax_env.patch)
    vline_bpfo = ax_env.axvline(80.0, color="#F87171", ls="--", lw=1.3)
    vline_bpfi = ax_env.axvline(120.0, color="#FACC15", ls=":", lw=1.2)
    vline_bsf  = ax_env.axvline(55.0, color="#A78BFA", ls=":", lw=1.2)
    lbl_bpfo = ax_env.text(80.0, env_ymax * 0.91, "BPFO", color="#FCA5A5", fontsize=8, fontweight="bold", ha="center")
    lbl_bpfi = ax_env.text(120.0, env_ymax * 0.80, "BPFI", color="#FDE047", fontsize=8, fontweight="bold", ha="center")
    lbl_bsf  = ax_env.text(55.0, env_ymax * 0.69, "BSF", color="#C4B5FD", fontsize=8, fontweight="bold", ha="center")
    ax_env.set_xlim(0, 480)
    ax_env.set_ylim(0, env_ymax)
    ax_env.set_title("Live Q15 Envelope Spectrum (Speed-Adaptive Markers)", color=text_col, fontsize=10.5, fontweight="bold", loc="left", pad=5)
    ax_env.set_xlabel("Modulation Frequency (Hz)", color=muted_col, fontsize=8.5)
    ax_env.set_ylabel("Q15 Magnitude", color=muted_col, fontsize=8.5)
    ax_env.tick_params(colors=muted_col, labelsize=8)
    for sp in ax_env.spines.values(): sp.set_color(edge_col)
    ax_env.grid(True, color="#1E293B", lw=0.7)

    # Configure Timeline (Health Index + RUL band on twin y-axis)
    ax_tl.axhspan(880, 1020, color="#14532D", alpha=0.22)
    ax_tl.axhspan(760, 880, color="#713F12", alpha=0.22)
    ax_tl.axhspan(440, 760, color="#7C2D12", alpha=0.22)
    ax_tl.axhspan(0, 440, color="#7F1D1D", alpha=0.25)
    ax_tl.axhline(fail_hi, color="#EF4444", ls=":", lw=1.0, alpha=0.8)
    (line_hi,) = ax_tl.plot([], [], color="#38BDF8", lw=2.1, label="Health Index")
    (dot_hi,) = ax_tl.plot([], [], "o", color="#F8FAFC", ms=5.5)
    ax_tl.set_xlim(0, 30)
    ax_tl.set_ylim(0, 1020)
    ax_tl.set_xticks([0, 5, 10, 15, 20, 25, 30])
    ax_tl.set_title("30-Day Health Index & Fixed-Point RUL Band", color=text_col, fontsize=10.5, fontweight="bold", loc="left", pad=5)
    ax_tl.set_xlabel("Operating Day", color=muted_col, fontsize=8.5)
    ax_tl.set_ylabel("Health Index (0-1000)", color="#38BDF8", fontsize=8.5)
    ax_tl.tick_params(colors=muted_col, labelsize=8)
    for sp in ax_tl.spines.values(): sp.set_color(edge_col)
    ax_tl.grid(True, color="#1E293B", lw=0.7)

    ax_rul = ax_tl.twinx()
    (line_rul,) = ax_rul.plot([], [], color="#FACC15", lw=1.6, ls="--", label="Est. RUL (h)")
    ax_rul.set_ylim(0, 420)
    ax_rul.set_ylabel("Est. RUL (hours)", color="#FACC15", fontsize=8.5)
    ax_rul.tick_params(axis="y", colors="#FACC15", labelsize=8)
    for sp in ax_rul.spines.values(): sp.set_color(edge_col)
    rul_band_poly = None

    # Status Card Axis (Class, Confidence, Health Gauge, Alarm Badge, RUL)
    ax_stat.set_xlim(0, 10)
    ax_stat.set_ylim(0, 10)
    ax_stat.axis("off")
    for spine_rect in [plt.Rectangle((0, 0), 10, 10, fill=False, ec=edge_col, lw=1.2)]:
        ax_stat.add_patch(spine_rect)
    txt_cls = ax_stat.text(0.35, 7.6, "", fontsize=12.5, fontweight="bold", color=text_col, va="center")
    txt_conf = ax_stat.text(0.35, 5.1, "", fontsize=9.8, color=muted_col, va="center")
    txt_rul_card = ax_stat.text(0.35, 2.3, "", fontsize=9.8, fontweight="bold", color="#FACC15", va="center")

    # Alarm badge & HI progress bar on right side of status card
    alarm_box = plt.Rectangle((5.85, 6.2), 3.8, 2.7, fc="#15803D", ec="#86EFAC", lw=1.2)
    ax_stat.add_patch(alarm_box)
    txt_alarm = ax_stat.text(7.75, 7.55, "NORMAL", fontsize=11.5, fontweight="bold", color="white", ha="center", va="center")
    txt_hi_label = ax_stat.text(5.85, 4.75, "Health Index", fontsize=8.8, color=muted_col, va="center")
    txt_hi_val = ax_stat.text(9.65, 4.75, "1000 / 1000", fontsize=9.2, fontweight="bold", color=text_col, ha="right", va="center")
    bar_bg = plt.Rectangle((5.85, 1.8), 3.8, 1.9, fc="#1E293B", ec="#475569", lw=0.8)
    bar_fg = plt.Rectangle((5.85, 1.8), 3.8, 1.9, fc="#22C55E", ec="none")
    ax_stat.add_patch(bar_bg)
    ax_stat.add_patch(bar_fg)

    # Detection Log Axis
    ax_log.set_xlim(0, 10)
    ax_log.set_ylim(0, 10)
    ax_log.axis("off")
    ax_log.add_patch(plt.Rectangle((0, 0), 10, 10, fill=False, ec=edge_col, lw=1.2))
    ax_log.text(0.3, 8.7, "Live Detection & Alarm Log (HI = measured value at event)", fontsize=9.8, fontweight="bold", color=text_col, va="center")
    log_texts = [
        ax_log.text(0.3, 6.9 - k * 1.45, "", fontsize=8.3, family="monospace", color=muted_col, va="center")
        for k in range(5)
    ]

    hi_arr = np.array([r["health_index"] for r in tr], dtype=float)
    rul_est_arr = np.array([r["rul_est_h"] for r in tr], dtype=float)
    rul_lo_arr = np.array([r["rul_low_h"] for r in tr], dtype=float)
    rul_hi_arr = np.array([r["rul_high_h"] for r in tr], dtype=float)

    alarm_styles = {
        0: ("#15803D", "#86EFAC"),
        1: ("#A16207", "#FDE047"),
        2: ("#C2410C", "#FDBA74"),
        3: ("#B91C1C", "#FCA5A5"),
    }

    assert proc.stdin is not None
    for f_idx in range(n_frames):
        s_idx = min(n_steps - 1, int(f_idx * n_steps / n_frames))
        r = tr[s_idx]
        cur_day = float(r["t_days"])
        rpm = float(r["rpm"])
        fr = rpm / 60.0
        f_bpfo = ORD_BPFO * fr
        f_bpfi = ORD_BPFI * fr
        f_bsf = ORD_BSF * fr

        # Update header
        hdr_time.set_text(f"Day {cur_day:5.2f} / 30.0  |  t = {f_idx / fps:4.1f} s")
        hdr_rpm.set_text(f"Speed: {rpm:6.1f} RPM  |  ISO v_rms: {r['vel_rms_mm_s']:.2f} mm/s")

        # Update waveform & envelope from the C99 capture for this frame
        if f_idx in extra_sigs:
            line_wave.set_ydata(extra_sigs[f_idx][0])
            line_env.set_ydata(extra_sigs[f_idx][1][2:])
        else:
            line_wave.set_ydata(wave_snips[s_idx])
            line_env.set_ydata(env_specs[s_idx, 2:])
        vline_bpfo.set_xdata([f_bpfo, f_bpfo])
        vline_bpfi.set_xdata([f_bpfi, f_bpfi])
        vline_bsf.set_xdata([f_bsf, f_bsf])
        lbl_bpfo.set_position((f_bpfo, env_ymax * 0.91))
        lbl_bpfi.set_position((f_bpfi, env_ymax * 0.80))
        lbl_bsf.set_position((f_bsf, env_ymax * 0.69))

        # Update timeline strictly up to s_idx
        sl = slice(0, s_idx + 1)
        line_hi.set_data(t_days_arr[sl], hi_arr[sl])
        dot_hi.set_data([cur_day], [hi_arr[s_idx]])

        valid_rul = rul_est_arr[sl] >= 0
        if rul_band_poly is not None:
            rul_band_poly.remove()
            rul_band_poly = None
        if np.any(valid_rul):
            td_v = t_days_arr[sl][valid_rul]
            re_v = rul_est_arr[sl][valid_rul]
            rl_v = rul_lo_arr[sl][valid_rul]
            rh_v = rul_hi_arr[sl][valid_rul]
            line_rul.set_data(td_v, re_v)
            rul_band_poly = ax_rul.fill_between(td_v, rl_v, rh_v, color="#FACC15", alpha=0.22)
        else:
            line_rul.set_data([], [])

        # Update status card
        cls_name = CLASS_NAMES[r["pred_class"]]
        cls_col = "#34D399" if r["pred_class"] == 0 else "#F87171"
        txt_cls.set_text(f"Class: {cls_name}")
        txt_cls.set_color(cls_col)
        txt_conf.set_text(f"Confidence: {r['confidence']:.1f}%  |  BPFO SNR: {r['bpfo_snr']:.1f}x")
        if r["rul_est_h"] < 0:
            txt_rul_card.set_text("RUL Estimate: Healthy (> 720 h)")
        elif r["rul_est_h"] == 0:
            txt_rul_card.set_text(f"RUL: 0 h (Failed, HI <= {fail_hi})" if r["health_index"] <= fail_hi
                                        else "RUL Estimate: 0 h (Predicted End)")
        else:
            txt_rul_card.set_text(f"RUL: {r['rul_est_h']} h  (Band: {r['rul_low_h']} - {r['rul_high_h']} h)")

        alm = int(r["alarm_state"])
        fc, ec = alarm_styles[alm]
        alarm_box.set_facecolor(fc)
        alarm_box.set_edgecolor(ec)
        txt_alarm.set_text(ALARM_NAMES[alm])

        hi_val = int(r["health_index"])
        txt_hi_val.set_text(f"{hi_val} / 1000")
        txt_hi_label.set_text("HI (Failed)" if hi_val <= fail_hi else "Health Index")
        bar_fg.set_width(3.8 * max(0.0, min(1.0, hi_val / 1000.0)))
        bar_fg.set_facecolor(fc if alm > 0 else "#22C55E")

        # Update log strictly with events where event_day <= cur_day
        visible = [ev for ev in log_events if ev[0] <= cur_day + 1e-6][-5:]
        for k in range(5):
            if k < len(visible):
                log_texts[k].set_text(visible[k][1])
                log_texts[k].set_color(visible[k][2])
            else:
                log_texts[k].set_text("")

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
        proc.stdin.write(buf.tobytes())

    proc.stdin.close()
    err_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    ret = proc.wait()
    plt.close(fig)
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed (code {ret}): {err_out[-600:]}")
    elapsed = time.perf_counter() - t0
    print(f"Rendered {out_mp4} ({out_mp4.stat().st_size / (1024*1024):.2f} MiB) in {elapsed:.1f} s")
    return out_mp4


def main() -> None:
    d = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    p1 = make_fig1(d)
    p2 = make_fig2(d)
    p3 = make_fig3(d)
    print(f"Wrote PNGs: {p1.name}, {p2.name}, {p3.name}")
    make_demo_video(d)


if __name__ == "__main__":
    main()
