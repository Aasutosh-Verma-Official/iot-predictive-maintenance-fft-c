"""
test_pdm.py - Comprehensive pytest suite for iot-predictive-maintenance-fft-c (>= 25 tests)
Author: Aasutosh Verma
License: MIT
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from python.c_bridge import (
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
    ORD_FTF,
    fault_freqs_hz,
    generate_dataset,
    generate_window,
)
from python.run_benchmark import parse_exported_weights

ROOT = Path(__file__).resolve().parent.parent
LIB_PATH = ROOT / "c_core" / "libpdm_fft.so"
TEST_BIN = ROOT / "c_core" / "test_c_core"
SUMMARY_JSON = ROOT / "outputs" / "benchmark_summary.json"


@pytest.fixture(scope="module")
def bridge() -> PdmBridge:
    return PdmBridge(LIB_PATH)


def test_01_native_c99_suite_passes():
    res = subprocess.run([str(TEST_BIN)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    assert "0 failed" in res.stdout


def test_02_zero_heap_symbols_in_shared_library():
    out = subprocess.check_output(["nm", "-u", str(LIB_PATH)], text=True)
    for sym in ["malloc", "calloc", "realloc", "free"]:
        assert f" {sym}" not in out and f"\t{sym}" not in out


def test_03_libc_only_dependency():
    out = subprocess.check_output(["ldd", str(LIB_PATH)], text=True)
    assert "libm.so" not in out
    assert "libc.so" in out


def test_04_q15_fft_1024_matches_float64(bridge: PdmBridge):
    idx = np.arange(FFT_1024, dtype=np.float64)
    x = np.round(14000 * np.cos(2 * np.pi * 17 * idx / FFT_1024) + 7000 * np.sin(2 * np.pi * 91 * idx / FFT_1024)).astype(np.int16)
    re_q, im_q = bridge.fft_1024(x, apply_hann=False)
    c_q = (re_q.astype(np.float64) + 1j * im_q.astype(np.float64)) * FFT_1024
    c_ref = np.fft.fft(x.astype(np.float64))
    snr = 10 * np.log10(np.sum(np.abs(c_ref) ** 2) / (np.sum(np.abs(c_q - c_ref) ** 2) + 1e-12))
    assert snr > 48.0


def test_05_q15_fft_2048_matches_float64(bridge: PdmBridge):
    idx = np.arange(FFT_2048, dtype=np.float64)
    x = np.round(14000 * np.cos(2 * np.pi * 33 * idx / FFT_2048) + 6000 * np.cos(2 * np.pi * 180 * idx / FFT_2048)).astype(np.int16)
    re_q, im_q = bridge.fft_2048(x, apply_hann=False)
    c_q = (re_q.astype(np.float64) + 1j * im_q.astype(np.float64)) * FFT_2048
    c_ref = np.fft.fft(x.astype(np.float64))
    snr = 10 * np.log10(np.sum(np.abs(c_ref) ** 2) / (np.sum(np.abs(c_q - c_ref) ** 2) + 1e-12))
    assert snr > 42.0


def test_06_q15_fft_dc_bin_exact(bridge: PdmBridge):
    x = np.full(FFT_1024, 12000, dtype=np.int16)
    re_q, im_q = bridge.fft_1024(x, apply_hann=False)
    assert abs(int(re_q[0]) - 12000) <= 5
    assert int(np.max(np.abs(re_q[1:512]))) <= 4
    assert int(np.max(np.abs(im_q[:512]))) <= 4


def test_07_q15_fft_hann_reduces_sidelobes(bridge: PdmBridge):
    idx = np.arange(FFT_1024, dtype=np.float64)
    # Non-integer bin 25.5 causes spectral leakage without Hann window
    x = np.round(20000 * np.cos(2 * np.pi * 25.5 * idx / FFT_1024)).astype(np.int16)
    re_no, im_no = bridge.fft_1024(x, apply_hann=False)
    re_ha, im_ha = bridge.fft_1024(x, apply_hann=True)
    far_no = float(np.mean(re_no[80:200].astype(float) ** 2 + im_no[80:200].astype(float) ** 2))
    far_ha = float(np.mean(re_ha[80:200].astype(float) ** 2 + im_ha[80:200].astype(float) ** 2))
    assert far_ha < far_no * 0.1


def test_08_6205_bearing_geometry_orders():
    assert pytest.approx(ORD_FTF, rel=1e-3) == 0.3983
    assert pytest.approx(ORD_BSF, rel=1e-3) == 2.3574
    assert pytest.approx(ORD_BPFO, rel=1e-3) == 3.5851
    assert pytest.approx(ORD_BPFI, rel=1e-3) == 5.4149
    f = fault_freqs_hz(1800.0)
    assert pytest.approx(f["fr"], rel=1e-6) == 30.0
    assert pytest.approx(f["BPFO"], rel=1e-3) == 107.55


def test_09_time_domain_dc_zero_rms(bridge: PdmBridge):
    raw = np.full(RAW_WIN_LEN, -500, dtype=np.int16)
    res, _, _ = bridge.process_window(raw, 1500.0)
    assert res.vib.mean_lsb == -500
    assert res.vib.rms_q4 == 0
    assert res.vib.vel_rms_um_s == 0
    assert res.vib.iso_zone == 0


def test_10_time_domain_gaussian_kurtosis(bridge: PdmBridge):
    rng = np.random.default_rng(7)
    raw = np.round(rng.normal(0, 800, size=RAW_WIN_LEN)).astype(np.int16)
    res, _, _ = bridge.process_window(raw, 1500.0)
    kurt = res.vib.kurtosis_q8 / 256.0
    assert 2.6 <= kurt <= 3.4


def test_11_time_domain_iso_zone_a_and_d(bridge: PdmBridge):
    t = np.arange(RAW_WIN_LEN) / FS_HZ
    low = np.round(0.025 * 2048 * np.sin(2 * np.pi * 30.0 * t)).astype(np.int16)
    high = np.round(0.25 * 2048 * np.sin(2 * np.pi * 30.0 * t)).astype(np.int16)
    r_lo, _, _ = bridge.process_window(low, 1800.0)
    r_hi, _, _ = bridge.process_window(high, 1800.0)
    assert r_lo.vib.iso_zone == 0  # Zone A (< 1.4 mm/s)
    assert r_hi.vib.iso_zone == 3  # Zone D (>= 4.5 mm/s)
    assert r_hi.vib.vel_rms_um_s > r_lo.vib.vel_rms_um_s * 5


def test_12_envelope_returns_expected_shapes(bridge: PdmBridge):
    rng = np.random.default_rng(11)
    w = generate_window(rng, 1, 1500.0, snr_db=3.0)
    res, raw_spec, env_spec = bridge.process_window(w, 1500.0, return_spectra=True)
    assert raw_spec is not None and raw_spec.shape == (RAW_SPEC_BINS,)
    assert env_spec is not None and env_spec.shape == (ENV_SPEC_BINS,)
    assert res.env.bpfo_snr_q8 > 0


def test_13_speed_adaptive_bins_scale_linearly_with_rpm(bridge: PdmBridge):
    raw = np.zeros(RAW_WIN_LEN, dtype=np.int16)
    r900, _, _ = bridge.process_window(raw, 900.0)
    r1800, _, _ = bridge.process_window(raw, 1800.0)
    assert abs(r1800.env.bin_bpfo - 2 * r900.env.bin_bpfo) <= 1
    assert abs(r1800.env.bin_bpfi - 2 * r900.env.bin_bpfi) <= 1
    assert abs(r1800.env.bin_bsf - 2 * r900.env.bin_bsf) <= 1


def test_14_outer_race_fault_maximizes_bpfo_snr(bridge: PdmBridge):
    rng = np.random.default_rng(12)
    w = generate_window(rng, 1, 1500.0, snr_db=4.0, severity_g=0.9)
    res, _, _ = bridge.process_window(w, 1500.0)
    assert res.env.bpfo_snr_q8 > res.env.bpfi_snr_q8 * 2
    assert res.env.bpfo_snr_q8 > res.env.bsf_snr_q8 * 2
    assert res.cls.pred_class == 1


def test_15_inner_race_fault_maximizes_bpfi_snr(bridge: PdmBridge):
    rng = np.random.default_rng(13)
    w = generate_window(rng, 2, 1500.0, snr_db=4.0, severity_g=0.9)
    res, _, _ = bridge.process_window(w, 1500.0)
    assert res.env.bpfi_snr_q8 > res.env.bpfo_snr_q8 * 2
    assert res.env.bpfi_snr_q8 > res.env.bsf_snr_q8 * 2
    assert res.cls.pred_class == 2


def test_16_ball_fault_maximizes_bsf_snr(bridge: PdmBridge):
    rng = np.random.default_rng(14)
    w = generate_window(rng, 3, 1500.0, snr_db=4.0, severity_g=0.9)
    res, _, _ = bridge.process_window(w, 1500.0)
    assert res.env.bsf_snr_q8 > res.env.bpfo_snr_q8 * 2
    assert res.env.bsf_snr_q8 > res.env.bpfi_snr_q8 * 2
    assert res.cls.pred_class == 3


def test_17_healthy_window_classified_healthy(bridge: PdmBridge):
    rng = np.random.default_rng(15)
    w = generate_window(rng, 0, 1200.0, snr_db=2.0)
    res, _, _ = bridge.process_window(w, 1200.0)
    assert res.cls.pred_class == 0
    assert res.cls.confidence_permille > 700


def test_18_classifier_probabilities_valid(bridge: PdmBridge):
    rng = np.random.default_rng(16)
    for cls_id in range(NUM_CLASSES):
        w = generate_window(rng, cls_id, 1350.0, snr_db=3.0)
        res, _, _ = bridge.process_window(w, 1350.0)
        probs = list(res.cls.probs_permille)
        assert all(0 <= p <= 1000 for p in probs)
        assert 995 <= sum(probs) <= 1005
        assert res.cls.confidence_permille == probs[res.cls.pred_class]


def test_19_bit_exact_python_c99_classifier_parity(bridge: PdmBridge):
    X, _, rpms, _ = generate_dataset(seed=77, n_per_class=25)
    res_arr = bridge.process_batch(X, rpms)
    W_int, B_int = parse_exported_weights()
    for i in range(len(X)):
        f = np.array(list(res_arr[i].cls.features), dtype=np.int64)
        c_logits = np.array(list(res_arr[i].cls.logits), dtype=np.int64)
        py_logits = np.zeros(NUM_CLASSES, dtype=np.int64)
        for c in range(NUM_CLASSES):
            acc = int(B_int[c])
            for j in range(NUM_FEATURES):
                acc += (int(W_int[c, j]) * int(f[j])) >> 8
            py_logits[c] = acc
        assert np.array_equal(py_logits, c_logits)
        assert int(py_logits.argmax()) == int(res_arr[i].cls.pred_class)


def test_20_batch_matches_single_window(bridge: PdmBridge):
    X, _, rpms, _ = generate_dataset(seed=88, n_per_class=3)
    batch = bridge.process_batch(X, rpms)
    for i in range(len(X)):
        single, _, _ = bridge.process_window(X[i], float(rpms[i]))
        assert batch[i].cls.pred_class == single.cls.pred_class
        assert batch[i].env.bpfo_snr_q8 == single.env.bpfo_snr_q8
        assert batch[i].vib.rms_q4 == single.vib.rms_q4


def test_21_classifier_high_accuracy_across_speeds(bridge: PdmBridge):
    X, y, rpms, _ = generate_dataset(seed=99, n_per_class=50, snr_grid=(-5.0, 0.0, 5.0))
    res_arr = bridge.process_batch(X, rpms)
    preds = np.array([res_arr[i].cls.pred_class for i in range(len(X))])
    acc = float((preds == y).mean())
    assert acc >= 0.95


def test_22_rul_zero_false_alarms_on_healthy_stream(bridge: PdmBridge):
    rng = np.random.default_rng(202)
    bridge.rul_reset()
    for step in range(40):
        w = generate_window(rng, 0, 1500.0, snr_db=2.0, add_random_knock=(step == 15))
        res, _, _ = bridge.process_window(w, 1500.0)
        out = bridge.rul_step(step * 2.0, res)
        assert out.alarm_state == 0
        assert out.health_index >= 850


def test_23_rul_escalates_on_growing_fault(bridge: PdmBridge):
    rng = np.random.default_rng(203)
    bridge.rul_reset()
    max_alarm = 0
    saw_band = False
    for step in range(100):
        sev = 0.05 * np.exp(0.038 * step)
        w = generate_window(rng, 1, 1500.0, snr_db=4.0, severity_g=float(sev))
        res, _, _ = bridge.process_window(w, 1500.0)
        out = bridge.rul_step(step * 2.0, res)
        max_alarm = max(max_alarm, int(out.alarm_state))
        if out.rul_est_h > 0:
            saw_band = True
            assert out.rul_low_h <= out.rul_est_h <= out.rul_high_h
    assert max_alarm == 3
    assert saw_band


def test_24_latency_benchmark_returns_positive_ordered_stats(bridge: PdmBridge):
    rng = np.random.default_rng(204)
    w = generate_window(rng, 1, 1500.0)
    lat = bridge.bench_latency(w, 1500.0, n_iters=60)
    for key in ["fft_1024", "fft_2048", "envelope", "classifier", "full_pipeline"]:
        s = lat[key]
        assert s["min_ns"] > 0
        assert s["min_ns"] <= s["p50_ns"] <= s["p99_ns"] <= s["max_ns"]


def test_25_benchmark_summary_json_valid_and_compact():
    assert SUMMARY_JSON.exists()
    assert SUMMARY_JSON.stat().st_size < 2 * 1024 * 1024
    d = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    assert d["seed"] == 42
    assert d["classification"]["c99_envelope_classifier"]["accuracy"] > 0.90
    assert d["classification"]["parity"]["bit_exact"] is True
    assert d["healthy_control_30d"]["c99_false_alarms"] == 0
    assert d["edge_vs_cloud"]["reduction_pct"] > 99.0


def test_26_visual_artifacts_exist_and_mp4_is_faststart():
    for fname in [
        "fig1_spectrum_and_envelope.png",
        "fig2_classification_and_snr.png",
        "fig3_degradation_rul_footprint.png",
    ]:
        p = ROOT / "outputs" / fname
        assert p.exists() and p.stat().st_size > 100_000
    mp4 = ROOT / "outputs" / "08_iot_predictive_maintenance_demo.mp4"
    assert mp4.exists() and mp4.stat().st_size > 200_000
    blob = mp4.read_bytes()
    moov = blob.find(b"moov")
    mdat = blob.find(b"mdat")
    assert 0 <= moov < mdat


def test_27_mp4_ffprobe_spec():
    mp4 = ROOT / "outputs" / "08_iot_predictive_maintenance_demo.mp4"
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,profile,level,width,height,pix_fmt,r_frame_rate,nb_frames,duration",
            "-of", "default=noprint_wrappers=1", str(mp4),
        ],
        text=True,
    )
    assert "codec_name=h264" in out
    assert "profile=Main" in out
    assert "level=31" in out
    assert "width=1280" in out
    assert "height=720" in out
    assert "pix_fmt=yuv420p" in out
    assert "r_frame_rate=25/1" in out
    assert "nb_frames=375" in out


def test_28_readme_and_license_present():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "part 8 of a 12-project Modern IoT" in readme
    assert "Aasutosh Verma" in (ROOT / "LICENSE").read_text(encoding="utf-8")


def test_29_full_scale_int16_no_crash_or_nan(bridge: PdmBridge):
    raw = np.where(np.arange(RAW_WIN_LEN) % 2 == 0, 32767, -32768).astype(np.int16)
    res, raw_spec, env_spec = bridge.process_window(raw, 1800.0, return_spectra=True)
    assert res.cls.pred_class in (0, 1, 2, 3)
    assert raw_spec is not None and env_spec is not None


def test_30_envelope_bpfo_bin_matches_6205_formula(bridge: PdmBridge):
    raw = np.zeros(RAW_WIN_LEN, dtype=np.int16)
    for rpm in [900.0, 1200.0, 1500.0, 1800.0]:
        res, _, _ = bridge.process_window(raw, rpm)
        expected_bin = int(round((ORD_BPFO * (rpm / 60.0)) / 3.125))
        assert abs(int(res.env.bin_bpfo) - expected_bin) <= 1


def _summary() -> dict:
    return json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))


def test_31_rul_published_estimate_never_increases():
    d = _summary()
    tr = d["degradation_30d"]["trace"]
    prev = None
    for p in tr:
        if p["rul_est_h"] < 0:
            continue
        if prev is not None:
            assert p["rul_est_h"] <= prev, f"RUL rose at day {p['t_days']}: {prev} -> {p['rul_est_h']}"
        prev = p["rul_est_h"]
    assert d["degradation_30d"]["rul_metrics"]["rul_upward_steps"] == 0


def test_32_rul_starts_only_after_confirmed_watch_and_is_accurate():
    d = _summary()
    deg = d["degradation_30d"]
    tr = deg["trace"]
    first = next(p for p in tr if p["rul_est_h"] >= 0)
    assert first["t_days"] >= deg["c99_first_watch_day"] - 0.01
    assert all(p["alarm_state"] >= 1 for p in tr if p["rul_est_h"] >= 0)
    cps = {c["day"]: c for c in deg["rul_checkpoints"]}
    assert cps[18.0]["abs_error_h"] <= 40.0
    assert cps[21.0]["abs_error_h"] <= 60.0
    assert cps[24.0]["abs_error_h"] <= 40.0
    assert cps[26.0]["abs_error_h"] <= 20.0
    m = deg["rul_metrics"]
    assert m["mae_h"] <= 20.0
    assert m["alpha_lambda_pct"] >= 80.0
    assert m["confidence_band_coverage_pct"] >= 90.0
    assert m["n_without_estimate"] == 0


def test_33_rul_confidence_band_contains_estimate():
    tr = _summary()["degradation_30d"]["trace"]
    for p in tr:
        if p["rul_est_h"] >= 0:
            assert p["rul_low_h"] <= p["rul_est_h"] <= p["rul_high_h"]


def test_34_warning_lead_time_and_healthy_control_unchanged():
    d = _summary()
    assert d["degradation_30d"]["c99_first_warning_day"] <= 17.5
    assert d["healthy_control_30d"]["c99_false_alarms"] == 0


def test_35_fair_baselines_beat_chance_and_are_trained():
    cls = _summary()["classification"]
    assert "baseline_training" in cls
    assert cls["baseline_training"]["train_seed"] == 100
    for key in ["time_domain_baseline", "raw_fft_baseline"]:
        m = cls[key]
        assert m["accuracy"] > 0.40, f"{key} looks degenerate: {m['accuracy']}"
        preds_per_class = [sum(row[c] for row in m["confusion_matrix"]) for c in range(4)]
        assert all(v > 0 for v in preds_per_class), f"{key} never predicts some class"
        assert max(m["per_class_recall"].values()) < 1.0 or m["accuracy"] > 0.9
    for row in cls["accuracy_vs_snr"]:
        assert row["raw_fft"] > 0.30
        assert row["time_domain"] > 0.30


def test_36_baseline_feature_shapes_and_training(bridge: PdmBridge):
    from python.baselines import SoftmaxBaseline, raw_fft_features, time_domain_features, RAW_FEATURE_NAMES, TD_FEATURE_NAMES
    X, y, rpms, _ = generate_dataset(seed=123, n_per_class=40)
    res = bridge.process_batch(X, rpms)
    Fr = raw_fft_features(X, rpms)
    Ft = time_domain_features(res)
    assert Fr.shape == (len(X), len(RAW_FEATURE_NAMES)) == (len(X), 30)
    assert Ft.shape == (len(X), len(TD_FEATURE_NAMES)) == (len(X), 8)
    assert np.all(np.isfinite(Fr)) and np.all(np.isfinite(Ft))
    model = SoftmaxBaseline().fit(Ft, y)
    pred = model.predict(Ft)
    assert float((pred == y).mean()) > 0.45


def test_37_single_failure_threshold_and_latched_health_index():
    from python.run_benchmark import HI_FAIL_THRESHOLD, read_failure_threshold
    d = _summary()
    deg = d["degradation_30d"]
    assert read_failure_threshold() == HI_FAIL_THRESHOLD == 200
    assert deg["failure_threshold_hi"] == HI_FAIL_THRESHOLD
    assert d["healthy_control_30d"]["c99_first_failure_day"] is None
    tr = deg["trace"]
    idx = next(i for i, p in enumerate(tr) if p["health_index"] <= HI_FAIL_THRESHOLD)
    assert deg["c99_first_failure_day"] == tr[idx]["t_days"]
    assert deg["c99_first_failure_hi"] == tr[idx]["health_index"]
    post = [p["health_index"] for p in tr[idx:]]
    assert all(b <= a <= HI_FAIL_THRESHOLD for a, b in zip(post, post[1:]))
    assert all(p["rul_est_h"] == 0 for p in tr[idx:])
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "HI <= 200" in readme
