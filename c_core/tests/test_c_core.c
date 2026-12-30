/*
 * test_c_core.c - Native C99 test suite for iot-predictive-maintenance-fft-c (>= 150 assertions)
 * Zero float, zero libm, runs cleanly under -O3 and -fsanitize=address,undefined
 * Author: Aasutosh Verma
 * License: MIT
 */
#include "pdm_types.h"
#include <stdio.h>
#include <stdlib.h>

static uint32_t g_pass = 0;
static uint32_t g_fail = 0;

#define CHECK(cond) do {     if (cond) {         g_pass++;     } else {         g_fail++;         fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond);     } } while (0)

/* Simple integer-only deterministic PRNG (xorshift32) */
static uint32_t xs32(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

/* Integer-only cosine approximation in Q15 for test tone synthesis (phase in 0..1023) */
static int16_t test_cos_q15(uint32_t phase_1024)
{
    /* Bhaskara-style integer quarter-wave approximation */
    uint32_t p = phase_1024 & 1023u;
    int32_t sign = 1;
    if (p >= 512u) {
        p = 1024u - p;
    }
    if (p > 256u) {
        p = 512u - p;
        sign = -1;
    }
    /* p in [0..256] corresponds to [0..pi/2], cos(p*pi/512) ~ (65536 - p*p) / (65536 + p*p/4) */
    int64_t p2 = (int64_t)p * (int64_t)p;
    int64_t num = (65536LL - p2) * 32767LL;
    int64_t den = 65536LL + (p2 >> 2);
    int32_t v = (int32_t)(num / den);
    if (v > 32767) v = 32767;
    if (v < 0) v = 0;
    return (int16_t)(sign * v);
}

static void test_isqrt64(void)
{
    uint32_t k;
    CHECK(pdm_isqrt64(0ULL) == 0u);
    CHECK(pdm_isqrt64(1ULL) == 1u);
    CHECK(pdm_isqrt64(2ULL) == 1u);
    CHECK(pdm_isqrt64(3ULL) == 1u);
    CHECK(pdm_isqrt64(4ULL) == 2u);
    CHECK(pdm_isqrt64(15ULL) == 3u);
    CHECK(pdm_isqrt64(16ULL) == 4u);
    CHECK(pdm_isqrt64(1000000ULL) == 1000u);
    CHECK(pdm_isqrt64(1000000000000ULL) == 1000000u);
    CHECK(pdm_isqrt64(0x3FFFFFFF00000001ULL) == 0x7FFFFFFFu);

    for (k = 10u; k < 40u; ++k) {
        uint64_t sq = (uint64_t)k * (uint64_t)k;
        CHECK(pdm_isqrt64(sq) == k);
        CHECK(pdm_isqrt64(sq + k) == k);
    }
}

static void test_hann_and_fft(void)
{
    static int16_t x1024[PDM_FFT_1024];
    static int16_t re1024[PDM_FFT_1024];
    static int16_t im1024[PDM_FFT_1024];
    static uint32_t mag1024[PDM_ENV_SPEC_BINS];

    static int16_t x2048[PDM_FFT_2048];
    static int16_t re2048[PDM_FFT_2048];
    static int16_t im2048[PDM_FFT_2048];
    static uint32_t mag2048[PDM_RAW_SPEC_BINS];
    uint32_t i, k;

    /* 1. Hann window endpoints, midpoint, symmetry */
    for (i = 0; i < PDM_FFT_1024; ++i) x1024[i] = 20000;
    pdm_apply_hann_1024(x1024, re1024);
    CHECK(re1024[0] == 0);
    CHECK(re1024[512] >= 19995 && re1024[512] <= 20000);
    for (i = 1; i < 16u; ++i) {
        int32_t diff = (int32_t)re1024[i] - (int32_t)re1024[1024u - i];
        CHECK(diff >= -1 && diff <= 1);
    }

    for (i = 0; i < PDM_FFT_2048; ++i) x2048[i] = 20000;
    pdm_apply_hann_2048(x2048, re2048);
    CHECK(re2048[0] == 0);
    CHECK(re2048[1024] >= 19995 && re2048[1024] <= 20000);

    /* 2. DC signal FFT-1024 */
    for (i = 0; i < PDM_FFT_1024; ++i) { re1024[i] = 16000; im1024[i] = 0; }
    pdm_fft_q15_1024(re1024, im1024);
    CHECK(re1024[0] >= 15990 && re1024[0] <= 16010);
    CHECK(im1024[0] >= -5 && im1024[0] <= 5);
    for (k = 1; k < 20u; ++k) {
        CHECK(re1024[k] >= -4 && re1024[k] <= 4);
        CHECK(im1024[k] >= -4 && im1024[k] <= 4);
    }

    /* 3. Pure tone at bin 32 in FFT-1024 */
    for (i = 0; i < PDM_FFT_1024; ++i) {
        re1024[i] = (int16_t)(test_cos_q15(i * 32u) >> 1);
        im1024[i] = 0;
    }
    pdm_fft_q15_1024(re1024, im1024);
    pdm_fft_mag2(re1024, im1024, PDM_FFT_1024, mag1024);
    uint32_t peak_bin = 0;
    uint32_t peak_val = 0;
    for (k = 1; k < PDM_ENV_SPEC_BINS; ++k) {
        if (mag1024[k] > peak_val) { peak_val = mag1024[k]; peak_bin = k; }
    }
    CHECK(peak_bin == 32u);
    CHECK(peak_val > 40000000u);

    /* 4. Pure tone at bin 64 in FFT-2048 */
    for (i = 0; i < PDM_FFT_2048; ++i) {
        re2048[i] = (int16_t)(test_cos_q15((i * 64u) >> 1) >> 1);
        im2048[i] = 0;
    }
    pdm_fft_q15_2048(re2048, im2048);
    pdm_fft_mag2(re2048, im2048, PDM_FFT_2048, mag2048);
    peak_bin = 0; peak_val = 0;
    for (k = 1; k < PDM_RAW_SPEC_BINS; ++k) {
        if (mag2048[k] > peak_val) { peak_val = mag2048[k]; peak_bin = k; }
    }
    CHECK(peak_bin == 64u);
    CHECK(peak_val > 40000000u);

    /* 5. Full-scale saturation safety (no overflow/UB on +/-32767) */
    for (i = 0; i < PDM_FFT_2048; ++i) {
        re2048[i] = (i & 1u) ? 32767 : -32768;
        im2048[i] = 0;
    }
    pdm_fft_q15_2048(re2048, im2048);
    pdm_fft_mag2(re2048, im2048, PDM_FFT_2048, mag2048);
    CHECK(mag2048[1024] > 500000000u);
}

static void test_vib_features(void)
{
    static int16_t buf[PDM_RAW_WIN_LEN];
    static uint32_t dummy_mag2[PDM_RAW_SPEC_BINS];
    pdm_vib_features_t vf;
    uint32_t i;

    for (i = 0; i < PDM_RAW_SPEC_BINS; ++i) dummy_mag2[i] = 10u;
    for (i = 450; i < 650; ++i) dummy_mag2[i] = 1000u;

    /* 1. Constant DC signal */
    for (i = 0; i < PDM_RAW_WIN_LEN; ++i) buf[i] = 1234;
    pdm_compute_vib_features(buf, PDM_RAW_WIN_LEN, dummy_mag2, &vf);
    CHECK(vf.mean_lsb == 1234);
    CHECK(vf.rms_q4 == 0);
    CHECK(vf.peak_abs == 0);
    CHECK(vf.vel_rms_um_s == 0);
    CHECK(vf.iso_zone == PDM_ISO_ZONE_A);
    CHECK(vf.high_band_ratio_q8 > 200);

    /* 2. Square wave +/- 1000 LSB -> RMS = 1000 (16000 in Q4), crest = 1.0 (256 in Q8), kurt = 1.0 (256 in Q8) */
    for (i = 0; i < PDM_RAW_WIN_LEN; ++i) buf[i] = ((i / 64u) & 1u) ? 1000 : -1000;
    pdm_compute_vib_features(buf, PDM_RAW_WIN_LEN, dummy_mag2, &vf);
    CHECK(vf.mean_lsb == 0);
    CHECK(vf.rms_q4 >= 15990 && vf.rms_q4 <= 16010);
    CHECK(vf.peak_abs == 1000);
    CHECK(vf.crest_factor_q8 >= 250 && vf.crest_factor_q8 <= 262);
    CHECK(vf.kurtosis_q8 >= 245 && vf.kurtosis_q8 <= 268);

    /* 3. High-crest impulsive signal -> high crest factor & kurtosis */
    for (i = 0; i < PDM_RAW_WIN_LEN; ++i) buf[i] = (i & 1u) ? 100 : -100;
    for (i = 100; i < PDM_RAW_WIN_LEN; i += 400u) buf[i] = 6000;
    pdm_compute_vib_features(buf, PDM_RAW_WIN_LEN, dummy_mag2, &vf);
    CHECK(vf.crest_factor_q8 > 1000); /* > 3.9 */
    CHECK(vf.kurtosis_q8 > 2560);     /* > 10.0 */

    /* 4. ISO 10816 velocity zones: low vs high 30 Hz sine amplitude */
    for (i = 0; i < PDM_RAW_WIN_LEN; ++i) {
        /* 30 Hz at 12800 Hz -> ~427 samples/cycle */
        uint32_t ph = (i * 30u * 1024u) / 12800u;
        buf[i] = (int16_t)(test_cos_q15(ph) / 512); /* ~64 LSB ~ 0.031 g -> ~1.1 mm/s (Zone A) */
    }
    pdm_compute_vib_features(buf, PDM_RAW_WIN_LEN, dummy_mag2, &vf);
    CHECK(vf.vel_rms_um_s > 600 && vf.vel_rms_um_s < 1500);
    CHECK(vf.iso_zone == PDM_ISO_ZONE_A);

    for (i = 0; i < PDM_RAW_WIN_LEN; ++i) {
        uint32_t ph = (i * 30u * 1024u) / 12800u;
        buf[i] = (int16_t)(test_cos_q15(ph) / 64); /* ~512 LSB ~ 0.25 g -> ~9 mm/s (Zone D) */
    }
    pdm_compute_vib_features(buf, PDM_RAW_WIN_LEN, dummy_mag2, &vf);
    CHECK(vf.vel_rms_um_s > 4500);
    CHECK(vf.iso_zone == PDM_ISO_ZONE_D);
}

static void test_envelope_and_speed_tracking(void)
{
    static int16_t raw[PDM_RAW_WIN_LEN];
    static uint32_t env_mag2[PDM_ENV_SPEC_BINS];
    pdm_env_result_t env;
    uint32_t i;

    /* Test speed-adaptive bin calculation across 900, 1200, 1500, 1800 RPM */
    uint32_t rpms[4] = { 9000u, 12000u, 15000u, 18000u };
    uint16_t prev_bpfo = 0, prev_bpfi = 0, prev_bsf = 0;
    uint32_t r;
    for (i = 0; i < PDM_RAW_WIN_LEN; ++i) raw[i] = 0;

    for (r = 0; r < 4u; ++r) {
        pdm_compute_envelope(raw, rpms[r], &env, env_mag2, NULL);
        CHECK(env.bin_bpfo > prev_bpfo);
        CHECK(env.bin_bpfi > prev_bpfi);
        CHECK(env.bin_bsf > prev_bsf);
        CHECK(env.bin_ftf < env.bin_bsf);
        CHECK(env.bin_bsf < env.bin_bpfo);
        CHECK(env.bin_bpfo < env.bin_bpfi);
        prev_bpfo = env.bin_bpfo;
        prev_bpfi = env.bin_bpfi;
        prev_bsf  = env.bin_bsf;
    }

    /* Synthesize a 3.5 kHz carrier modulated at BPFO for 1500 RPM (~89.6 Hz -> period ~143 samples) */
    uint32_t rng = 0x12345678u;
    for (i = 0; i < PDM_RAW_WIN_LEN; ++i) {
        uint32_t carrier_ph = (i * 3500u * 1024u) / 12800u;
        int32_t mod = ((i % 143u) < 28u) ? 4 : 0;
        int32_t noise = (int32_t)(xs32(&rng) & 255u) - 128;
        raw[i] = (int16_t)(((int32_t)test_cos_q15(carrier_ph) * mod) / 32 + noise);
    }
    pdm_compute_envelope(raw, 15000u, &env, env_mag2, NULL);
    CHECK(env.bin_bpfo == 29u); /* 89.63 / 3.125 = 28.68 -> 29 */
    CHECK(env.bpfo_snr_q8 > env.bpfi_snr_q8);
    CHECK(env.bpfo_snr_q8 > env.bsf_snr_q8);
    CHECK(env.bpfo_snr_q8 > 1500);
}

static void test_classifier_and_rul(void)
{
    pdm_class_result_t cls;
    int32_t feat[PDM_NUM_FEATURES];
    uint32_t c;

    /* 1. Healthy-like feature vector */
    feat[0] = 600; feat[1] = 600; feat[2] = 600; feat[3] = 400;
    feat[4] = 400; feat[5] = 400; feat[6] = 600; feat[7] = 768;
    feat[8] = 800; feat[9] = 90;  feat[10] = 350; feat[11] = 3500;
    pdm_classify_features(feat, &cls);
    CHECK(cls.pred_class == PDM_CLASS_HEALTHY);
    CHECK(cls.confidence_permille > 500 && cls.confidence_permille <= 1000);
    int32_t psum = 0;
    for (c = 0; c < PDM_NUM_CLASSES; ++c) {
        CHECK(cls.probs_permille[c] >= 0 && cls.probs_permille[c] <= 1000);
        psum += cls.probs_permille[c];
    }
    CHECK(psum >= 995 && psum <= 1005);

    /* 2. Strong Outer Race BPFO signature */
    feat[0] = 10000; feat[1] = 700; feat[2] = 700; feat[6] = 1200; feat[7] = 1800; feat[9] = 190;
    pdm_classify_features(feat, &cls);
    CHECK(cls.pred_class == PDM_CLASS_OUTER_RACE);

    /* 3. Strong Inner Race BPFI signature */
    feat[0] = 700; feat[1] = 8500; feat[2] = 700; feat[4] = 3500;
    pdm_classify_features(feat, &cls);
    CHECK(cls.pred_class == PDM_CLASS_INNER_RACE);

    /* 4. Strong Ball Fault BSF signature */
    feat[0] = 700; feat[1] = 700; feat[2] = 8500; feat[4] = 400; feat[5] = 3000;
    pdm_classify_features(feat, &cls);
    CHECK(cls.pred_class == PDM_CLASS_BALL_FAULT);

    /* 5. RUL state machine: healthy stability + hysteresis + exponential progression */
    pdm_rul_state_t st;
    pdm_rul_output_t out;
    pdm_vib_features_t vib = {0};
    pdm_env_result_t env = {0};
    pdm_rul_init(&st);

    CHECK(st.health_index == 1000);
    CHECK(st.alarm_state == PDM_ALARM_NORMAL);

    uint32_t step;
    /* 20 healthy steps -> stays NORMAL */
    vib.vel_rms_um_s = 1200;
    env.bpfo_snr_q8 = 900;
    env.env_rms_q4 = 1500;
    for (step = 0; step < 20u; ++step) {
        pdm_rul_step(&st, (int32_t)(step * 32u), &vib, &env, PDM_CLASS_HEALTHY, &out);
        CHECK(out.alarm_state == PDM_ALARM_NORMAL);
        CHECK(out.health_index >= 950);
    }

    /* Single transient glitch must NOT trigger alarm (hysteresis K=3) */
    env.bpfo_snr_q8 = 9000;
    env.env_rms_q4 = 8000;
    pdm_rul_step(&st, (int32_t)(20u * 32u), &vib, &env, PDM_CLASS_OUTER_RACE, &out);
    CHECK(out.alarm_state == PDM_ALARM_NORMAL);

    /* Sustained growing outer-race fault -> escalates through WATCH, WARNING, CRITICAL */
    uint32_t saw_watch = 0, saw_warn = 0, saw_crit = 0, saw_rul = 0;
    for (step = 21u; step < 90u; ++step) {
        int32_t grow = (int32_t)(step - 20u);
        env.bpfo_snr_q8 = 2500 + grow * 160;
        env.env_rms_q4  = 2200 + grow * grow * 5;
        vib.vel_rms_um_s = 1500 + grow * 50;
        pdm_rul_step(&st, (int32_t)(step * 32u), &vib, &env, PDM_CLASS_OUTER_RACE, &out);
        if (out.alarm_state == PDM_ALARM_WATCH) saw_watch = 1;
        if (out.alarm_state == PDM_ALARM_WARNING) saw_warn = 1;
        if (out.alarm_state == PDM_ALARM_CRITICAL) saw_crit = 1;
        if (out.rul_est_h > 0) {
            saw_rul = 1;
            CHECK(out.rul_low_h <= out.rul_est_h);
            CHECK(out.rul_est_h <= out.rul_high_h);
        }
    }
    CHECK(saw_watch == 1u);
    CHECK(saw_warn == 1u);
    CHECK(saw_crit == 1u);
    CHECK(saw_rul == 1u);
    CHECK(out.health_index <= 200);
    CHECK(out.rul_est_h == 0);
}

static void test_rul_onset_and_monotonic(void)
{
    pdm_rul_state_t st;
    pdm_rul_output_t out;
    pdm_vib_features_t vib = {0};
    pdm_env_result_t env = {0};
    uint32_t step;
    int32_t prev = -1;
    uint32_t rises = 0;
    uint32_t published = 0;

    pdm_rul_init(&st);
    CHECK(st.onset_active == 0u);
    CHECK(st.published_rul_h == -1);

    /* Healthy: no RUL is published before a confirmed Watch */
    vib.vel_rms_um_s = 1200;
    env.bpfo_snr_q8 = 900;
    env.env_rms_q4 = 1500;
    for (step = 0; step < 30u; ++step) {
        pdm_rul_step(&st, (int32_t)(step * 32u), &vib, &env, PDM_CLASS_HEALTHY, &out);
        CHECK(out.rul_est_h == -1);
        CHECK(st.onset_active == 0u);
    }

    /* Growing outer-race fault with noisy envelope amplitude */
    for (step = 30u; step < 200u; ++step) {
        int32_t grow = (int32_t)(step - 30u);
        int32_t noise = (int32_t)((step * 7919u) % 600u) - 300;
        env.bpfo_snr_q8 = 2500 + grow * 90;
        env.env_rms_q4  = 1900 + grow * 55 + noise;
        if (env.env_rms_q4 < 200) env.env_rms_q4 = 200;
        pdm_rul_step(&st, (int32_t)(step * 32u), &vib, &env, PDM_CLASS_OUTER_RACE, &out);
        if (st.onset_active == 0u) {
            CHECK(out.rul_est_h == -1);
        }
        if (out.rul_est_h > 0) {
            published = 1u;
            CHECK(st.onset_active == 1u);
            CHECK(out.alarm_state >= PDM_ALARM_WATCH);
            CHECK(out.rul_low_h <= out.rul_est_h);
            CHECK(out.rul_est_h <= out.rul_high_h);
            if (prev > 0 && out.rul_est_h > prev) {
                rises++;
            }
            prev = out.rul_est_h;
        }
        if (out.health_index <= 200) {
            CHECK(out.rul_est_h == 0);
        }
    }
    CHECK(published == 1u);
    CHECK(rises == 0u);
}

int main(void)
{
    test_isqrt64();
    test_hann_and_fft();
    test_vib_features();
    test_envelope_and_speed_tracking();
    test_classifier_and_rul();
    test_rul_onset_and_monotonic();

    printf("C99 core tests: %u passed, %u failed\n", g_pass, g_fail);
    return (g_fail == 0u) ? 0 : 1;
}
