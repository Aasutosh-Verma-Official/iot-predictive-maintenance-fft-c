/*
 * pdm_ffi.c - C ABI exported to Python ctypes (libpdm_fft.so) and clock_gettime latency benchmark
 * Author: Aasutosh Verma
 * License: MIT
 */
#define _POSIX_C_SOURCE 199309L
#include "pdm_types.h"
#include <time.h>

#define LAT_SAMPLES_MAX 2000u

static uint32_t g_lat_buf[LAT_SAMPLES_MAX];
static pdm_rul_state_t g_rul_state;

static uint64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void sort_u32(uint32_t *a, uint32_t n)
{
    uint32_t i, j;
    for (i = 1; i < n; ++i) {
        uint32_t key = a[i];
        j = i;
        while (j > 0u && a[j - 1u] > key) {
            a[j] = a[j - 1u];
            j--;
        }
        a[j] = key;
    }
}

static void summarize_lat(uint32_t *buf, uint32_t n, pdm_latency_stats_t *out)
{
    uint64_t sum = 0;
    uint32_t i;
    if (n == 0u) return;
    sort_u32(buf, n);
    for (i = 0; i < n; ++i) {
        sum += (uint64_t)buf[i];
    }
    out->min_ns = buf[0];
    out->p50_ns = buf[n / 2u];
    out->mean_ns = (uint32_t)(sum / (uint64_t)n);
    out->p99_ns = buf[(n * 99u) / 100u];
    out->max_ns = buf[n - 1u];
}

void pdm_process_window(
    const int16_t *raw_4096,
    uint32_t rpm_x10,
    pdm_window_result_t *out,
    uint32_t *raw_mag2_1025_out,
    uint32_t *env_mag2_513_out
)
{
    int16_t fft_re[PDM_FFT_2048];
    int16_t fft_im[PDM_FFT_2048];
    uint32_t raw_mag2[PDM_RAW_SPEC_BINS];
    int32_t feat[PDM_NUM_FEATURES];
    uint32_t i;

    /* Raw 2048-point Hann + Q15 FFT on center 2048 samples of the 4096-sample capture */
    pdm_apply_hann_2048(raw_4096 + 1024u, fft_re);
    for (i = 0; i < PDM_FFT_2048; ++i) {
        fft_im[i] = 0;
    }
    pdm_fft_q15_2048(fft_re, fft_im);
    pdm_fft_mag2(fft_re, fft_im, PDM_FFT_2048, raw_mag2);

    if (raw_mag2_1025_out != NULL) {
        for (i = 0; i < PDM_RAW_SPEC_BINS; ++i) {
            raw_mag2_1025_out[i] = raw_mag2[i];
        }
    }

    pdm_compute_vib_features(raw_4096, PDM_RAW_WIN_LEN, raw_mag2, &out->vib);
    pdm_compute_envelope(raw_4096, rpm_x10, &out->env, env_mag2_513_out, NULL);
    pdm_extract_feature_vec(&out->vib, &out->env, feat);
    pdm_classify_features(feat, &out->cls);
}

/* Batch processing for fast Python benchmark (contiguous int16 array of n_win * 4096) */
void pdm_process_batch(
    const int16_t *raw_batch,
    const uint32_t *rpm_x10_arr,
    uint32_t n_win,
    pdm_window_result_t *results_out
)
{
    uint32_t w;
    for (w = 0; w < n_win; ++w) {
        pdm_process_window(
            raw_batch + (size_t)w * PDM_RAW_WIN_LEN,
            rpm_x10_arr[w],
            &results_out[w],
            NULL,
            NULL
        );
    }
}

/* Direct FFT wrappers for Python Q15 vs float64 verification */
void pdm_ffi_fft_1024(const int16_t *in_re, int16_t *out_re, int16_t *out_im, int apply_hann)
{
    uint32_t i;
    if (apply_hann) {
        pdm_apply_hann_1024(in_re, out_re);
    } else {
        for (i = 0; i < PDM_FFT_1024; ++i) out_re[i] = in_re[i];
    }
    for (i = 0; i < PDM_FFT_1024; ++i) out_im[i] = 0;
    pdm_fft_q15_1024(out_re, out_im);
}

void pdm_ffi_fft_2048(const int16_t *in_re, int16_t *out_re, int16_t *out_im, int apply_hann)
{
    uint32_t i;
    if (apply_hann) {
        pdm_apply_hann_2048(in_re, out_re);
    } else {
        for (i = 0; i < PDM_FFT_2048; ++i) out_re[i] = in_re[i];
    }
    for (i = 0; i < PDM_FFT_2048; ++i) out_im[i] = 0;
    pdm_fft_q15_2048(out_re, out_im);
}

void pdm_ffi_rul_reset(void)
{
    pdm_rul_init(&g_rul_state);
}

void pdm_ffi_rul_step(
    int32_t t_hours_q4,
    const pdm_vib_features_t *vib,
    const pdm_env_result_t *env,
    uint32_t pred_class,
    pdm_rul_output_t *out
)
{
    pdm_rul_step(&g_rul_state, t_hours_q4, vib, env, pred_class, out);
}

/* Latency benchmark inside C using clock_gettime(CLOCK_MONOTONIC) */
void pdm_ffi_bench_latency(
    const int16_t *sample_4096,
    uint32_t rpm_x10,
    uint32_t n_iters,
    pdm_latency_stats_t *fft1024_stats,
    pdm_latency_stats_t *fft2048_stats,
    pdm_latency_stats_t *env_stats,
    pdm_latency_stats_t *cls_stats,
    pdm_latency_stats_t *full_stats
)
{
    int16_t re[PDM_FFT_2048];
    int16_t im[PDM_FFT_2048];
    pdm_env_result_t env_res;
    pdm_window_result_t win_res;
    pdm_class_result_t cls_res;
    int32_t feat[PDM_NUM_FEATURES];
    uint32_t i, k;

    if (n_iters > LAT_SAMPLES_MAX) n_iters = LAT_SAMPLES_MAX;
    if (n_iters < 10u) n_iters = 10u;

    /* Warmup */
    pdm_process_window(sample_4096, rpm_x10, &win_res, NULL, NULL);
    pdm_extract_feature_vec(&win_res.vib, &win_res.env, feat);

    /* 1. FFT-1024 */
    for (i = 0; i < n_iters; ++i) {
        for (k = 0; k < PDM_FFT_1024; ++k) { re[k] = sample_4096[k]; im[k] = 0; }
        uint64_t t0 = now_ns();
        pdm_fft_q15_1024(re, im);
        uint64_t t1 = now_ns();
        g_lat_buf[i] = (uint32_t)(t1 - t0);
    }
    summarize_lat(g_lat_buf, n_iters, fft1024_stats);

    /* 2. FFT-2048 */
    for (i = 0; i < n_iters; ++i) {
        for (k = 0; k < PDM_FFT_2048; ++k) { re[k] = sample_4096[k]; im[k] = 0; }
        uint64_t t0 = now_ns();
        pdm_fft_q15_2048(re, im);
        uint64_t t1 = now_ns();
        g_lat_buf[i] = (uint32_t)(t1 - t0);
    }
    summarize_lat(g_lat_buf, n_iters, fft2048_stats);

    /* 3. Envelope analysis */
    for (i = 0; i < n_iters; ++i) {
        uint64_t t0 = now_ns();
        pdm_compute_envelope(sample_4096, rpm_x10, &env_res, NULL, NULL);
        uint64_t t1 = now_ns();
        g_lat_buf[i] = (uint32_t)(t1 - t0);
    }
    summarize_lat(g_lat_buf, n_iters, env_stats);

    /* 4. Classifier (run 64x per sample for clean timer resolution, divide by 64) */
    for (i = 0; i < n_iters; ++i) {
        uint64_t t0 = now_ns();
        for (k = 0; k < 64u; ++k) {
            feat[0] += (int32_t)(k & 1u);
            pdm_classify_features(feat, &cls_res);
            feat[0] -= (int32_t)(k & 1u);
        }
        uint64_t t1 = now_ns();
        g_lat_buf[i] = (uint32_t)((t1 - t0) / 64ULL);
    }
    summarize_lat(g_lat_buf, n_iters, cls_stats);

    /* 5. Full pipeline */
    for (i = 0; i < n_iters; ++i) {
        uint64_t t0 = now_ns();
        pdm_process_window(sample_4096, rpm_x10, &win_res, NULL, NULL);
        uint64_t t1 = now_ns();
        g_lat_buf[i] = (uint32_t)(t1 - t0);
    }
    summarize_lat(g_lat_buf, n_iters, full_stats);
}

/* Struct size introspection for footprint reporting */
uint32_t pdm_ffi_sizeof_rul_state(void) { return (uint32_t)sizeof(pdm_rul_state_t); }
uint32_t pdm_ffi_sizeof_window_result(void) { return (uint32_t)sizeof(pdm_window_result_t); }
