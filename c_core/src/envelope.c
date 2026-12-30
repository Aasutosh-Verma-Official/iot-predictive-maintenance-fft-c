/*
 * envelope.c - Fixed-point resonance band-pass, rectification, decimation, envelope FFT,
 *              and speed-adaptive bearing fault harmonic extraction (6205 geometry)
 * Author: Aasutosh Verma
 * License: MIT
 */
#include "pdm_types.h"

/* Q14 biquad coefficients for fs = 12800 Hz */
/* Band-pass stage 1: f0 = 3100 Hz, BW = 1600 Hz */
static const int32_t k_bp1_b[3] = { 3358, 0, -3358 };
static const int32_t k_bp1_a[3] = { 16384, -1278, 9669 };

/* Band-pass stage 2: f0 = 3900 Hz, BW = 1600 Hz */
static const int32_t k_bp2_b[3] = { 2652, 0, -2652 };
static const int32_t k_bp2_a[3] = { 16384, 9252, 11080 };

/* Low-pass anti-aliasing / envelope smoother: fc = 600 Hz (2nd-order Butterworth) */
static const int32_t k_lp_b[3]  = { 293, 585, 293 };
static const int32_t k_lp_a[3]  = { 16384, -26017, 10803 };

typedef struct {
    int32_t x1, x2;
    int32_t y1, y2;
} biquad_state_t;

static inline int32_t biquad_step_q14(
    biquad_state_t *st,
    const int32_t b[3],
    const int32_t a[3],
    int32_t x0
)
{
    int64_t acc = (int64_t)b[0] * x0
                + (int64_t)b[1] * st->x1
                + (int64_t)b[2] * st->x2
                - (int64_t)a[1] * st->y1
                - (int64_t)a[2] * st->y2;
    int32_t y0 = (int32_t)((acc + (acc >= 0 ? 8192LL : -8192LL)) >> 14);
    if (y0 > 131071) y0 = 131071;
    if (y0 < -131072) y0 = -131072;
    st->x2 = st->x1;
    st->x1 = x0;
    st->y2 = st->y1;
    st->y1 = y0;
    return y0;
}

/* Compute speed-adaptive peak-to-local-floor SNR (in Q8, where 256 = 1.0x) around target bin */
static int32_t bin_snr_q8(const uint32_t *mag2, uint32_t center_bin, uint32_t half_win)
{
    if (center_bin < 2u || center_bin >= PDM_ENV_SPEC_BINS - 2u) {
        return 0;
    }
    uint32_t lo = (center_bin > half_win) ? (center_bin - half_win) : 2u;
    uint32_t hi = center_bin + half_win;
    if (hi >= PDM_ENV_SPEC_BINS) {
        hi = PDM_ENV_SPEC_BINS - 1u;
    }

    uint32_t peak = 0;
    uint32_t k;
    for (k = lo; k <= hi; ++k) {
        if (mag2[k] > peak) {
            peak = mag2[k];
        }
    }

    /* Local noise floor: average of surrounding bins [lo-14..lo-2] and [hi+2..hi+14],
       excluding the peak window itself and guarding against single high outliers */
    uint32_t bg_lo = (lo > 14u) ? (lo - 14u) : 2u;
    uint32_t bg_hi = (hi + 14u < PDM_ENV_SPEC_BINS) ? (hi + 14u) : (PDM_ENV_SPEC_BINS - 1u);
    uint64_t bg_sum = 0;
    uint32_t bg_max = 0;
    uint32_t bg_cnt = 0;

    for (k = bg_lo; k <= bg_hi; ++k) {
        if (k + 1u >= lo && k <= hi + 1u) {
            continue;
        }
        uint32_t v = mag2[k];
        bg_sum += (uint64_t)v;
        if (v > bg_max) {
            bg_max = v;
        }
        bg_cnt++;
    }

    if (bg_cnt > 3u) {
        /* Trim single highest neighbor (in case another harmonic falls in the sideband) */
        bg_sum -= (uint64_t)bg_max;
        bg_cnt--;
    }

    uint32_t floor_val = (bg_cnt > 0u) ? (uint32_t)(bg_sum / (uint64_t)bg_cnt) : 1u;
    if (floor_val < 1u) {
        floor_val = 1u;
    }

    /* Compute sqrt(peak / floor) in Q8 so amplitude ratio is well-scaled */
    uint64_t ratio_q16 = ((uint64_t)peak << 16) / (uint64_t)floor_val;
    uint32_t snr_q8 = pdm_isqrt64(ratio_q16);
    if (snr_q8 > 16384u) {
        snr_q8 = 16384u;
    }
    return (int32_t)snr_q8;
}

/* Convert frequency in milli-Hz to envelope FFT bin (df = 3.125 Hz = 3125 mHz) */
static uint32_t mhz_to_env_bin(uint32_t freq_mhz)
{
    return (freq_mhz + 1562u) / 3125u;
}

/* Adaptive half-window in bins (~3% slip tolerance + 1 bin leakage) */
static uint32_t adaptive_half_win(uint32_t bin)
{
    uint32_t hw = (bin * 3u) / 100u + 1u;
    if (hw < 1u) hw = 1u;
    if (hw > 4u) hw = 4u;
    return hw;
}

void pdm_compute_envelope(
    const int16_t *raw_4096,
    uint32_t rpm_x10,
    pdm_env_result_t *out,
    uint32_t *env_mag2_513_out,
    int16_t *env_sig_1024_out
)
{
    /* Static-size stack buffers (no heap) */
    int32_t env_decim[PDM_ENV_LEN];
    int16_t fft_re[PDM_FFT_1024];
    int16_t fft_im[PDM_FFT_1024];
    uint32_t mag2[PDM_ENV_SPEC_BINS];

    biquad_state_t bp1 = {0, 0, 0, 0};
    biquad_state_t bp2 = {0, 0, 0, 0};
    biquad_state_t lp  = {0, 0, 0, 0};

    uint32_t i;
    int64_t env_sum = 0;

    /* 1. Band-pass (2.6-4.4 kHz) -> full-wave rectify -> 600 Hz low-pass -> decimate by 4 */
    for (i = 0; i < PDM_RAW_WIN_LEN; ++i) {
        int32_t x = (int32_t)raw_4096[i];
        int32_t y1 = biquad_step_q14(&bp1, k_bp1_b, k_bp1_a, x);
        /* Boost by 2x between stages to keep Q14 headroom full */
        int32_t y2 = biquad_step_q14(&bp2, k_bp2_b, k_bp2_a, y1 * 2);
        int32_t rect = (y2 >= 0) ? y2 : -y2;
        int32_t sm = biquad_step_q14(&lp, k_lp_b, k_lp_a, rect);
        if ((i & 3u) == 3u) {
            uint32_t idx = i >> 2;
            env_decim[idx] = sm;
            env_sum += (int64_t)sm;
        }
    }

    int32_t env_mean = (int32_t)(env_sum / (int64_t)PDM_ENV_LEN);
    int32_t env_peak = 0;
    uint64_t env_sq_sum = 0;
    int32_t max_abs_ac = 1;

    for (i = 0; i < PDM_ENV_LEN; ++i) {
        int32_t ac = env_decim[i] - env_mean;
        int32_t a_ac = (ac >= 0) ? ac : -ac;
        if (a_ac > max_abs_ac) {
            max_abs_ac = a_ac;
        }
        if (env_decim[i] > env_peak) {
            env_peak = env_decim[i];
        }
        env_sq_sum += (uint64_t)((int64_t)env_decim[i] * (int64_t)env_decim[i]);
    }

    int32_t env_rms_q4 = (int32_t)pdm_isqrt64((env_sq_sum << 8) / (uint64_t)PDM_ENV_LEN);
    int32_t env_crest_q8 = (env_rms_q4 > 0)
        ? (int32_t)(((int64_t)env_peak << 12) / (int64_t)env_rms_q4)
        : 256;

    /* 2. Auto-scale AC envelope into Q15 range (target peak ~24576) for maximum Q15 FFT precision */
    int32_t scale_q8 = (int32_t)((24576LL << 8) / (int64_t)max_abs_ac);
    if (scale_q8 > (64 << 8)) scale_q8 = (64 << 8);
    if (scale_q8 < 1) scale_q8 = 1;

    int16_t env_scaled[PDM_ENV_LEN];
    for (i = 0; i < PDM_ENV_LEN; ++i) {
        int64_t v = ((int64_t)(env_decim[i] - env_mean) * (int64_t)scale_q8) >> 8;
        if (v > 32767) v = 32767;
        if (v < -32768) v = -32768;
        env_scaled[i] = (int16_t)v;
        if (env_sig_1024_out != NULL) {
            env_sig_1024_out[i] = env_scaled[i];
        }
    }

    /* 3. Hann window + 1024-point Q15 FFT */
    pdm_apply_hann_1024(env_scaled, fft_re);
    for (i = 0; i < PDM_FFT_1024; ++i) {
        fft_im[i] = 0;
    }
    pdm_fft_q15_1024(fft_re, fft_im);
    pdm_fft_mag2(fft_re, fft_im, PDM_FFT_1024, mag2);

    if (env_mag2_513_out != NULL) {
        for (i = 0; i < PDM_ENV_SPEC_BINS; ++i) {
            env_mag2_513_out[i] = mag2[i];
        }
    }

    /* 4. Speed-adaptive bearing fault frequency lookup (shaft freq in mHz = rpm_x10 * 100 / 6) */
    uint32_t fr_mhz = (rpm_x10 * 5u + 1u) / 3u;
    uint32_t f_ftf_mhz  = (uint32_t)(((uint64_t)fr_mhz * PDM_ORD_FTF_Q16) >> 16);
    uint32_t f_bsf_mhz  = (uint32_t)(((uint64_t)fr_mhz * PDM_ORD_BSF_Q16) >> 16);
    uint32_t f_bpfo_mhz = (uint32_t)(((uint64_t)fr_mhz * PDM_ORD_BPFO_Q16) >> 16);
    uint32_t f_bpfi_mhz = (uint32_t)(((uint64_t)fr_mhz * PDM_ORD_BPFI_Q16) >> 16);

    uint32_t b_ftf  = mhz_to_env_bin(f_ftf_mhz);
    uint32_t b_bsf  = mhz_to_env_bin(f_bsf_mhz);
    uint32_t b_bpfo = mhz_to_env_bin(f_bpfo_mhz);
    uint32_t b_bpfi = mhz_to_env_bin(f_bpfi_mhz);

    /* Sum 1x, 2x, 3x harmonic SNRs (weighted 1.0, 0.75, 0.5) */
    int32_t bpfo_snr = bin_snr_q8(mag2, b_bpfo, adaptive_half_win(b_bpfo))
                     + ((bin_snr_q8(mag2, mhz_to_env_bin(f_bpfo_mhz * 2u), adaptive_half_win(b_bpfo * 2u)) * 3) >> 2)
                     + (bin_snr_q8(mag2, mhz_to_env_bin(f_bpfo_mhz * 3u), adaptive_half_win(b_bpfo * 3u)) >> 1);

    int32_t bpfi_snr = bin_snr_q8(mag2, b_bpfi, adaptive_half_win(b_bpfi))
                     + ((bin_snr_q8(mag2, mhz_to_env_bin(f_bpfi_mhz * 2u), adaptive_half_win(b_bpfi * 2u)) * 3) >> 2)
                     + (bin_snr_q8(mag2, mhz_to_env_bin(f_bpfi_mhz * 3u), adaptive_half_win(b_bpfi * 3u)) >> 1);

    /* Ball defects excite both 1x BSF and strongly 2x BSF (two race impacts per ball spin) */
    int32_t bsf_snr  = bin_snr_q8(mag2, b_bsf, adaptive_half_win(b_bsf))
                     + bin_snr_q8(mag2, mhz_to_env_bin(f_bsf_mhz * 2u), adaptive_half_win(b_bsf * 2u))
                     + (bin_snr_q8(mag2, mhz_to_env_bin(f_bsf_mhz * 3u), adaptive_half_win(b_bsf * 3u)) >> 1);

    int32_t ftf_snr  = bin_snr_q8(mag2, b_ftf, 1u)
                     + (bin_snr_q8(mag2, mhz_to_env_bin(f_ftf_mhz * 2u), 1u) >> 1);

    /* Physical modulation sidebands: BPFI +/- fr (inner race load-zone modulation) */
    uint32_t b_bpfi_m = mhz_to_env_bin(f_bpfi_mhz - fr_mhz);
    uint32_t b_bpfi_p = mhz_to_env_bin(f_bpfi_mhz + fr_mhz);
    int32_t bpfi_sb = (bin_snr_q8(mag2, b_bpfi_m, 2u) + bin_snr_q8(mag2, b_bpfi_p, 2u)) >> 1;

    /* Ball fault sidebands: 2*BSF +/- FTF and BSF +/- FTF */
    uint32_t b_bsf2_m = mhz_to_env_bin(f_bsf_mhz * 2u - f_ftf_mhz);
    uint32_t b_bsf2_p = mhz_to_env_bin(f_bsf_mhz * 2u + f_ftf_mhz);
    int32_t bsf_sb = (bin_snr_q8(mag2, b_bsf2_m, 1u) + bin_snr_q8(mag2, b_bsf2_p, 1u)) >> 1;

    int32_t max_fault_snr = bpfo_snr;
    if (bpfi_snr > max_fault_snr) max_fault_snr = bpfi_snr;
    if (bsf_snr > max_fault_snr)  max_fault_snr = bsf_snr;

    /* Combined fault energy indicator (Q8): blends dominant fault SNR with envelope RMS */
    int32_t env_fault_e = max_fault_snr + (env_rms_q4 >> 1);

    out->bpfo_snr_q8 = bpfo_snr;
    out->bpfi_snr_q8 = bpfi_snr;
    out->bsf_snr_q8 = bsf_snr;
    out->ftf_snr_q8 = ftf_snr;
    out->bpfi_sideband_q8 = bpfi_sb;
    out->bsf_sideband_q8 = bsf_sb;
    out->env_crest_q8 = env_crest_q8;
    out->env_fault_energy_q8 = env_fault_e;
    out->env_rms_q4 = env_rms_q4;
    out->bin_bpfo = (uint16_t)b_bpfo;
    out->bin_bpfi = (uint16_t)b_bpfi;
    out->bin_bsf  = (uint16_t)b_bsf;
    out->bin_ftf  = (uint16_t)b_ftf;
}
