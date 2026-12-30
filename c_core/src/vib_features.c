/*
 * vib_features.c - Fixed-point time-domain vibration features, ISO 10816 velocity RMS, and band energies
 * Author: Aasutosh Verma
 * License: MIT
 */
#include "pdm_types.h"

void pdm_compute_vib_features(
    const int16_t *raw,
    uint32_t n_samples,
    const uint32_t *raw_mag2_2048,
    pdm_vib_features_t *out
)
{
    uint32_t i;
    int64_t sum = 0;
    int32_t mean = 0;
    uint64_t sum_sq = 0;
    int64_t sum_c3 = 0;
    uint64_t sum_c4 = 0;
    int32_t peak = 0;

    if (n_samples == 0) {
        return;
    }

    for (i = 0; i < n_samples; ++i) {
        sum += (int64_t)raw[i];
    }
    mean = (int32_t)(sum / (int64_t)n_samples);

    for (i = 0; i < n_samples; ++i) {
        int32_t d = (int32_t)raw[i] - mean;
        int32_t ad = (d >= 0) ? d : -d;
        if (ad > peak) {
            peak = ad;
        }
        uint64_t d2 = (uint64_t)((int64_t)d * (int64_t)d);
        sum_sq += d2;
    }

    /* RMS in Q4 LSB: sqrt((sum_sq << 8) / n_samples) */
    uint64_t mean_sq_q8 = (sum_sq << 8) / (uint64_t)n_samples;
    int32_t rms_q4 = (int32_t)pdm_isqrt64(mean_sq_q8);
    int32_t rms_q0 = (rms_q4 + 8) >> 4;
    if (rms_q0 < 1) {
        rms_q0 = 1;
    }

    /* Compute normalized 3rd and 4th central moments using Q4 scaling to avoid uint64 overflow */
    for (i = 0; i < n_samples; ++i) {
        int32_t d = (int32_t)raw[i] - mean;
        /* z_q4 = (d << 4) / rms_q0 */
        int64_t z_q4 = ((int64_t)d * 16LL) / (int64_t)rms_q0;
        if (z_q4 > 256) z_q4 = 256;
        if (z_q4 < -256) z_q4 = -256;
        int64_t z2 = z_q4 * z_q4; /* Q8 */
        int64_t z3 = (z2 * z_q4) >> 4; /* Q8 */
        uint64_t z4 = (uint64_t)((z2 * z2) >> 8); /* Q8 */
        sum_c3 += z3;
        sum_c4 += z4;
    }

    int32_t crest_q8 = (rms_q4 > 0) ? (int32_t)(((int64_t)peak << 12) / (int64_t)rms_q4) : 256;
    int32_t skew_q8 = (int32_t)(sum_c3 / (int64_t)n_samples);
    int32_t kurt_q8 = (int32_t)(sum_c4 / (uint64_t)n_samples);

    /*
     * ISO 10816-3 velocity RMS (10 Hz - 1000 Hz) via fixed-point leaky integration:
     *   1 LSB = (9.80665 m/s^2) / 2048 = 4788.403 um/s^2
     *   dt    = 1 / 12800 s
     *   dv per LSB = 4788.403 / 12800 = 0.374094 um/s -> in Q16: 24517
     *   10 Hz high-pass pole: alpha_hp = exp(-2*pi*10/12800) = 0.995103 -> Q15: 32607
     *   1000 Hz low-pass pole: beta_lp = 1 - exp(-2*pi*1000/12800) = 0.3879 -> Q15: 12711
     */
    int64_t vel_q16 = 0;
    int64_t lp_q16 = 0;
    uint64_t vel_sq_sum = 0;
    uint32_t warmup = (n_samples > 256u) ? 256u : 0u;

    for (i = 0; i < n_samples; ++i) {
        int32_t d = (int32_t)raw[i] - mean;
        /* Leaky integration (implements 10 Hz high-pass + integration in one step) */
        vel_q16 = ((vel_q16 * 32607LL) >> 15) + (int64_t)d * 24517LL;
        /* 1000 Hz 1st-order low-pass */
        lp_q16 += ((vel_q16 - lp_q16) * 12711LL) >> 15;
        if (i >= warmup) {
            int64_t v_um_s = lp_q16 >> 16;
            vel_sq_sum += (uint64_t)(v_um_s * v_um_s);
        }
    }

    uint32_t vel_count = n_samples - warmup;
    int32_t vel_rms_um_s = (vel_count > 0) ? (int32_t)pdm_isqrt64(vel_sq_sum / (uint64_t)vel_count) : 0;

    uint32_t iso_zone;
    if (vel_rms_um_s < 1400) {
        iso_zone = PDM_ISO_ZONE_A;
    } else if (vel_rms_um_s < 2800) {
        iso_zone = PDM_ISO_ZONE_B;
    } else if (vel_rms_um_s < 4500) {
        iso_zone = PDM_ISO_ZONE_C;
    } else {
        iso_zone = PDM_ISO_ZONE_D;
    }

    /* Raw spectrum band energies (df = 6.25 Hz for N=2048 at 12.8 kHz) */
    uint32_t band_low = 0;
    uint32_t band_mid = 0;
    uint32_t band_high = 0;
    int32_t high_ratio_q8 = 0;
    int32_t spec_kurt_q8 = 256;

    if (raw_mag2_2048 != NULL) {
        uint32_t k;
        /* Low: 12.5..500 Hz -> bins 2..80 */
        for (k = 2; k <= 80; ++k) {
            band_low += raw_mag2_2048[k];
        }
        /* Mid: 506..2500 Hz -> bins 81..400 */
        for (k = 81; k <= 400; ++k) {
            band_mid += raw_mag2_2048[k];
        }
        /* High / structural resonance: 2506..5000 Hz -> bins 401..800 */
        uint64_t sum_p = 0;
        uint64_t sum_p2 = 0;
        uint32_t high_bins = 400u;
        for (k = 401; k <= 800; ++k) {
            uint32_t p = raw_mag2_2048[k];
            band_high += p;
            sum_p += (uint64_t)p;
            /* Scale down slightly before squaring to prevent uint64 overflow */
            uint64_t ps = (uint64_t)(p >> 4);
            sum_p2 += ps * ps;
        }
        uint64_t total_e = (uint64_t)band_low + (uint64_t)band_mid + (uint64_t)band_high + 1ULL;
        high_ratio_q8 = (int32_t)(((uint64_t)band_high << 8) / total_e);

        /* Spectral kurtosis proxy: (E[P^2] / E[P]^2) in Q8 across resonance band */
        uint64_t mean_p = (sum_p >> 4) / (uint64_t)high_bins;
        if (mean_p > 0) {
            uint64_t mean_p2 = sum_p2 / (uint64_t)high_bins;
            uint64_t denom = mean_p * mean_p;
            uint64_t sk = (denom > 0) ? ((mean_p2 << 8) / denom) : 256ULL;
            if (sk > 16384ULL) sk = 16384ULL;
            spec_kurt_q8 = (int32_t)sk;
        }
    }

    out->mean_lsb = mean;
    out->rms_q4 = rms_q4;
    out->peak_abs = peak;
    out->crest_factor_q8 = crest_q8;
    out->skewness_q8 = skew_q8;
    out->kurtosis_q8 = kurt_q8;
    out->vel_rms_um_s = vel_rms_um_s;
    out->iso_zone = iso_zone;
    out->band_low_e = band_low;
    out->band_mid_e = band_mid;
    out->band_high_e = band_high;
    out->high_band_ratio_q8 = high_ratio_q8;
    out->spectral_kurt_q8 = spec_kurt_q8;
}
