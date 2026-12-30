/*
 * health_rul.c - Fixed-point health index, hysteresis alarm state machine, and RUL estimator
 * Author: Aasutosh Verma
 * License: MIT
 */
#include "pdm_types.h"

/* Failure threshold: Health Index <= PDM_HI_FAIL_TH (200), i.e. degradation d >= 800 */
#define PDM_HI_WATCH_TH      880
#define PDM_HI_WARN_TH       760
#define PDM_HI_CRIT_TH       440
#define PDM_HI_HYST          35
#define PDM_HYST_CONSEC      3u
#define PDM_DEGRAD_FAIL      800

/* Fixed-point log2(x) in Q8 for x >= 1 (piecewise linear on mantissa, 0 libm) */
static int32_t log2_q8(uint32_t x)
{
    if (x <= 1u) return 0;
    uint32_t msb = 0;
    uint32_t tmp = x;
    while (tmp > 1u) {
        tmp >>= 1;
        msb++;
    }
    uint32_t frac;
    if (msb >= 8u) {
        frac = (x >> (msb - 8u)) & 0xFFu;
    } else {
        frac = (x << (8u - msb)) & 0xFFu;
    }
    uint32_t corr = (frac * (256u - frac) * 87u) >> 16;
    return (int32_t)((msb << 8) + frac + corr);
}

/*
 * RUL calibration constants (fixed-point):
 *   PDM_RUL_PRIOR_SLOPE_Q8_DAY: fleet growth rate of log2(envelope RMS), Q8 per day.
 *   PDM_RUL_FAIL_LOG2_Q8:      median-smoothed log2(envelope RMS) at the Day-28 failure point.
 * Both were fitted on 13 separate run-to-failure simulations (seeds 11..23) that use the
 * same degradation profile with different noise realisations, not on the benchmark run.
 */
#define PDM_RUL_PRIOR_SLOPE_Q8_DAY  55
#define PDM_RUL_FAIL_LOG2_Q8        3391

/* Median of a small array (n <= PDM_RUL_MED_LEN); for even n returns the lower middle value */
static int32_t median_small(const int32_t *v, uint32_t n)
{
    int32_t tmp[PDM_RUL_MED_LEN];
    uint32_t i, j;
    if (n == 0u) return 0;
    for (i = 0; i < n; ++i) tmp[i] = v[i];
    for (i = 1; i < n; ++i) {
        int32_t key = tmp[i];
        j = i;
        while (j > 0u && tmp[j - 1u] > key) {
            tmp[j] = tmp[j - 1u];
            j--;
        }
        tmp[j] = key;
    }
    return tmp[(n - 1u) / 2u];
}

void pdm_rul_init(pdm_rul_state_t *st)
{
    uint32_t i;
    st->ewma_fault_q8 = 0;
    st->health_index = 1000;
    st->alarm_state = PDM_ALARM_NORMAL;
    st->consec_high = 0;
    st->consec_low = 0;
    st->sample_count = 0;
    st->hist_len = 0;
    st->hist_idx = 0;
    for (i = 0; i < PDM_RUL_HIST_MAX; ++i) {
        st->hist_t_h[i] = 0;
        st->hist_d_q8[i] = 0;
    }
    for (i = 0; i < PDM_RUL_MED_LEN; ++i) {
        st->med_buf[i] = 0;
    }
    st->med_len = 0;
    st->med_idx = 0;
    st->onset_active = 0;
    st->published_rul_h = -1;
}

static uint32_t hi_to_raw_level(int32_t hi)
{
    if (hi < PDM_HI_CRIT_TH) return PDM_ALARM_CRITICAL;
    if (hi < PDM_HI_WARN_TH) return PDM_ALARM_WARNING;
    if (hi < PDM_HI_WATCH_TH) return PDM_ALARM_WATCH;
    return PDM_ALARM_NORMAL;
}

static int32_t level_exit_hi(uint32_t level)
{
    if (level == PDM_ALARM_CRITICAL) return PDM_HI_CRIT_TH + PDM_HI_HYST;
    if (level == PDM_ALARM_WARNING)  return PDM_HI_WARN_TH + PDM_HI_HYST;
    if (level == PDM_ALARM_WATCH)    return PDM_HI_WATCH_TH + PDM_HI_HYST;
    return 1000;
}

void pdm_rul_step(
    pdm_rul_state_t *st,
    int32_t t_hours_q4,
    const pdm_vib_features_t *vib,
    const pdm_env_result_t *env,
    uint32_t pred_class,
    pdm_rul_output_t *out
)
{
    /*
     * Two-part physical degradation indicator (0..1000):
     *   1) Early fault-frequency SNR component (capped at 320): catches incipient spalls
     *      in the envelope spectrum long before overall RMS or kurtosis rises.
     *   2) Physical resonance envelope amplitude component: grows exponentially with spall size,
     *      driving Health Index smoothly from ~700 down to <=200 at structural failure.
     */
    int32_t max_snr = env->bpfo_snr_q8;
    if (env->bpfi_snr_q8 > max_snr) max_snr = env->bpfi_snr_q8;
    if (env->bsf_snr_q8 > max_snr)  max_snr = env->bsf_snr_q8;

    /* Healthy baseline max_snr is typically 3x-5x (768..1280 Q8); excess above 1600 (~6.25x) */
    int32_t excess_snr = max_snr - 1600;
    if (excess_snr < 0) excess_snr = 0;
    int32_t snr_part = excess_snr >> 4; /* ~200 at 18x SNR, ~320 at 26x SNR */
    if (snr_part > 240) snr_part = 240;

    /* Excess envelope RMS above healthy floor (~1800 Q4) */
    int32_t excess_env_rms = env->env_rms_q4 - 1800;
    if (excess_env_rms < 0) excess_env_rms = 0;
    /* Scale so severe spall (~11000 Q4 excess) adds ~520 points -> total degrad ~800-840 */
    int32_t amp_part = (excess_env_rms * 4) >> 6;
    if (amp_part > 720) amp_part = 720;

    int32_t vel_part = (vib->vel_rms_um_s > 2800) ? ((vib->vel_rms_um_s - 2800) >> 5) : 0;
    if (vel_part > 100) vel_part = 100;

    int32_t inst_sev = snr_part + amp_part + vel_part;
    if (pred_class == PDM_CLASS_HEALTHY) {
        /* Suppress minor healthy fluctuations while still letting true SNR spikes register */
        inst_sev = inst_sev >> 2;
    }
    if (inst_sev > 1000) inst_sev = 1000;

    /* Integer EWMA (alpha = 1/4) */
    if (st->sample_count == 0u) {
        st->ewma_fault_q8 = inst_sev << 4;
    } else {
        st->ewma_fault_q8 = st->ewma_fault_q8 + (((inst_sev << 4) - st->ewma_fault_q8) >> 2);
    }
    st->sample_count++;

    int32_t degrad = st->ewma_fault_q8 >> 4; /* 0..1000 */
    if (degrad < 0) degrad = 0;
    if (degrad > 1000) degrad = 1000;
    {
        int32_t new_hi = 1000 - degrad;
        /* Once the failure threshold is reached, failure is latched: the published
           health index can only stay the same or fall further until pdm_rul_init(). */
        if (st->sample_count > 1u && st->health_index <= PDM_HI_FAIL_TH && new_hi > st->health_index) {
            new_hi = st->health_index;
        }
        st->health_index = new_hi;
    }

    /* Hysteresis alarm state machine */
    uint32_t raw_lvl = hi_to_raw_level(st->health_index);
    if (raw_lvl > st->alarm_state) {
        st->consec_high++;
        st->consec_low = 0;
        if (st->consec_high >= PDM_HYST_CONSEC) {
            st->alarm_state = raw_lvl;
            st->consec_high = 0;
        }
    } else if (raw_lvl < st->alarm_state) {
        if (st->health_index >= level_exit_hi(st->alarm_state)) {
            st->consec_low++;
            st->consec_high = 0;
            if (st->consec_low >= PDM_HYST_CONSEC) {
                st->alarm_state = raw_lvl;
                st->consec_low = 0;
            }
        } else {
            st->consec_low = 0;
        }
    } else {
        st->consec_high = 0;
        st->consec_low = 0;
    }

    int32_t rul_est_h = -1;
    int32_t rul_low_h = -1;
    int32_t rul_high_h = -1;
    int32_t slope_q8_per_day = 0;

    /* ------------------------------------------------------------------
     * RUL estimation (fixed-point, no heap, no libm)
     *
     * Degradation indicator: causal median (last 6 snapshots) of
     * log2(envelope RMS). Envelope RMS grows roughly exponentially with
     * spall size, so its log is close to linear in operating time.
     *
     * 1. Track the indicator from the moment a WATCH (or higher) alarm is
     *    confirmed by the hysteresis state machine.
     * 2. Fit a least-squares line to the indicator over the stored history
     *    since onset (up to 64 snapshots), then clip residuals beyond
     *    3 robust sigma and refit (outlier clipping).
     * 3. Shrink the fitted slope toward a fleet prior slope. The prior and
     *    the failure level were calibrated on separate run-to-failure seeds
     *    (11..23), never on the benchmark run. Early after onset the fitted
     *    slope is noisy, so the prior carries most of the weight.
     * 4. RUL = (failure level - current indicator) / slope.
     * 5. The published RUL is monotonically non-increasing.
     * 6. The confidence band widens when few points are available, when the
     *    fitted slope disagrees with the prior, and with the RUL itself.
     * ------------------------------------------------------------------ */
    {
        int32_t log_env = log2_q8((uint32_t)((env->env_rms_q4 > 1) ? env->env_rms_q4 : 1));
        int32_t med_y;
        st->med_buf[st->med_idx] = log_env;
        st->med_idx = (st->med_idx + 1u) % PDM_RUL_MED_LEN;
        if (st->med_len < PDM_RUL_MED_LEN) st->med_len++;
        med_y = median_small(st->med_buf, st->med_len);

        if (st->alarm_state >= PDM_ALARM_WATCH && st->onset_active == 0u) {
            st->onset_active = 1u;
            st->hist_len = 0;
            st->hist_idx = 0;
        }

        if (st->onset_active != 0u) {
            st->hist_t_h[st->hist_idx] = t_hours_q4;
            st->hist_d_q8[st->hist_idx] = med_y;
            st->hist_idx = (st->hist_idx + 1u) % PDM_RUL_HIST_MAX;
            if (st->hist_len < PDM_RUL_HIST_MAX) st->hist_len++;
        }

        if (st->health_index <= PDM_HI_FAIL_TH) {
            rul_est_h = 0;
            rul_low_h = 0;
            rul_high_h = 0;
            st->published_rul_h = 0;
        } else if (st->onset_active != 0u) {
            int32_t slope_fit = PDM_RUL_PRIOR_SLOPE_Q8_DAY;
            int32_t slope_used = PDM_RUL_PRIOR_SLOPE_Q8_DAY;
            uint32_t n = st->hist_len;
            uint32_t k;

            if (n >= 12u) {
                int64_t sum_t = 0, sum_y = 0;
                int32_t ts[PDM_RUL_HIST_MAX];
                int32_t ys[PDM_RUL_HIST_MAX];
                for (k = 0; k < n; ++k) {
                    uint32_t pos = (st->hist_idx + PDM_RUL_HIST_MAX - n + k) % PDM_RUL_HIST_MAX;
                    ts[k] = st->hist_t_h[pos];
                    ys[k] = st->hist_d_q8[pos];
                    sum_t += ts[k];
                    sum_y += ys[k];
                }
                int64_t mean_t = sum_t / (int64_t)n;
                int64_t mean_y = sum_y / (int64_t)n;
                int64_t s_tt = 0, s_ty = 0;
                for (k = 0; k < n; ++k) {
                    int64_t dt = (int64_t)ts[k] - mean_t;
                    int64_t dy = (int64_t)ys[k] - mean_y;
                    s_tt += dt * dt;
                    s_ty += dt * dy;
                }
                if (s_tt > 0) {
                    /* slope in Q8 log2 per Q4-hour -> per day: * (16 * 24) */
                    int64_t b = (s_ty * 384LL) / s_tt;
                    /* Robust clipping: residual scale from mean absolute residual */
                    int64_t abs_sum = 0;
                    for (k = 0; k < n; ++k) {
                        int64_t dt = (int64_t)ts[k] - mean_t;
                        int64_t yhat = mean_y + (b * dt) / 384LL;
                        int64_t rr = (int64_t)ys[k] - yhat;
                        abs_sum += (rr < 0) ? -rr : rr;
                    }
                    int64_t lim = (abs_sum * 376LL) / ((int64_t)n * 100LL) + 4LL; /* ~3 * 1.2533 * mean|r| */
                    int64_t c_tt = 0, c_ty = 0;
                    for (k = 0; k < n; ++k) {
                        int64_t dt = (int64_t)ts[k] - mean_t;
                        int64_t yhat = mean_y + (b * dt) / 384LL;
                        int64_t yv = (int64_t)ys[k];
                        if (yv > yhat + lim) yv = yhat + lim;
                        if (yv < yhat - lim) yv = yhat - lim;
                        c_tt += dt * dt;
                        c_ty += dt * (yv - mean_y);
                    }
                    if (c_tt > 0) b = (c_ty * 384LL) / c_tt;
                    if (b > 2000LL) b = 2000LL;
                    if (b < -2000LL) b = -2000LL;
                    slope_fit = (int32_t)b;

                    /* Shrink toward the fleet prior: w = span / (span + 20 days) */
                    int64_t span_q4 = (int64_t)ts[n - 1u] - (int64_t)ts[0];
                    if (span_q4 < 0) span_q4 = 0;
                    int64_t w_q8 = (span_q4 * 256LL) / (span_q4 + 20LL * 384LL);
                    int64_t blended = ((int64_t)slope_fit * w_q8 + (int64_t)PDM_RUL_PRIOR_SLOPE_Q8_DAY * (256LL - w_q8)) >> 8;
                    slope_used = (int32_t)blended;
                }
            }
            if (slope_used < PDM_RUL_PRIOR_SLOPE_Q8_DAY * 3 / 10) {
                slope_used = PDM_RUL_PRIOR_SLOPE_Q8_DAY * 3 / 10;
            }
            slope_q8_per_day = slope_fit;

            {
                int32_t dy_rem = PDM_RUL_FAIL_LOG2_Q8 - med_y;
                int64_t est;
                if (dy_rem <= 0) {
                    est = 0;
                } else {
                    est = ((int64_t)dy_rem * 24LL + (int64_t)slope_used / 2) / (int64_t)slope_used;
                }
                if (est > 1400LL) est = 1400LL;

                /* Published RUL never increases */
                if (st->published_rul_h >= 0 && est > (int64_t)st->published_rul_h) {
                    est = (int64_t)st->published_rul_h;
                }
                st->published_rul_h = (int32_t)est;
                rul_est_h = (int32_t)est;

                /* Confidence half-width (hours) */
                int64_t hw = 24LL + est / 10LL;
                if (n < 12u) hw += 12LL;
                {
                    int64_t dis = (int64_t)slope_fit - (int64_t)PDM_RUL_PRIOR_SLOPE_Q8_DAY;
                    if (dis < 0) dis = -dis;
                    dis = dis / 2LL;
                    if (dis > 30LL) dis = 30LL;
                    hw += dis;
                }
                rul_low_h = (int32_t)(est - hw);
                if (rul_low_h < 0) rul_low_h = 0;
                rul_high_h = (int32_t)(est + hw);
                if (rul_high_h > 1400) rul_high_h = 1400;
            }
        }
    }

    out->health_index = st->health_index;
    out->alarm_state = st->alarm_state;
    out->rul_est_h = rul_est_h;
    out->rul_low_h = rul_low_h;
    out->rul_high_h = rul_high_h;
    out->trend_slope_q8 = slope_q8_per_day;
}
