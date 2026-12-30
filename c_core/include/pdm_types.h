/*
 * pdm_types.h - Compile-time bounded fixed-point types and API for C99 predictive maintenance
 * Author: Aasutosh Verma
 * License: MIT
 */
#ifndef PDM_TYPES_H
#define PDM_TYPES_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Sampling and window configuration */
#define PDM_FS_HZ            12800u
#define PDM_RAW_WIN_LEN      4096u   /* 0.32 s at 12.8 kHz */
#define PDM_FFT_1024         1024u
#define PDM_FFT_2048         2048u
#define PDM_ENV_DECIM        4u
#define PDM_ENV_LEN          (PDM_RAW_WIN_LEN / PDM_ENV_DECIM) /* 1024 samples at 3200 Hz */
#define PDM_ENV_FS_HZ        (PDM_FS_HZ / PDM_ENV_DECIM)       /* 3200 Hz */
#define PDM_ENV_SPEC_BINS    (PDM_FFT_1024 / 2u + 1u)          /* 513 bins, df = 3.125 Hz */
#define PDM_RAW_SPEC_BINS    (PDM_FFT_2048 / 2u + 1u)          /* 1025 bins, df = 6.25 Hz */

/* Accelerometer scaling: +/- 16 g mapped to int16_t (-32768..32767) -> 1 g = 2048 LSB */
#define PDM_LSB_PER_G        2048

/*
 * Standard 6205 deep-groove ball bearing geometry orders in Q16 fixed-point:
 *   Nb = 9, Bd = 7.9375 mm, Pd = 39.04 mm, phi = 0 deg
 *   r  = Bd / Pd = 0.2033171106557377
 *   FTF  = 0.5 * (1 - r)         = 0.39834144 -> 26106
 *   BSF  = (Pd / (2*Bd))*(1-r^2) = 2.35742453 -> 154496
 *   BPFO = (Nb / 2) * (1 - r)    = 3.58507300 -> 234951
 *   BPFI = (Nb / 2) * (1 + r)    = 5.41492700 -> 354873
 */
#define PDM_ORD_FTF_Q16      26106u
#define PDM_ORD_BSF_Q16      154496u
#define PDM_ORD_BPFO_Q16     234951u
#define PDM_ORD_BPFI_Q16     354873u

/* ISO 10816-3 Class II (15-75 kW rigid foundation) velocity RMS severity zones */
#define PDM_ISO_ZONE_A       0u  /* < 1.4 mm/s */
#define PDM_ISO_ZONE_B       1u  /* 1.4 - 2.8 mm/s */
#define PDM_ISO_ZONE_C       2u  /* 2.8 - 4.5 mm/s */
#define PDM_ISO_ZONE_D       3u  /* >= 4.5 mm/s */

/* Bearing fault classes */
#define PDM_CLASS_HEALTHY    0u
#define PDM_CLASS_OUTER_RACE 1u
#define PDM_CLASS_INNER_RACE 2u
#define PDM_CLASS_BALL_FAULT 3u
#define PDM_NUM_CLASSES      4u
#define PDM_NUM_FEATURES     12u

/* Single failure threshold: Health Index <= 200 means the bearing has failed */
#define PDM_HI_FAIL_TH       200

/* Alarm state machine levels */
#define PDM_ALARM_NORMAL     0u
#define PDM_ALARM_WATCH      1u
#define PDM_ALARM_WARNING    2u
#define PDM_ALARM_CRITICAL   3u

/* RUL history buffer length (compile-time bounded) */
#define PDM_RUL_HIST_MAX     64u
#define PDM_RUL_MED_LEN      6u    /* Causal median window for the RUL degradation indicator */

typedef struct {
    int32_t  mean_lsb;
    int32_t  rms_q4;             /* RMS in Q4 LSB (16 = 1.0 LSB) */
    int32_t  peak_abs;           /* Peak |x - mean| in LSB */
    int32_t  crest_factor_q8;    /* Peak / RMS in Q8 (256 = 1.0) */
    int32_t  skewness_q8;        /* 3rd standardized moment in Q8 */
    int32_t  kurtosis_q8;        /* 4th standardized moment in Q8 (Gaussian ~ 768) */
    int32_t  vel_rms_um_s;       /* ISO 10816-3 velocity RMS in um/s (10-1000 Hz) */
    uint32_t iso_zone;           /* PDM_ISO_ZONE_A..D */
    uint32_t band_low_e;         /* 10-500 Hz spectrum energy */
    uint32_t band_mid_e;         /* 500-2500 Hz spectrum energy */
    uint32_t band_high_e;        /* 2500-5000 Hz resonance band energy */
    int32_t  high_band_ratio_q8; /* Resonance energy / total energy in Q8 */
    int32_t  spectral_kurt_q8;   /* Spectral kurtosis proxy in resonance band in Q8 */
} pdm_vib_features_t;

typedef struct {
    int32_t  bpfo_snr_q8;        /* 1x+2x+3x BPFO harmonic peak-to-floor SNR (Q8) */
    int32_t  bpfi_snr_q8;        /* 1x+2x+3x BPFI harmonic peak-to-floor SNR (Q8) */
    int32_t  bsf_snr_q8;         /* 1x+2x+3x BSF & 2*BSF peak-to-floor SNR (Q8) */
    int32_t  ftf_snr_q8;         /* 1x+2x FTF peak-to-floor SNR (Q8) */
    int32_t  bpfi_sideband_q8;   /* BPFI +/- fr sideband SNR (Q8) */
    int32_t  bsf_sideband_q8;    /* BSF +/- FTF sideband SNR (Q8) */
    int32_t  env_crest_q8;       /* Crest factor of decimated envelope (Q8) */
    int32_t  env_fault_energy_q8;/* Combined fault harmonic energy metric (Q8) */
    int32_t  env_rms_q4;         /* Envelope RMS before auto-gain (Q4 LSB) */
    uint16_t bin_bpfo;           /* Expected 1x BPFO bin at current RPM */
    uint16_t bin_bpfi;           /* Expected 1x BPFI bin at current RPM */
    uint16_t bin_bsf;            /* Expected 1x BSF bin at current RPM */
    uint16_t bin_ftf;            /* Expected 1x FTF bin at current RPM */
} pdm_env_result_t;

typedef struct {
    int32_t  features[PDM_NUM_FEATURES];
    int32_t  logits[PDM_NUM_CLASSES];
    int32_t  probs_permille[PDM_NUM_CLASSES]; /* 0..1000 */
    uint32_t pred_class;
    int32_t  confidence_permille;             /* 0..1000 */
} pdm_class_result_t;

typedef struct {
    pdm_vib_features_t vib;
    pdm_env_result_t   env;
    pdm_class_result_t cls;
} pdm_window_result_t;

typedef struct {
    int32_t  ewma_fault_q8;
    int32_t  health_index;       /* 0..1000 (1000 = healthy, <=200 = failure) */
    uint32_t alarm_state;        /* PDM_ALARM_NORMAL..CRITICAL */
    uint32_t consec_high;        /* Escalation hysteresis counter */
    uint32_t consec_low;         /* De-escalation hysteresis counter */
    uint32_t sample_count;
    uint32_t hist_len;
    uint32_t hist_idx;
    int32_t  hist_t_h[PDM_RUL_HIST_MAX];   /* Timestamp in hours (Q4, i.e. 1/16 h) */
    int32_t  hist_d_q8[PDM_RUL_HIST_MAX];  /* Median-smoothed log2(envelope RMS) in Q8, since Watch onset */
    int32_t  med_buf[PDM_RUL_MED_LEN];     /* Last raw log2(envelope RMS) values (Q8) for causal median */
    uint32_t med_len;
    uint32_t med_idx;
    uint32_t onset_active;                /* 1 once a Watch (or higher) alarm has been confirmed */
    int32_t  published_rul_h;              /* Last published RUL (-1 = none yet) */
} pdm_rul_state_t;

typedef struct {
    int32_t  health_index;       /* 0..1000 */
    uint32_t alarm_state;        /* PDM_ALARM_NORMAL..CRITICAL */
    int32_t  rul_est_h;          /* Estimated remaining useful life in hours (-1 if healthy/flat) */
    int32_t  rul_low_h;          /* Lower confidence bound in hours */
    int32_t  rul_high_h;         /* Upper confidence bound in hours */
    int32_t  trend_slope_q8;     /* Fitted degradation slope (Q8 per day) */
} pdm_rul_output_t;

typedef struct {
    uint32_t p50_ns;
    uint32_t mean_ns;
    uint32_t p99_ns;
    uint32_t min_ns;
    uint32_t max_ns;
} pdm_latency_stats_t;

/* Integer math helper (exact 64-bit integer square root, no libm) */
uint32_t pdm_isqrt64(uint64_t x);

/* fft_q15.c */
void pdm_apply_hann_1024(const int16_t *in, int16_t *out);
void pdm_apply_hann_2048(const int16_t *in, int16_t *out);
void pdm_fft_q15_1024(int16_t *re, int16_t *im);
void pdm_fft_q15_2048(int16_t *re, int16_t *im);
void pdm_fft_mag2(const int16_t *re, const int16_t *im, uint32_t n_fft, uint32_t *mag2_out);

/* vib_features.c */
void pdm_compute_vib_features(
    const int16_t *raw,
    uint32_t n_samples,
    const uint32_t *raw_mag2_2048,
    pdm_vib_features_t *out
);

/* envelope.c */
void pdm_compute_envelope(
    const int16_t *raw_4096,
    uint32_t rpm_x10,
    pdm_env_result_t *out,
    uint32_t *env_mag2_513_out,  /* optional, may be NULL */
    int16_t *env_sig_1024_out    /* optional, may be NULL */
);

/* fault_classifier.c */
void pdm_extract_feature_vec(
    const pdm_vib_features_t *vib,
    const pdm_env_result_t *env,
    int32_t features_out[PDM_NUM_FEATURES]
);
void pdm_classify_features(
    const int32_t features[PDM_NUM_FEATURES],
    pdm_class_result_t *out
);

/* health_rul.c */
void pdm_rul_init(pdm_rul_state_t *st);
void pdm_rul_step(
    pdm_rul_state_t *st,
    int32_t t_hours_q4,
    const pdm_vib_features_t *vib,
    const pdm_env_result_t *env,
    uint32_t pred_class,
    pdm_rul_output_t *out
);

/* Full single-window pipeline */
void pdm_process_window(
    const int16_t *raw_4096,
    uint32_t rpm_x10,
    pdm_window_result_t *out,
    uint32_t *raw_mag2_1025_out, /* optional, may be NULL */
    uint32_t *env_mag2_513_out   /* optional, may be NULL */
);

#ifdef __cplusplus
}
#endif

#endif /* PDM_TYPES_H */
