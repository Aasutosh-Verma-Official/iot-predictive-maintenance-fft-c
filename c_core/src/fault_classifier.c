/*
 * fault_classifier.c - Zero-float integer bearing fault classifier (4 classes)
 * Author: Aasutosh Verma
 * License: MIT
 */
#include "pdm_types.h"
#include "pdm_model_weights.h"

/* 65-entry Q15 LUT for exp(-x) on x in [0, 8], step = 0.125 (32 in Q8) */
static const uint16_t k_exp_neg_q15[65] = {
    32767, 28917, 25519, 22520, 19874, 17539, 15478, 13659, 12054, 10638, 9388, 8285, 7311, 6452, 5694, 5025, 4435, 3913, 3454, 3048, 2690, 2374, 2095, 1849, 1631, 1440, 1271, 1121, 989, 873, 771, 680, 600, 530, 467, 412, 364, 321, 283, 250, 221, 195, 172, 152, 134, 118, 104, 92, 81, 72, 63, 56, 49, 43, 38, 34, 30, 26, 23, 21, 18, 16, 14, 12, 11
};

/* Approximate exp(-dx_q8 / 256.0) in Q15 for dx_q8 >= 0 */
static uint32_t exp_neg_q8_to_q15(int32_t dx_q8)
{
    if (dx_q8 <= 0) return 32767u;
    if (dx_q8 >= 2048) return 0u; /* x >= 8.0 */
    uint32_t idx = (uint32_t)dx_q8 >> 5; /* / 32 */
    uint32_t frac = (uint32_t)dx_q8 & 31u;
    uint32_t y0 = (uint32_t)k_exp_neg_q15[idx];
    uint32_t y1 = (uint32_t)k_exp_neg_q15[idx + 1u];
    return y0 - (((y0 - y1) * frac) >> 5);
}

void pdm_extract_feature_vec(
    const pdm_vib_features_t *vib,
    const pdm_env_result_t *env,
    int32_t features_out[PDM_NUM_FEATURES]
)
{
    features_out[0]  = env->bpfo_snr_q8;
    features_out[1]  = env->bpfi_snr_q8;
    features_out[2]  = env->bsf_snr_q8;
    features_out[3]  = env->ftf_snr_q8;
    features_out[4]  = env->bpfi_sideband_q8;
    features_out[5]  = env->bsf_sideband_q8;
    features_out[6]  = env->env_crest_q8;
    features_out[7]  = vib->kurtosis_q8;
    features_out[8]  = vib->crest_factor_q8;
    features_out[9]  = vib->high_band_ratio_q8;
    features_out[10] = vib->spectral_kurt_q8;
    features_out[11] = vib->rms_q4;
}

void pdm_classify_features(
    const int32_t features[PDM_NUM_FEATURES],
    pdm_class_result_t *out
)
{
    uint32_t c, j;
    int32_t max_logit = -2147483647;
    uint32_t best_c = 0;

    for (j = 0; j < PDM_NUM_FEATURES; ++j) {
        out->features[j] = features[j];
    }

    for (c = 0; c < PDM_NUM_CLASSES; ++c) {
        int64_t acc = (int64_t)k_pdm_cls_bias[c];
        for (j = 0; j < PDM_NUM_FEATURES; ++j) {
            acc += ((int64_t)k_pdm_cls_weights[c][j] * (int64_t)features[j]) >> 8;
        }
        if (acc > 2147483647LL) acc = 2147483647LL;
        if (acc < -2147483647LL) acc = -2147483647LL;
        out->logits[c] = (int32_t)acc;
        if (out->logits[c] > max_logit) {
            max_logit = out->logits[c];
            best_c = c;
        }
    }

    /* Integer softmax probabilities in permille (0..1000); logits are Q8 */
    uint32_t exps[PDM_NUM_CLASSES];
    uint32_t sum_exp = 0;
    for (c = 0; c < PDM_NUM_CLASSES; ++c) {
        int32_t diff = max_logit - out->logits[c];
        exps[c] = exp_neg_q8_to_q15(diff);
        sum_exp += exps[c];
    }
    if (sum_exp == 0u) sum_exp = 1u;

    for (c = 0; c < PDM_NUM_CLASSES; ++c) {
        out->probs_permille[c] = (int32_t)(((uint64_t)exps[c] * 1000ULL + (sum_exp >> 1)) / (uint64_t)sum_exp);
    }

    out->pred_class = best_c;
    out->confidence_permille = out->probs_permille[best_c];
}
