// SPDX-License-Identifier: MIT
// Fused PS5 gfx1013 Wave64 GDN Vulkan pipeline dispatch hooks + Zero-Node Canonical-32 Multi-Chunk Prefill wrappers.
#include "qwen_gdn_fused_spv.h"
#include "expert_routing_policy.h"
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>

vk_subbuffer _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(
    const ggml_backend_vk_context * ctx, const ggml_tensor * t, bool allow_misaligned)
    asm("_Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb");

void _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(
    ggml_backend_vk_context * ctx, vk_pipeline & pipeline, uint32_t n)
    asm("_Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj");

void __real__Z15ggml_vk_upscaleP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorPS6_(
    ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_tensor * src0, ggml_tensor * dst)
    asm("__real__Z15ggml_vk_upscaleP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorPS6_");

void __wrap__Z15ggml_vk_upscaleP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorPS6_(
    ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_tensor * src0, ggml_tensor * dst)
    asm("__wrap__Z15ggml_vk_upscaleP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorPS6_");

void __real__Z15ggml_vk_mul_matP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi(
    ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_cgraph * cgraph, int node_idx)
    asm("__real__Z15ggml_vk_mul_matP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi");

void __wrap__Z15ggml_vk_mul_matP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi(
    ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_cgraph * cgraph, int node_idx)
    asm("__wrap__Z15ggml_vk_mul_matP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi");

void __real__Z18ggml_vk_mul_mat_idP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi(
    ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_cgraph * cgraph, int node_idx)
    asm("__real__Z18ggml_vk_mul_mat_idP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi");

void __wrap__Z18ggml_vk_mul_mat_idP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi(
    ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_cgraph * cgraph, int node_idx)
    asm("__wrap__Z18ggml_vk_mul_mat_idP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi");

void __real__Z18ggml_vk_flash_attnP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorS8_S8_S8_S8_PS6_(
    ggml_backend_vk_context * ctx, vk_context & subctx,
    const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v,
    const ggml_tensor * mask, const ggml_tensor * sinks, ggml_tensor * dst)
    asm("__real__Z18ggml_vk_flash_attnP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorS8_S8_S8_S8_PS6_");

void __wrap__Z18ggml_vk_flash_attnP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorS8_S8_S8_S8_PS6_(
    ggml_backend_vk_context * ctx, vk_context & subctx,
    const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v,
    const ggml_tensor * mask, const ggml_tensor * sinks, ggml_tensor * dst)
    asm("__wrap__Z18ggml_vk_flash_attnP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorS8_S8_S8_S8_PS6_");

void __real__Z16ggml_vk_topk_moeP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEP11ggml_cgraphi(
    ggml_backend_vk_context * ctx, vk_context & subctx, ggml_cgraph * cgraph, int node_idx)
    asm("__real__Z16ggml_vk_topk_moeP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEP11ggml_cgraphi");

void __wrap__Z16ggml_vk_topk_moeP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEP11ggml_cgraphi(
    ggml_backend_vk_context * ctx, vk_context & subctx, ggml_cgraph * cgraph, int node_idx)
    asm("__wrap__Z16ggml_vk_topk_moeP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEP11ggml_cgraphi");

void __real__Z22ggml_vk_wait_for_fenceP23ggml_backend_vk_context(ggml_backend_vk_context * ctx)
    asm("__real__Z22ggml_vk_wait_for_fenceP23ggml_backend_vk_context");

void __wrap__Z22ggml_vk_wait_for_fenceP23ggml_backend_vk_context(ggml_backend_vk_context * ctx)
    asm("__wrap__Z22ggml_vk_wait_for_fenceP23ggml_backend_vk_context");

extern "C" __attribute__((weak)) void qwen_shadow_register_layer_router(
    unsigned il, const float * w_gate_uma, const float * cur_uma, unsigned n_rows) noexcept;
extern "C" __attribute__((weak)) bool qwen_kv_get_kq_mask_span(
    const void * mask_data, uint32_t orig_kv, uint32_t n_q, uint32_t * out_c0, uint32_t * out_slice_kv) noexcept;
extern "C" bool qwen_app_route_is_decode();

static_assert(offsetof(vk_device_struct, max_nodes_per_submit) == 0x3f4, "vk_device_struct max_nodes_per_submit offset mismatch");

namespace {

static std::atomic<bool> g_qwen_vk_strict_fp16_determinism{false};

struct QwenMtpShortlistPushConstants {
    uint32_t n_vocab;
    uint32_t n_active;
    uint32_t w_byte_off;
    uint32_t x_f32_off;
    uint32_t ids_u32_off;
    uint32_t dst_u32_off;
};

struct QwenGdnGatesPushConstants {
    uint32_t num_v_heads;
    uint32_t n_tokens;
    uint32_t nb_b1;
    uint32_t nb_a1;
    uint32_t b_off;
    uint32_t a_off;
    uint32_t dt_off;
    uint32_t sa_off;
    uint32_t d_off;
};

struct QwenGdnInplacePushConstants {
    uint32_t H;
    uint32_t n_tokens;
    uint32_t n_seqs;
    uint32_t sq1, sq2, sq3;
    uint32_t sv1, sv2, sv3;
    uint32_t sb1, sb2, sb3;
    uint32_t neq1, rq3;
    float    scale;
    uint32_t q_base;
    uint32_t k_base;
    uint32_t v_base;
    uint32_t g_base;
    uint32_t b_base;
    uint32_t sin_base;
    uint32_t sout_base;
    uint32_t dst_base;
};

struct QwenRng128PushConstants {
    uint32_t H;
    uint32_t nb_z1;
    uint32_t nb_z2;
    uint32_t x_off;
    uint32_t w_off;
    uint32_t z_off;
    uint32_t d_off;
    float    eps;
};

struct QwenGdnConvSiluL2PushConstants {
    uint32_t nb01_f32;
    uint32_t nb02_f32;
    uint32_t nb11_f32;
    uint32_t dst_nb1_f32;
    uint32_t dst_nb2_f32;
    uint32_t qk_heads;
    uint32_t src0_off;
    uint32_t src1_off;
    uint32_t dst_off;
    float    eps_div_128;
    float    inv_sqrt_128;
};

struct QwenGdnConvSiluL2Dec1PushConstants {
    uint32_t nb11_f32;
    uint32_t nb_x1_f32;
    uint32_t dst_nb1_f32;
    uint32_t n_tokens;
    uint32_t qk_heads;
    uint32_t sin_off;
    uint32_t x_off;
    uint32_t w_off;
    uint32_t sout_off;
    uint32_t dst_off;
    float    eps_div_128;
    float    inv_sqrt_128;
};

struct QwenArgmaxMarginPushConstants {
    uint32_t n_vocab;
    uint32_t nb_src1_f32;
    uint32_t nb_dst1_u32;
    uint32_t src_off;
    uint32_t dst_off;
};

struct QwenQ4skExtractPushConstants {
    uint32_t mode;
    uint32_t n_vocab;
    uint32_t nb_src1_f32;
    uint32_t nb_dst1_u32;
    uint32_t src_off;
    uint32_t dst_off;
};

#if defined(GLIMMER15_NATIVE_TITLE)
static constexpr uint32_t kQwenGlimSoa4Magic = 0x534F4134u; // "SOA4"

struct QwenGlimMatVecPushConstants {
    uint32_t ncols;
    uint32_t nrows;
    uint32_t n_cols;
    uint32_t x_v4_off;
    uint32_t x_v4_stride;
    uint32_t d_off;
    uint32_t d_stride;
};
static_assert(sizeof(QwenGlimMatVecPushConstants) == 28, "QwenGlimMatVecPushConstants size mismatch");

struct QwenGlimWogPushConstants {
    uint32_t ncols;
    uint32_t nrows;
    uint32_t n_cols;
    uint32_t x_v4_off;
    uint32_t x_v4_stride;
    uint32_t d_off;
    uint32_t d_stride;
    uint32_t g_v4_off;
    uint32_t g_v4_stride;
};
static_assert(sizeof(QwenGlimWogPushConstants) == 36, "QwenGlimWogPushConstants size mismatch");

struct QwenGlimQkvgPushConstants {
    uint32_t ncols;
    uint32_t n_cols;
    uint32_t x_v4_off;
    uint32_t x_v4_stride;
    uint32_t d_off;
};
static_assert(sizeof(QwenGlimQkvgPushConstants) == 20, "QwenGlimQkvgPushConstants size mismatch");

struct QwenGlimPnpPushConstants {
    uint32_t n_cols;
    uint32_t x_off;
    uint32_t x_stride;
    uint32_t w1_off;
    uint32_t rin_off;
    uint32_t rin_stride;
    uint32_t w2_off;
    uint32_t d_off;
    float    eps1;
    float    eps2;
    uint32_t tap_enable;
    uint32_t tap_off;
};
static_assert(sizeof(QwenGlimPnpPushConstants) == 48, "QwenGlimPnpPushConstants size mismatch");

struct QwenGlimQkNormRopePushConstants {
    uint32_t n_tok;
    uint32_t q_v2_off;
    uint32_t q_h_v2_stride;
    uint32_t q_t_v2_stride;
    uint32_t k_v2_off;
    uint32_t k_h_v2_stride;
    uint32_t k_t_v2_stride;
    uint32_t wq_v2_off;
    uint32_t wk_v2_off;
    uint32_t pos_off;
    uint32_t d_v2_off;
    uint32_t use_rope;
    uint32_t n_rot_pairs;
    float    eps;
    float    theta_scale;
    float    freq_scale;
    float    attn_factor;
};
static_assert(sizeof(QwenGlimQkNormRopePushConstants) == 68, "QwenGlimQkNormRopePushConstants size mismatch");

struct QwenGlimEaglePrepPushConstants {
    uint32_t mode;
    uint32_t n_cols;
    uint32_t col_map;
    uint32_t flags;
    uint32_t src0_off;
    uint32_t src1_off;
    uint32_t src2_off;
    uint32_t w0_off;
    uint32_t w1_off;
    uint32_t dst0_off;
    uint32_t dst1_off;
};
static_assert(sizeof(QwenGlimEaglePrepPushConstants) == 44, "QwenGlimEaglePrepPushConstants size mismatch");

struct QwenGlimEagleSwaPushConstants {
    uint32_t mode;
    uint32_t n_cols;
    int32_t  pos_base;
    int32_t  min_kv_pos;
    int32_t  max_kv_pos;
    uint32_t q_col_base;
    uint32_t q_v2_off;
    uint32_t k_v2_off;
    uint32_t v_v2_off;
    uint32_t out_v2_off;
    uint32_t flags;
};
static_assert(sizeof(QwenGlimEagleSwaPushConstants) == 44, "QwenGlimEagleSwaPushConstants size mismatch");

struct QwenGlimEagleLmhSlPushConstants {
    uint32_t ncols;
    uint32_t n_vocab;
    uint32_t n_groups;
    uint32_t x_v4_off;
    uint32_t grp_u32_off;
    uint32_t dst_u32_off;
};
static_assert(sizeof(QwenGlimEagleLmhSlPushConstants) == 24, "QwenGlimEagleLmhSlPushConstants size mismatch");

struct QwenGlimDflash2OpsPushConstants {
    uint32_t mode;
    uint32_t n_cols;
    uint32_t nrows;
    uint32_t flags;
    uint32_t src0_off;
    uint32_t w0_u32_off;
    uint32_t src2_off;
    uint32_t dst0_off;
    uint32_t dst1_off;
    int32_t  pos_base;
};
static_assert(sizeof(QwenGlimDflash2OpsPushConstants) == 40, "QwenGlimDflash2OpsPushConstants size mismatch");

struct QwenGlimDflash2AttnPushConstants {
    uint32_t layer_idx;
    uint32_t n_cols;
    int32_t  pos_base;
    int32_t  min_kv_pos;
    int32_t  max_kv_pos;
    uint32_t req_tag;
    uint32_t q_off;
    uint32_t k_off;
    uint32_t v_off;
    uint32_t out_off;
};
static_assert(sizeof(QwenGlimDflash2AttnPushConstants) == 40, "QwenGlimDflash2AttnPushConstants size mismatch");

struct QwenGlimDf2LmhSlPushConstants {
    uint32_t ncols;
    uint32_t n_groups;
    uint32_t n_cols;
    uint32_t x_v4_off;
    uint32_t x_v4_stride;
    uint32_t grp_u32_off;
    uint32_t d_off;
};
static_assert(sizeof(QwenGlimDf2LmhSlPushConstants) == 28, "QwenGlimDf2LmhSlPushConstants size mismatch");

struct QwenGlimGqa16FaPushConstants {
    uint32_t mode;
    uint32_t n_tok;
    uint32_t kv_len;
    uint32_t split_kv;
    uint32_t split_k;
    uint32_t v_is_q8;
    uint32_t q_off_f32;
    uint32_t nbq1_f32;
    uint32_t nbq2_f32;
    uint32_t k_off_blk;
    uint32_t nbk1_blk;
    uint32_t nbk2_blk;
    uint32_t v_off_blk;
    uint32_t nbv1_blk;
    uint32_t nbv2_blk;
    uint32_t m_off_f16;
    uint32_t nbm1_f16;
    uint32_t d_off_f32;
    uint32_t nbd1_f32;
    uint32_t nbd2_f32;
    float    scale;
};
static_assert(sizeof(QwenGlimGqa16FaPushConstants) == 84, "QwenGlimGqa16FaPushConstants size mismatch");

struct QwenGlimGqa16PrefillFaPushConstants {
    uint32_t n_tok;
    uint32_t kv_len;
    uint32_t q_off_f32;
    uint32_t nbq1_f32;
    uint32_t nbq2_f32;
    uint32_t k_off_blk;
    uint32_t nbk1_blk;
    uint32_t nbk2_blk;
    uint32_t v_off_blk;
    uint32_t nbv1_blk;
    uint32_t nbv2_blk;
    uint32_t m_off_f16;
    uint32_t nbm1_f16;
    uint32_t d_off_f32;
    uint32_t nbd1_f32;
    uint32_t nbd2_f32;
    float    scale;
};
static_assert(sizeof(QwenGlimGqa16PrefillFaPushConstants) == 68, "QwenGlimGqa16PrefillFaPushConstants size mismatch");

struct QwenGlimPackXFp16PushConstants {
    uint32_t ncols;
    uint32_t n_cols;
    uint32_t x_v4_off;
    uint32_t x_v4_stride;
    uint32_t g_v4_off;
    uint32_t g_v4_stride;
    uint32_t mode;
};
static_assert(sizeof(QwenGlimPackXFp16PushConstants) == 28, "QwenGlimPackXFp16PushConstants size mismatch");

struct QwenGlimFp16GemmPushConstants {
    uint32_t n_k32;
    uint32_t nrows;
    uint32_t n_cols;
    uint32_t d_off;
    uint32_t d_stride;
};
static_assert(sizeof(QwenGlimFp16GemmPushConstants) == 20, "QwenGlimFp16GemmPushConstants size mismatch");
#endif

struct QwenGdnFusedPipelines {
    vk_device_struct * bound_dev = nullptr;
    vk_pipeline gdn_gt;
    vk_pipeline gdn_ip;
    vk_pipeline rng_128;
    vk_pipeline gdn_csl;
    vk_pipeline gdn_cs1;
    vk_pipeline argmax_m;
    vk_pipeline mtp_sl;
#if defined(GLIMMER15_NATIVE_TITLE)
    vk_pipeline glim_fgu_iq2_xs_c1;
    vk_pipeline glim_fgu_iq2_xs_c2;
    vk_pipeline glim_fgu_iq2_xs_c3;
    vk_pipeline glim_fgu_iq2_xs_c4;
    vk_pipeline glim_fgu_iq2_xs_c5;
    vk_pipeline glim_fgu_iq2_xs_c8;
    vk_pipeline glim_fgu_iq2_s_c1;
    vk_pipeline glim_fgu_iq2_s_c2;
    vk_pipeline glim_fgu_iq2_s_c3;
    vk_pipeline glim_fgu_iq2_s_c4;
    vk_pipeline glim_fgu_iq2_s_c5;
    vk_pipeline glim_fgu_iq2_s_c8;
    vk_pipeline glim_fgu_iq4_xs_c1;
    vk_pipeline glim_fgu_iq4_xs_c2;
    vk_pipeline glim_fgu_iq4_xs_c3;
    vk_pipeline glim_fgu_iq4_xs_c4;
    vk_pipeline glim_fgu_iq4_xs_c5;
    vk_pipeline glim_fgu_iq4_xs_c6;
    vk_pipeline glim_fgu_iq4_xs_c8;
    vk_pipeline glim_fgu_iq4_xs_c12;
    vk_pipeline glim_qkvg_iq3_xxs_c1;
    vk_pipeline glim_qkvg_iq3_xxs_c2;
    vk_pipeline glim_qkvg_iq3_xxs_c3;
    vk_pipeline glim_qkvg_iq3_xxs_c4;
    vk_pipeline glim_qkvg_iq3_xxs_c5;
    vk_pipeline glim_qkvg_iq3_xxs_c8;
    vk_pipeline glim_qkvg_iq4_xs_c1;
    vk_pipeline glim_qkvg_iq4_xs_c2;
    vk_pipeline glim_qkvg_iq4_xs_c3;
    vk_pipeline glim_qkvg_iq4_xs_c4;
    vk_pipeline glim_qkvg_iq4_xs_c5;
    vk_pipeline glim_qkvg_iq4_xs_c6;
    vk_pipeline glim_qkvg_iq4_xs_c8;
    vk_pipeline glim_mmv_iq2_xs_c1;
    vk_pipeline glim_mmv_iq2_xs_c2;
    vk_pipeline glim_mmv_iq2_xs_c3;
    vk_pipeline glim_mmv_iq2_xs_c4;
    vk_pipeline glim_mmv_iq2_xs_c5;
    vk_pipeline glim_mmv_iq2_xs_c8;
    vk_pipeline glim_mmv_iq3_xxs_c1;
    vk_pipeline glim_mmv_iq3_xxs_c2;
    vk_pipeline glim_mmv_iq3_xxs_c3;
    vk_pipeline glim_mmv_iq3_xxs_c4;
    vk_pipeline glim_mmv_iq3_xxs_c5;
    vk_pipeline glim_mmv_iq3_xxs_c8;
    vk_pipeline glim_mmv_iq4_xs_c1;
    vk_pipeline glim_mmv_iq4_xs_c2;
    vk_pipeline glim_mmv_iq4_xs_c3;
    vk_pipeline glim_mmv_iq4_xs_c4;
    vk_pipeline glim_mmv_iq4_xs_c5;
    vk_pipeline glim_mmv_iq4_xs_c6;
    vk_pipeline glim_mmv_iq4_xs_c8;
    vk_pipeline glim_mmv_iq4_xs_c12;
    vk_pipeline glim_wog_iq2_xs_c1;
    vk_pipeline glim_wog_iq2_xs_c2;
    vk_pipeline glim_wog_iq2_xs_c3;
    vk_pipeline glim_wog_iq2_xs_c4;
    vk_pipeline glim_wog_iq2_xs_c5;
    vk_pipeline glim_wog_iq2_xs_c8;
    vk_pipeline glim_wog_iq3_xxs_c1;
    vk_pipeline glim_wog_iq3_xxs_c2;
    vk_pipeline glim_wog_iq3_xxs_c3;
    vk_pipeline glim_wog_iq3_xxs_c4;
    vk_pipeline glim_wog_iq3_xxs_c5;
    vk_pipeline glim_wog_iq3_xxs_c8;
    vk_pipeline glim_wog_iq4_xs_c1;
    vk_pipeline glim_wog_iq4_xs_c2;
    vk_pipeline glim_wog_iq4_xs_c3;
    vk_pipeline glim_wog_iq4_xs_c4;
    vk_pipeline glim_wog_iq4_xs_c5;
    vk_pipeline glim_wog_iq4_xs_c6;
    vk_pipeline glim_wog_iq4_xs_c8;
    vk_pipeline glim_gemm_iq2_xs;
    vk_pipeline glim_gemm_iq2_s;
    vk_pipeline glim_gemm_iq3_xxs;
    vk_pipeline glim_gemm_iq4_xs;
    vk_pipeline glim_gemm_m_iq2_xs;
    vk_pipeline glim_gemm_m_iq2_s;
    vk_pipeline glim_gemm_m_iq3_xxs;
    vk_pipeline glim_gemm_m_iq4_xs;
    vk_pipeline glim_gemm_d_iq2_xs;
    vk_pipeline glim_gemm_d_iq2_s;
    vk_pipeline glim_gemm_d_iq3_xxs;
    vk_pipeline glim_gemm_d_iq4_xs;
    vk_pipeline glim_qkvg_gemm_iq4_xs;
    vk_pipeline glim_qkvg_gemm_m_iq4_xs;
    vk_pipeline glim_qkvg_gemm_d_iq4_xs;
    vk_pipeline glim_fgu_gemm_iq4_xs;
    vk_pipeline glim_fgu_gemm_d_iq4_xs;
    vk_pipeline glim_pnp;
    vk_pipeline glim_pnp_fp16;
    vk_pipeline glim_qknr;
    vk_pipeline glim_eagle_prep;
    vk_pipeline glim_eagle_swa;
    vk_pipeline glim_eagle_lmh_sl;
    vk_pipeline glim_dflash2_ops;
    vk_pipeline glim_dflash2_attn;
    vk_pipeline glim_dflash2_lmh_sl_iq3_xxs;
    vk_pipeline glim_dflash2_lmh_sl_iq4_xs;
    vk_pipeline glim_lmh_top2_iq3_xxs_c1;
    vk_pipeline glim_lmh_top2_iq3_xxs_c2;
    vk_pipeline glim_lmh_top2_iq3_xxs_c3;
    vk_pipeline glim_lmh_top2_iq3_xxs_c4;
    vk_pipeline glim_lmh_top2_iq3_xxs_c5;
    vk_pipeline glim_lmh_top2_iq3_xxs_c8;
    vk_pipeline glim_lmh_top2_iq4_xs_c1;
    vk_pipeline glim_lmh_top2_iq4_xs_c2;
    vk_pipeline glim_lmh_top2_iq4_xs_c3;
    vk_pipeline glim_lmh_top2_iq4_xs_c4;
    vk_pipeline glim_lmh_top2_iq4_xs_c5;
    vk_pipeline glim_lmh_top2_iq4_xs_c6;
    vk_pipeline glim_lmh_top2_iq4_xs_c8;
    vk_pipeline glim_gqa16_fa;
    vk_pipeline glim_gqa16_fa_c8;
    vk_pipeline glim_gqa16_prefill_fa;
    vk_pipeline q4sk_extract;
    vk_pipeline glim_pack_x_fp16;
    vk_pipeline glim_gemm_fp16_128x128;
    vk_pipeline glim_qkvg_gemm_fp16_128x128;
    vk_pipeline glim_fgu_gemm_fp16_128x128;
#endif
};

static QwenGdnFusedPipelines g_qwen_gdn_pipes;
static std::mutex g_qwen_gdn_pipe_mtx;
static std::atomic<uint64_t> g_qwen_gdn_counts[5]{};
static std::atomic<uint64_t> g_qwen_argmax_margin_dispatches{0};
static std::atomic<uint64_t> g_qwen_mtp_shortlist_dispatches{0};
static std::atomic<uint64_t> g_qwen_gpu_cache_rank_dispatches{0};
static std::atomic<uint64_t> g_qwen_glim_fused_counts[3]{}; // [0]=qkvg, [1]=fgu, [2]=mmv_4wave64
static std::atomic<uint64_t> g_qwen_glim_stage_a_counts[4]{}; // [0]=pnp, [1]=qknr, [2]=wog, [3]=coalesced_fence_waits
static std::atomic<uint64_t> g_qwen_glim_stage_b_counts[5]{}; // [0]=soa4_tensors, [1]=soa4_bytes, [2]=soa4_us, [3]=gemm_pkf16, [4]=fgu_gemm_pkf16
static std::atomic<uint64_t> g_qwen_glim_plan1234_counts[4]{}; // [0]=fa_subchunks, [1]=gemm_med_64x32, [2]=lut_decode_dispatches, [3]=lut_ready
#if defined(GLIMMER15_NATIVE_TITLE)
static vk_buffer g_qwen_glim_iq_lut_buf;
static vk_buffer g_qwen_glim_fa_split_buf;
static vk_buffer g_qwen_glim_fp16_x_buf;
static vk_buffer g_qwen_glim_quest_q_buf;
static vk_buffer g_qwen_q4sk_pen_buf;
static std::mutex g_qwen_q4sk_pen_mtx;
static std::array<uint32_t, 276> g_qwen_q4sk_pen_host{0u};
static vk_buffer g_qwen_last_q4sk_src_buf;
static size_t    g_qwen_last_q4sk_src_off_bytes    = 0u;
static size_t    g_qwen_last_q4sk_src_stride_bytes = 0u;
static uint32_t  g_qwen_last_q4sk_n_vocab          = 0u;
static uint32_t  g_qwen_last_q4sk_n_out            = 0u;
static std::atomic<uint64_t> g_qwen_q4sk_gpu_dispatches{0};
static std::mutex g_qwen_glim_fp16_ring_mtx;
static std::atomic<bool> g_qwen_glim_fp16_x_ready{false};
static std::atomic<uint64_t> g_qwen_glim_fp16_gemm_dispatches{0};
static std::atomic<uint64_t> g_qwen_glim_xfp16_elided_packs{0};
static constexpr size_t kQwenGlimFp16X6656Off  = 40ull << 20; // 40.00 MiB offset for 6656-dim X_fp16 (up to N=1024 = 13.00 MiB, disjoint from 0..40 MiB 19968-dim FGU->ffn_down!)
static constexpr size_t kQwenGlimFp16XBufBytes = 54ull << 20; // 54.00 MiB ping-pong GL2-cached activation/SwiGLU/gated tile ring (supports up to N=1024)
static std::atomic<bool> g_qwen_glim_enable_gqa16_fa{true};
static std::atomic<bool> g_qwen_glim_enable_gqa16_prefill_fa{true};
static const ggml_tensor * g_qwen_lmh_top2_tensor      = nullptr;
static constexpr uint32_t kQwenGlimPnpXf16Magic = 0x58463136u; // "XF16": pnpa/pnpf wrote Pre-RMSNorm X_fp16 at +40 MiB
static constexpr uint32_t kQwenGlimFguXf16Magic = 0x46473136u; // "FG16": fgu wrote SwiGLU X_fp16 at +0 MiB

static constexpr uint32_t kPs5Iq2xsPacked32[256] = {
    0x00020000u, 0x00080005u, 0x0011000au, 0x00160014u, 0x00200019u, 0x00250022u, 0x00410028u, 0x00460044u,
    0x00500049u, 0x00550052u, 0x00610058u, 0x00800064u, 0x00850082u, 0x00910088u, 0x00990094u, 0x010100a0u,
    0x01060104u, 0x01100109u, 0x01150112u, 0x011a0118u, 0x01240121u, 0x01420140u, 0x01480145u, 0x01540151u,
    0x01680160u, 0x01840181u, 0x02000190u, 0x02050202u, 0x02110208u, 0x02200214u, 0x02440241u, 0x02550250u,
    0x028a0280u, 0x04040401u, 0x04090406u, 0x04120410u, 0x04180415u, 0x04240421u, 0x04420440u, 0x04480445u,
    0x04540451u, 0x04600456u, 0x04840481u, 0x05000490u, 0x05050502u, 0x05110508u, 0x05200514u, 0x05440541u,
    0x05610550u, 0x06010580u, 0x06100604u, 0x06400626u, 0x06840642u, 0x08020800u, 0x08080805u, 0x0811080au,
    0x08200814u, 0x08410825u, 0x08500844u, 0x08800858u, 0x08aa08a0u, 0x09040901u, 0x09400910u, 0x09890981u,
    0x0a200a00u, 0x0a960a28u, 0x10010aa0u, 0x10061004u, 0x10101009u, 0x10151012u, 0x10211018u, 0x10401024u,
    0x10451042u, 0x10511048u, 0x10601054u, 0x1081106au, 0x10901084u, 0x11021100u, 0x11081105u, 0x11141111u,
    0x11411120u, 0x11501144u, 0x11941180u, 0x12011196u, 0x12061204u, 0x12401210u, 0x14001260u, 0x14051402u,
    0x14111408u, 0x14201414u, 0x14441441u, 0x14501449u, 0x14801464u, 0x15041501u, 0x15401510u, 0x16141600u,
    0x18011649u, 0x18101804u, 0x18401812u, 0x18861854u, 0x19051900u, 0x1a511966u, 0x20001aa9u, 0x20052002u,
    0x200a2008u, 0x20142011u, 0x20412020u, 0x20502044u, 0x20a02080u, 0x21042101u, 0x21402110u, 0x21652148u,
    0x22222200u, 0x22a82280u, 0x24042401u, 0x24292410u, 0x25002440u, 0x25522541u, 0x26012599u, 0x26a6261au,
    0x28082800u, 0x2820280au, 0x28882855u, 0x296828a2u, 0x2a082990u, 0x2a822a20u, 0x2a8a2a88u, 0x40044001u,
    0x40094006u, 0x40124010u, 0x40184015u, 0x40244021u, 0x40424040u, 0x40484045u, 0x4051404au, 0x40604054u,
    0x40814065u, 0x40904084u, 0x41024100u, 0x41084105u, 0x41144111u, 0x41414120u, 0x41504144u, 0x41854180u,
    0x420141a2u, 0x42104204u, 0x42294212u, 0x44004240u, 0x44054402u, 0x44114408u, 0x44194414u, 0x44414420u,
    0x44504444u, 0x44944480u, 0x45044501u, 0x45244510u, 0x459a4540u, 0x460a4600u, 0x46504644u, 0x48044801u,
    0x48404810u, 0x48544845u, 0x49004862u, 0x49444911u, 0x49694950u, 0x50004a04u, 0x50055002u, 0x50115008u,
    0x50205014u, 0x50415028u, 0x50505044u, 0x51015080u, 0x51105104u, 0x51405115u, 0x52005142u, 0x52aa5244u,
    0x54045401u, 0x54215410u, 0x54605440u, 0x54a15481u, 0x55085500u, 0x55885580u, 0x56685621u, 0x580056a1u,
    0x58415814u, 0x58995850u, 0x5940591au, 0x5a855942u, 0x60046001u, 0x60406010u, 0x60626054u, 0x60a96086u,
    0x62246100u, 0x6292624au, 0x64166400u, 0x65406510u, 0x65a46545u, 0x686a6801u, 0x6a066925u, 0x6a626a54u,
    0x80028000u, 0x80088005u, 0x80148011u, 0x802a8020u, 0x80448041u, 0x80808050u, 0x80a88082u, 0x810180aau,
    0x81068104u, 0x81408110u, 0x81598151u, 0x82208200u, 0x82828280u, 0x82a882a0u, 0x84048401u, 0x84128410u,
    0x84408415u, 0x84898460u, 0x85448500u, 0x861885a5u, 0x8800866au, 0x88258808u, 0x8880885au, 0x88a88882u,
    0x8a228906u, 0x8a888a80u, 0x8aa88a96u, 0x90049001u, 0x90409010u, 0x90849056u, 0x91229100u, 0x92569164u,
    0x94009289u, 0x94449405u, 0x94589450u, 0x95909529u, 0x96419592u, 0x98a69851u, 0x9a159949u, 0xa0009a60u,
    0xa008a002u, 0xa020a00au, 0xa0a0a02au, 0xa159a151u, 0xa200a1a6u, 0xa208a202u, 0xa280a22au, 0xa440a2a0u,
    0xa665a495u, 0xa80aa698u, 0xa822a820u, 0xa8a0a828u, 0xa904a8a8u, 0xa986a984u, 0xaa2aaa28u, 0xaaaaaa91u
};

static constexpr uint32_t kPs5Iq2sPacked32[512] = {
    0x00020000u, 0x00080005u, 0x0011000au, 0x00160014u, 0x00200019u, 0x00250022u, 0x00410028u, 0x00460044u,
    0x00500049u, 0x00550052u, 0x00610058u, 0x00660064u, 0x00800069u, 0x00850082u, 0x00910088u, 0x00a00094u,
    0x00aa00a5u, 0x01040101u, 0x01090106u, 0x01120110u, 0x01180115u, 0x01240121u, 0x01420140u, 0x01480145u,
    0x01540151u, 0x01590156u, 0x01650160u, 0x01810168u, 0x01900184u, 0x01950192u, 0x01a401a1u, 0x02020200u,
    0x02080205u, 0x02140211u, 0x022a0220u, 0x02440241u, 0x02490246u, 0x02550250u, 0x02850280u, 0x0294028au,
    0x040102a2u, 0x04060404u, 0x04100409u, 0x04150412u, 0x04210418u, 0x04260424u, 0x04400429u, 0x04450442u,
    0x044a0448u, 0x04540451u, 0x04590456u, 0x04620460u, 0x04810465u, 0x04860484u, 0x04900489u, 0x04980495u,
    0x04a404a1u, 0x05020500u, 0x05080505u, 0x0511050au, 0x05160514u, 0x05200519u, 0x05280525u, 0x05440541u,
    0x05490546u, 0x05520550u, 0x05580555u, 0x05640561u, 0x05820580u, 0x05880585u, 0x05940591u, 0x060105a0u,
    0x06060604u, 0x06100609u, 0x06400615u, 0x06480645u, 0x06540651u, 0x06810660u, 0x06900684u, 0x08020800u,
    0x08080805u, 0x08140811u, 0x08190816u, 0x08250820u, 0x0841082au, 0x08460844u, 0x08500849u, 0x08550852u,
    0x08610858u, 0x08800864u, 0x08940885u, 0x090108aau, 0x09100904u, 0x09150912u, 0x09210918u, 0x09450940u,
    0x09510948u, 0x09600954u, 0x09900981u, 0x0a110a00u, 0x0a220a14u, 0x0a2a0a28u, 0x0a990a50u, 0x10041001u,
    0x10091006u, 0x10121010u, 0x10181015u, 0x10241021u, 0x10401026u, 0x10451042u, 0x10511048u, 0x10561054u,
    0x10601059u, 0x10651062u, 0x10811068u, 0x10861084u, 0x10951090u, 0x10a11098u, 0x110010a4u, 0x11051102u,
    0x110a1108u, 0x11141111u, 0x11191116u, 0x11221120u, 0x11281125u, 0x11441141u, 0x11491146u, 0x11521150u,
    0x11581155u, 0x11641161u, 0x11821180u, 0x11881185u, 0x11941191u, 0x12041201u, 0x12101209u, 0x12211215u,
    0x12401224u, 0x12511245u, 0x12811254u, 0x12901284u, 0x14021400u, 0x14081405u, 0x14141411u, 0x14191416u,
    0x14251420u, 0x14411428u, 0x14461444u, 0x14501449u, 0x14551452u, 0x14611458u, 0x14801464u, 0x14851482u,
    0x14911488u, 0x14a01494u, 0x15041501u, 0x15091506u, 0x15121510u, 0x15181515u, 0x15241521u, 0x15421540u,
    0x15481545u, 0x15541551u, 0x15811560u, 0x15901584u, 0x16051600u, 0x16111608u, 0x16201614u, 0x16441641u,
    0x16801650u, 0x180116aau, 0x18061804u, 0x18101809u, 0x18181815u, 0x18401821u, 0x18451842u, 0x18511848u,
    0x18601854u, 0x18841881u, 0x19021900u, 0x19081905u, 0x19141911u, 0x19411920u, 0x19501944u, 0x19a21969u,
    0x1a101a04u, 0x1a561a40u, 0x20022000u, 0x20082005u, 0x20142011u, 0x20192016u, 0x20252020u, 0x2041202au,
    0x20502044u, 0x20552052u, 0x20802064u, 0x2094208au, 0x210120aau, 0x21102104u, 0x21152112u, 0x21402121u,
    0x21452142u, 0x21542151u, 0x21812160u, 0x21902184u, 0x220a2200u, 0x22282222u, 0x2244222au, 0x22882250u,
    0x22a8228au, 0x24042401u, 0x24092406u, 0x24152410u, 0x24212418u, 0x24402424u, 0x24452442u, 0x24512448u,
    0x24602454u, 0x24842481u, 0x25002490u, 0x25082505u, 0x25142511u, 0x25412520u, 0x25502544u, 0x25802566u,
    0x26042601u, 0x26402610u, 0x28002659u, 0x28112805u, 0x28412814u, 0x28502844u, 0x28aa288au, 0x29042901u,
    0x29952910u, 0x2a222a0au, 0x2a882a64u, 0x40012a8au, 0x40064004u, 0x40104009u, 0x40154012u, 0x401a4018u,
    0x40244021u, 0x40404026u, 0x40454042u, 0x404a4048u, 0x40544051u, 0x40594056u, 0x40624060u, 0x40814065u,
    0x40904084u, 0x40984095u, 0x40a440a1u, 0x41024100u, 0x41084105u, 0x41144111u, 0x41194116u, 0x41224120u,
    0x41414125u, 0x41464144u, 0x41504149u, 0x41554152u, 0x41614158u, 0x41804164u, 0x41854182u, 0x41914188u,
    0x41a04194u, 0x42044201u, 0x42124210u, 0x42184215u, 0x42404224u, 0x42484245u, 0x42544251u, 0x42814260u,
    0x44004284u, 0x44054402u, 0x440a4408u, 0x44144411u, 0x44194416u, 0x44224420u, 0x44284425u, 0x44444441u,
    0x44494446u, 0x44524450u, 0x44584455u, 0x44644461u, 0x44824480u, 0x44884485u, 0x44944491u, 0x450144a0u,
    0x45064504u, 0x45104509u, 0x45154512u, 0x45214518u, 0x45404524u, 0x45454542u, 0x45514548u, 0x45604554u,
    0x4581456au, 0x45904584u, 0x46024600u, 0x46084605u, 0x46144611u, 0x46414620u, 0x46504644u, 0x46a54680u,
    0x48044801u, 0x48104809u, 0x48154812u, 0x48214818u, 0x48404824u, 0x48454842u, 0x48514848u, 0x48604854u,
    0x48904884u, 0x49024900u, 0x49084905u, 0x49144911u, 0x49414920u, 0x49504944u, 0x49964980u, 0x4a044a01u,
    0x4a404a10u, 0x50025000u, 0x50085005u, 0x50145011u, 0x50195016u, 0x50225020u, 0x50285025u, 0x50445041u,
    0x50495046u, 0x50525050u, 0x50585055u, 0x50645061u, 0x50825080u, 0x50885085u, 0x50945091u, 0x51045101u,
    0x51095106u, 0x51125110u, 0x51185115u, 0x51245121u, 0x51425140u, 0x51485145u, 0x51545151u, 0x51815160u,
    0x51905184u, 0x52055200u, 0x52115208u, 0x52205214u, 0x52445241u, 0x52695250u, 0x54015280u, 0x54065404u,
    0x54105409u, 0x54155412u, 0x54215418u, 0x54405424u, 0x54455442u, 0x54515448u, 0x54605454u, 0x54845481u,
    0x55005490u, 0x55055502u, 0x55115508u, 0x55205514u, 0x55445541u, 0x55805550u, 0x56045601u, 0x56265610u,
    0x58005640u, 0x58055802u, 0x58115808u, 0x58205814u, 0x58445841u, 0x585a5850u, 0x59015880u, 0x59105904u,
    0x5a005940u, 0x5a855a19u, 0x60015aa8u, 0x60066004u, 0x60126010u, 0x60186015u, 0x60246021u, 0x60456040u,
    0x60516048u, 0x60606054u, 0x60906084u, 0x61026100u, 0x61086105u, 0x61146111u, 0x61416120u, 0x61506144u,
    0x61996180u, 0x62106204u, 0x62566240u, 0x640062a1u, 0x64086405u, 0x64146411u, 0x64416420u, 0x64506444u,
    0x65016480u, 0x65106504u, 0x654a6540u, 0x65926568u, 0x66946600u, 0x68046801u, 0x68656810u, 0x69006898u,
    0x6a42692au, 0x80006aa1u, 0x80058002u, 0x80118008u, 0x80198014u, 0x80258020u, 0x80448041u, 0x80528050u,
    0x80588055u, 0x80808061u, 0x80918085u, 0x81018094u, 0x81098104u, 0x81128110u, 0x81188115u, 0x81248121u,
    0x81428140u, 0x81488145u, 0x81548151u, 0x81848181u, 0x81a98190u, 0x82058200u, 0x8211820au, 0x82418214u,
    0x82508244u, 0x84048401u, 0x84098406u, 0x84128410u, 0x84188415u, 0x84408421u, 0x84458442u, 0x84518448u,
    0x84608454u, 0x84848481u, 0x85008490u, 0x85058502u, 0x85118508u, 0x85208514u, 0x85448541u, 0x85808550u,
    0x8601858au, 0x86108604u, 0x86408629u, 0x88058800u, 0x88148811u, 0x88448841u, 0x88a28850u, 0x89048901u,
    0x89658940u, 0x8a588a22u, 0x8a828a5au, 0x90018aa2u, 0x90099004u, 0x90129010u, 0x90189015u, 0x90409024u,
    0x90459042u, 0x90519048u, 0x90609054u, 0x90849081u, 0x91009090u, 0x91119105u, 0x91419114u, 0x91509144u,
    0x9201915au, 0x92109204u, 0x92a69240u, 0x94029400u, 0x94089405u, 0x94149411u, 0x94419420u, 0x94509444u,
    0x94969480u, 0x95049501u, 0x95409510u, 0x95a19598u, 0x96469600u, 0x98019664u, 0x98109804u, 0x98409826u,
    0x990098a9u, 0x99529949u, 0xa0009a90u, 0xa00aa005u, 0xa022a014u, 0xa041a02au, 0xa050a044u, 0xa0aaa0a2u,
    0xa165a140u, 0xa20aa202u, 0xa228a222u, 0xa282a22au, 0xa28aa288u, 0xa401a2a8u, 0xa410a404u, 0xa489a440u,
    0xa500a4a4u, 0xa651a519u, 0xa828a80au, 0xa954a8a2u, 0xaa08a986u, 0xaa20aa0au, 0xaa28aa22u, 0xaaaaaa88u
};

static constexpr uint32_t kPs5Iq3xxsGrid[256] = {
    0x04040404u, 0x04040414u, 0x04040424u, 0x04040c0cu, 0x04040c1cu, 0x04040c3eu, 0x04041404u, 0x04041414u,
    0x04041c0cu, 0x04042414u, 0x04043e1cu, 0x04043e2cu, 0x040c040cu, 0x040c041cu, 0x040c0c04u, 0x040c0c14u,
    0x040c140cu, 0x040c142cu, 0x040c1c04u, 0x040c1c14u, 0x040c240cu, 0x040c2c24u, 0x040c3e04u, 0x04140404u,
    0x04140414u, 0x04140424u, 0x04140c0cu, 0x04141404u, 0x04141414u, 0x04141c0cu, 0x04141c1cu, 0x04141c3eu,
    0x04142c0cu, 0x04142c3eu, 0x04143e2cu, 0x041c040cu, 0x041c043eu, 0x041c0c04u, 0x041c0c14u, 0x041c142cu,
    0x041c3e04u, 0x04240c1cu, 0x04241c3eu, 0x04242424u, 0x04242c3eu, 0x04243e1cu, 0x04243e2cu, 0x042c040cu,
    0x042c043eu, 0x042c1c14u, 0x042c2c14u, 0x04341c2cu, 0x04343424u, 0x043e0c04u, 0x043e0c24u, 0x043e0c34u,
    0x043e241cu, 0x043e340cu, 0x0c04040cu, 0x0c04041cu, 0x0c040c04u, 0x0c040c14u, 0x0c04140cu, 0x0c04141cu,
    0x0c041c04u, 0x0c041c14u, 0x0c041c24u, 0x0c04243eu, 0x0c042c04u, 0x0c0c0404u, 0x0c0c0414u, 0x0c0c0c0cu,
    0x0c0c1404u, 0x0c0c1414u, 0x0c14040cu, 0x0c14041cu, 0x0c140c04u, 0x0c140c14u, 0x0c14140cu, 0x0c141c04u,
    0x0c143e14u, 0x0c1c0404u, 0x0c1c0414u, 0x0c1c1404u, 0x0c1c1c0cu, 0x0c1c2434u, 0x0c1c3434u, 0x0c24040cu,
    0x0c24042cu, 0x0c242c04u, 0x0c2c1404u, 0x0c2c1424u, 0x0c2c2434u, 0x0c2c3e0cu, 0x0c34042cu, 0x0c3e1414u,
    0x0c3e2404u, 0x14040404u, 0x14040414u, 0x14040c0cu, 0x14040c1cu, 0x14041404u, 0x14041414u, 0x14041434u,
    0x14041c0cu, 0x14042414u, 0x140c040cu, 0x140c041cu, 0x140c042cu, 0x140c0c04u, 0x140c0c14u, 0x140c140cu,
    0x140c1c04u, 0x140c341cu, 0x140c343eu, 0x140c3e04u, 0x14140404u, 0x14140414u, 0x14140c0cu, 0x14140c3eu,
    0x14141404u, 0x14141414u, 0x14141c3eu, 0x14142404u, 0x14142c2cu, 0x141c040cu, 0x141c0c04u, 0x141c0c24u,
    0x141c3e04u, 0x141c3e24u, 0x14241c2cu, 0x14242c1cu, 0x142c041cu, 0x142c143eu, 0x142c240cu, 0x142c3e24u,
    0x143e040cu, 0x143e041cu, 0x143e0c34u, 0x143e242cu, 0x1c04040cu, 0x1c040c04u, 0x1c040c14u, 0x1c04140cu,
    0x1c04141cu, 0x1c042c04u, 0x1c04342cu, 0x1c043e14u, 0x1c0c0404u, 0x1c0c0414u, 0x1c0c1404u, 0x1c0c1c0cu,
    0x1c0c2424u, 0x1c0c2434u, 0x1c14040cu, 0x1c14041cu, 0x1c140c04u, 0x1c14142cu, 0x1c142c14u, 0x1c143e14u,
    0x1c1c0c0cu, 0x1c1c1c1cu, 0x1c241c04u, 0x1c24243eu, 0x1c243e14u, 0x1c2c0404u, 0x1c2c0434u, 0x1c2c1414u,
    0x1c2c2c2cu, 0x1c340c24u, 0x1c341c34u, 0x1c34341cu, 0x1c3e1c1cu, 0x1c3e3404u, 0x24040424u, 0x24040c3eu,
    0x24041c2cu, 0x24041c3eu, 0x24042c1cu, 0x24042c3eu, 0x240c3e24u, 0x24141404u, 0x24141c3eu, 0x24142404u,
    0x24143404u, 0x24143434u, 0x241c043eu, 0x241c242cu, 0x24240424u, 0x24242c0cu, 0x24243424u, 0x242c142cu,
    0x242c241cu, 0x242c3e04u, 0x243e042cu, 0x243e0c04u, 0x243e0c14u, 0x243e1c04u, 0x2c040c14u, 0x2c04240cu,
    0x2c043e04u, 0x2c0c0404u, 0x2c0c0434u, 0x2c0c1434u, 0x2c0c2c2cu, 0x2c140c24u, 0x2c141c14u, 0x2c143e14u,
    0x2c1c0414u, 0x2c1c2c1cu, 0x2c240c04u, 0x2c24141cu, 0x2c24143eu, 0x2c243e14u, 0x2c2c0414u, 0x2c2c1c0cu,
    0x2c342c04u, 0x2c3e1424u, 0x2c3e2414u, 0x34041424u, 0x34042424u, 0x34042434u, 0x34043424u, 0x340c140cu,
    0x340c340cu, 0x34140c3eu, 0x34143424u, 0x341c1c04u, 0x341c1c34u, 0x34242424u, 0x342c042cu, 0x342c2c14u,
    0x34341c1cu, 0x343e041cu, 0x343e140cu, 0x3e04041cu, 0x3e04042cu, 0x3e04043eu, 0x3e040c04u, 0x3e041c14u,
    0x3e042c14u, 0x3e0c1434u, 0x3e0c2404u, 0x3e140c14u, 0x3e14242cu, 0x3e142c14u, 0x3e1c0404u, 0x3e1c0c2cu,
    0x3e1c1c1cu, 0x3e1c3404u, 0x3e24140cu, 0x3e24240cu, 0x3e2c0404u, 0x3e2c0414u, 0x3e2c1424u, 0x3e341c04u
};

static inline uint64_t qwen_decode_iq2_code16_u64(uint32_t code16) noexcept {
    uint64_t out = 0ull;
    for (uint32_t b = 0u; b < 8u; ++b) {
        const uint32_t t = (code16 >> (2u * b)) & 3u;
        out |= uint64_t(8u + 17u * t + (t >> 1u)) << (8u * b);
    }
    return out;
}

static void qwen_fill_glim_iq_lut_16k(void * dst16k) noexcept {
    std::memset(dst16k, 0, 16384u);
    auto * u64 = static_cast<uint64_t *>(dst16k);
    for (uint32_t i = 0u; i < 256u; ++i) {
        const uint32_t p = kPs5Iq2xsPacked32[i];
        u64[2u * i + 0u] = qwen_decode_iq2_code16_u64(p & 0xFFFFu);
        u64[2u * i + 1u] = qwen_decode_iq2_code16_u64(p >> 16u);
    }
    for (uint32_t i = 0u; i < 512u; ++i) {
        const uint32_t p = kPs5Iq2sPacked32[i];
        u64[512u + 2u * i + 0u] = qwen_decode_iq2_code16_u64(p & 0xFFFFu);
        u64[512u + 2u * i + 1u] = qwen_decode_iq2_code16_u64(p >> 16u);
    }
    std::memcpy(static_cast<uint8_t *>(dst16k) + 12288u, kPs5Iq3xxsGrid, 1024u);
}

static inline vk_subbuffer qwen_glim_lut_subbuffer(ggml_type type) noexcept {
    if (type == GGML_TYPE_IQ2_XS)  return { g_qwen_glim_iq_lut_buf, 0u,     4096u };
    if (type == GGML_TYPE_IQ2_S)   return { g_qwen_glim_iq_lut_buf, 4096u,  8192u };
    return                                { g_qwen_glim_iq_lut_buf, 12288u, 1024u };
}
#endif
static thread_local uint32_t g_qwen_glim_decode_op_idx = 0u;
static thread_local bool     g_qwen_glim_is_decode_pass = false;

// === Route ② & ① + ⑤-B: Coherent UMA Router Trace + MTP Shortlist IDs + GPU Checkpoint Buffers ===
static constexpr size_t kQwenSpecSelStrideBytes    = 128u; // up to Width-4 (4 tokens * Top-8 * 4B = 128B/layer)
static constexpr size_t kQwenSpecSelMaxLayers      = 64u;
static constexpr size_t kQwenSpecSelBufBytes       = kQwenSpecSelStrideBytes * kQwenSpecSelMaxLayers; // 8 KiB
static constexpr size_t kQwenMtpVocabIdsOffset     = kQwenSpecSelBufBytes; // 8192 B aligned descriptor base
static constexpr uint32_t kQwenMtpMaxVocabIds      = 154000u;              // 148,299 base + up to 5,701 dynamic IDs
static constexpr size_t kQwenSpecSelTotalBufBytes  = kQwenMtpVocabIdsOffset + kQwenMtpMaxVocabIds * sizeof(uint32_t);
static constexpr size_t kQwenSpecWindowCkptBytes   = 24ull << 20;  // 24 MiB: [0..8 MiB) pre-window galloc + [8..24 MiB) boundary live-across (GDN state deduplicated via A-1)
static constexpr size_t kQwenSpecPreWinCkptBytes   = 8ull << 20;
static constexpr size_t kQwenSpecBndryCkptOffset   = kQwenSpecPreWinCkptBytes;
static constexpr size_t kQwenSpecBndryCkptBytes    = kQwenSpecWindowCkptBytes - kQwenSpecPreWinCkptBytes; // 16 MiB
static constexpr size_t kQwenMtpRecrCkptOffset     = kQwenSpecWindowCkptBytes;
static constexpr size_t kQwenMtpRecrCkptBytes      = 32ull << 20;  // optional MTP slice (not allocated when enable_mtp_slice=false)

static vk_buffer g_qwen_spec_sel_buf;
static vk_buffer g_qwen_spec_ckpt_buf;
static std::mutex g_qwen_spec_buf_mtx;
static std::atomic<uint32_t> g_qwen_mtp_base_vocab_count{0u};
static std::atomic<uint32_t> g_qwen_mtp_active_vocab_count{0u};
static thread_local bool g_qwen_spec_sel_trace_active = false;
static thread_local uint32_t g_qwen_spec_traced_mask_lo = 0u;
static thread_local uint32_t g_qwen_spec_traced_mask_hi = 0u;
static thread_local uint32_t g_qwen_spec_bndry_mask_lo = 0u;
static thread_local uint32_t g_qwen_spec_bndry_mask_hi = 0u;

struct QwenCkptSpan {
    vk_buffer buf;
    vk_buffer ckpt_buf;           // nullptr => g_qwen_spec_ckpt_buf; non-null => external recurrent checkpoint buffer (restore-only!)
    size_t src_off;
    size_t ckpt_off;
    size_t size;
    int16_t state_split = -1;     // -1 = pre-window galloc_buf live-in; >= 0 = recurrent/conv state mutated in split k
    int32_t max_reader_node = -1; // highest graph node index reading this pre-window galloc_buf tensor
};

struct QwenExtRecrEntry {
    vk_buffer_struct * src_raw = nullptr;
    vk_buffer ckpt_buf;
    size_t src_off = 0;
    size_t ckpt_off = 0;
    size_t size = 0;
};
static std::mutex g_qwen_ext_recr_mtx;
static std::vector<QwenExtRecrEntry> g_qwen_ext_recr_entries;
static std::atomic<bool> g_qwen_ext_recr_active{false};

static thread_local std::array<std::vector<QwenCkptSpan>, kQwenSpecSelMaxLayers> g_qwen_spec_bndry_spans{};
static thread_local std::array<const ggml_tensor *, kQwenSpecSelMaxLayers> g_qwen_spec_bndry_prob_node{};
static thread_local std::array<int32_t, kQwenSpecSelMaxLayers> g_qwen_spec_bndry_end_delta{};

static inline void qwen_relax_decode_submit_node_cap(ggml_backend_vk_context * ctx) noexcept {
    // Upstream ggml_backend_vk_graph_compute asserts device->max_nodes_per_submit == 1 on entry, sets it to 256
    // during node recording, and resets it to 1 on exit. On Glimmer 1.5 Decode, kick off Layers 0..1 (~24 GPU nodes)
    // immediately so CPU recording of Layers 2..51 overlaps behind GPU execution, then coalesce the rest into 4096.
    if (!ctx || !ctx->device) {
        return;
    }
    if (g_qwen_spec_sel_trace_active || g_qwen_glim_is_decode_pass || qwen_app_route_is_decode()) {
#if defined(GLIMMER15_NATIVE_TITLE)
        if (ctx->device->max_nodes_per_submit == 256u) {
            ctx->device->max_nodes_per_submit = 4096u;
        }
#else
        if (ctx->device->max_nodes_per_submit == 256u) {
            ctx->device->max_nodes_per_submit = 1536u;
        }
#endif
    }
#if defined(GLIMMER15_NATIVE_TITLE)
    else if ((ctx->submit_pending || ctx->almost_ready_fence_pending) &&
             ctx->device->max_nodes_per_submit == 256u) {
        // Prefill Plan A1: after initial 256-node kick-off submission keeps all 18 WGPs active, coalesce remaining
        // prefill nodes into a single 4096-node command buffer and reset last_total_flops so mid-chunk vk_node_cap_splits
        // and vk_flop_splits drop to zero on 512-token batches!
        ctx->device->max_nodes_per_submit = 4096u;
        ctx->last_total_flops = 0;
    }
#endif
}

static inline void qwen_mark_layer_bndry_captured(unsigned il) noexcept {
    if (il < 32u) g_qwen_spec_bndry_mask_lo |= (1u << il);
    else if (il < 64u) g_qwen_spec_bndry_mask_hi |= (1u << (il - 32u));
}
static inline void qwen_unmark_layer_bndry_captured(unsigned il) noexcept {
    if (il < 32u) g_qwen_spec_bndry_mask_lo &= ~(1u << il);
    else if (il < 64u) g_qwen_spec_bndry_mask_hi &= ~(1u << (il - 32u));
}
static inline bool qwen_is_layer_bndry_captured(unsigned il) noexcept {
    if (il < 32u) return (g_qwen_spec_bndry_mask_lo & (1u << il)) != 0u;
    if (il < 64u) return (g_qwen_spec_bndry_mask_hi & (1u << (il - 32u))) != 0u;
    return false;
}
static inline void qwen_clear_bndry_captures() noexcept {
    g_qwen_spec_bndry_mask_lo = 0u;
    g_qwen_spec_bndry_mask_hi = 0u;
    for (size_t i = 0; i < kQwenSpecSelMaxLayers; ++i) {
        g_qwen_spec_bndry_spans[i].clear();
        g_qwen_spec_bndry_prob_node[i] = nullptr;
        g_qwen_spec_bndry_end_delta[i] = 0;
    }
}

static inline void qwen_mark_layer_traced(unsigned il) noexcept {
    if (il < 32u) g_qwen_spec_traced_mask_lo |= (1u << il);
    else if (il < 64u) g_qwen_spec_traced_mask_hi |= (1u << (il - 32u));
}
static inline void qwen_unmark_layer_traced(unsigned il) noexcept {
    if (il < 32u) g_qwen_spec_traced_mask_lo &= ~(1u << il);
    else if (il < 64u) g_qwen_spec_traced_mask_hi &= ~(1u << (il - 32u));
}
static inline bool qwen_is_layer_traced(unsigned il) noexcept {
    if (il < 32u) return (g_qwen_spec_traced_mask_lo & (1u << il)) != 0u;
    if (il < 64u) return (g_qwen_spec_traced_mask_hi & (1u << (il - 32u))) != 0u;
    return false;
}
static inline void qwen_clear_traced_layers() noexcept {
    g_qwen_spec_traced_mask_lo = 0u;
    g_qwen_spec_traced_mask_hi = 0u;
}

static void qwen_record_topk_sel_trace(
    ggml_backend_vk_context * ctx,
    vk_context & subctx,
    const ggml_cgraph * cgraph,
    int node_idx,
    const ggml_tensor * prob_node,
    const vk_subbuffer & ids_buf,
    const ggml_tensor * ids,
    unsigned il) noexcept
{
    if (!g_qwen_spec_sel_trace_active || !g_qwen_spec_sel_buf || !ids || il >= kQwenSpecSelMaxLayers ||
        ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) ||
        ids->ne[0] <= 0 || ids->ne[1] < 1 || ids->ne[1] > 4 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        !ids_buf.buffer || !subctx || !subctx->s || !subctx->s->buffer) {
        return;
    }
    const size_t row_bytes = static_cast<size_t>(ids->ne[0]) * sizeof(int32_t);
    const size_t n_rows    = static_cast<size_t>(ids->ne[1]);
    const size_t dst_bytes = row_bytes * n_rows;
    if (dst_bytes == 0u || dst_bytes > kQwenSpecSelStrideBytes || ids->nb[1] < row_bytes) {
        return;
    }
    const size_t src_span = (n_rows - 1u) * ids->nb[1] + row_bytes;
    if (ids_buf.offset + src_span > ids_buf.buffer->size) {
        return;
    }

    // Check whether this topk_moe dispatch is the exact final non-empty op before orig_splits[k].i_start
    // (allowing build_moe_cache_slots's trailing GGML_OP_CONT on selected_experts for n_tokens = 2..4).
    bool record_bndry = false;
    const ggml_tensor * trailing_ids_cont = nullptr;
    vk_subbuffer trailing_cont_sb{};
    size_t trailing_cont_off = 0u;
    const auto & bspans = g_qwen_spec_bndry_spans[il];
    if (g_qwen_spec_ckpt_buf && !bspans.empty() && ctx && cgraph && prob_node &&
        g_qwen_spec_bndry_prob_node[il] == prob_node && g_qwen_spec_bndry_end_delta[il] > 0) {
        const int after_fused = node_idx + 1 + static_cast<int>(ctx->num_additional_fused_ops);
        const int split_end   = node_idx + static_cast<int>(g_qwen_spec_bndry_end_delta[il]);
        if (after_fused <= split_end && split_end <= cgraph->n_nodes) {
            record_bndry = true;
            for (int j = after_fused; j < split_end; ++j) {
                ggml_tensor * trailing = cgraph->nodes[j];
                if (!trailing || ggml_vk_is_empty(trailing)) {
                    continue;
                }
                if (!trailing_ids_cont &&
                    trailing->op == GGML_OP_CONT &&
                    trailing->src[0] == ids &&
                    trailing->type == GGML_TYPE_I32 &&
                    ggml_is_contiguous(trailing) &&
                    ggml_nbytes(trailing) == dst_bytes) {
                    const vk_subbuffer csb =
                        _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, trailing, true);
                    const size_t coff = csb.offset + get_misalign_bytes(ctx, trailing);
                    if (csb.buffer && coff + dst_bytes <= csb.buffer->size) {
                        trailing_ids_cont = trailing;
                        trailing_cont_sb  = csb;
                        trailing_cont_off = coff;
                        continue;
                    }
                }
                record_bndry = false;
                trailing_ids_cont = nullptr;
                break;
            }
        }
    }

    vk::CommandBuffer & cmd = subctx->s->buffer->buf;
    if (record_bndry) {
        vk::MemoryBarrier mb_pre(
            vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite,
            vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite);
        cmd.pipelineBarrier(
            vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eTransfer,
            vk::PipelineStageFlagBits::eTransfer,
            {},
            { mb_pre },
            {},
            {});
    } else {
        vk::BufferMemoryBarrier b_pre(
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eTransferRead,
            VK_QUEUE_FAMILY_IGNORED,
            VK_QUEUE_FAMILY_IGNORED,
            ids_buf.buffer->buffer,
            ids_buf.offset,
            src_span);
        cmd.pipelineBarrier(
            vk::PipelineStageFlagBits::eComputeShader,
            vk::PipelineStageFlagBits::eTransfer,
            {},
            {},
            { b_pre },
            {});
    }

    const vk::DeviceSize dst_base = static_cast<vk::DeviceSize>(il) * kQwenSpecSelStrideBytes;
    if (n_rows == 1u || ids->nb[1] == row_bytes) {
        vk::BufferCopy bc(ids_buf.offset, dst_base, dst_bytes);
        cmd.copyBuffer(ids_buf.buffer->buffer, g_qwen_spec_sel_buf->buffer, { bc });
    } else {
        std::array<vk::BufferCopy, 4> bcs{};
        for (size_t r = 0; r < n_rows; ++r) {
            bcs[r] = vk::BufferCopy(ids_buf.offset + r * ids->nb[1], dst_base + r * row_bytes, row_bytes);
        }
        cmd.copyBuffer(ids_buf.buffer->buffer, g_qwen_spec_sel_buf->buffer, static_cast<uint32_t>(n_rows), bcs.data());
    }

    if (record_bndry) {
        if (trailing_ids_cont) {
            if (n_rows == 1u || ids->nb[1] == row_bytes) {
                vk::BufferCopy bc_c(ids_buf.offset, trailing_cont_off, dst_bytes);
                cmd.copyBuffer(ids_buf.buffer->buffer, trailing_cont_sb.buffer->buffer, { bc_c });
            } else {
                std::array<vk::BufferCopy, 4> bcs_c{};
                for (size_t r = 0; r < n_rows; ++r) {
                    bcs_c[r] = vk::BufferCopy(
                        ids_buf.offset + r * ids->nb[1],
                        trailing_cont_off + r * row_bytes,
                        row_bytes);
                }
                cmd.copyBuffer(
                    ids_buf.buffer->buffer,
                    trailing_cont_sb.buffer->buffer,
                    static_cast<uint32_t>(n_rows),
                    bcs_c.data());
            }
            vk::MemoryBarrier mb_cont(
                vk::AccessFlagBits::eTransferWrite,
                vk::AccessFlagBits::eTransferRead);
            cmd.pipelineBarrier(
                vk::PipelineStageFlagBits::eTransfer,
                vk::PipelineStageFlagBits::eTransfer,
                {},
                { mb_cont },
                {},
                {});
        }
        for (const auto & sp : bspans) {
            if (!sp.buf || sp.size == 0u) continue;
            vk::BufferCopy bc(sp.src_off, sp.ckpt_off, sp.size);
            cmd.copyBuffer(sp.buf->buffer, g_qwen_spec_ckpt_buf->buffer, { bc });
        }
        vk::MemoryBarrier mb_post(
            vk::AccessFlagBits::eTransferWrite,
            vk::AccessFlagBits::eHostRead | vk::AccessFlagBits::eTransferRead |
            vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite);
        cmd.pipelineBarrier(
            vk::PipelineStageFlagBits::eTransfer,
            vk::PipelineStageFlagBits::eHost | vk::PipelineStageFlagBits::eTransfer |
            vk::PipelineStageFlagBits::eComputeShader,
            {},
            { mb_post },
            {},
            {});
        qwen_mark_layer_bndry_captured(il);
    } else {
        vk::BufferMemoryBarrier b_post(
            vk::AccessFlagBits::eTransferWrite,
            vk::AccessFlagBits::eHostRead,
            VK_QUEUE_FAMILY_IGNORED,
            VK_QUEUE_FAMILY_IGNORED,
            g_qwen_spec_sel_buf->buffer,
            dst_base,
            dst_bytes);
        cmd.pipelineBarrier(
            vk::PipelineStageFlagBits::eTransfer,
            vk::PipelineStageFlagBits::eHost,
            {},
            {},
            { b_post },
            {});
    }

    qwen_mark_layer_traced(il);
}

static vk_pipeline qwen_create_raw_spv_pipeline(
    vk_device & device,
    const char * name,
    const uint32_t * spv_words,
    size_t spv_bytes,
    uint32_t param_count,
    uint32_t push_const_size,
    std::array<uint32_t, 3> wg_denoms,
    bool require_full_sg = false,
    uint32_t req_sg_size = 0)
{
    vk_pipeline p = std::make_shared<vk_pipeline_struct>();
    p->name = name;
    p->push_constant_size = push_const_size;
    p->parameter_count = param_count;
    p->wg_denoms = wg_denoms;
    p->align = 1;
    p->initialized = true;

    vk::ShaderModuleCreateInfo smci({}, spv_bytes, spv_words);
    p->shader_module = device->device.createShaderModule(smci);

    vk::PushConstantRange pcr(vk::ShaderStageFlagBits::eCompute, 0, push_const_size);
    vk::PipelineLayoutCreateInfo plci({}, device->dsl, pcr);
    p->layout = device->device.createPipelineLayout(plci);

    vk::PipelineShaderStageCreateFlags stage_flags{};
    if (device->subgroup_require_full_support && require_full_sg) {
        stage_flags |= vk::PipelineShaderStageCreateFlagBits::eRequireFullSubgroupsEXT;
    }
    vk::PipelineShaderStageCreateInfo ssci(
        stage_flags,
        vk::ShaderStageFlagBits::eCompute,
        p->shader_module,
        "main",
        nullptr);

    vk::PipelineShaderStageRequiredSubgroupSizeCreateInfoEXT rss{};
    rss.requiredSubgroupSize = req_sg_size;
    if (device->subgroup_size_control && req_sg_size > 0 &&
        device->subgroup_min_size <= req_sg_size && req_sg_size <= device->subgroup_max_size) {
        ssci.setPNext(&rss);
    }

    vk::ComputePipelineCreateInfo cpci({}, ssci, p->layout);
    vk::PipelineRobustnessCreateInfoEXT rci{};
    if (device->pipeline_robustness) {
        rci.storageBuffers = vk::PipelineRobustnessBufferBehaviorEXT::eDisabled;
        rci.uniformBuffers = vk::PipelineRobustnessBufferBehaviorEXT::eDisabled;
        cpci.setPNext(&rci);
    }
    p->pipeline = device->device.createComputePipeline(VK_NULL_HANDLE, cpci).value;
    {
        std::lock_guard<std::mutex> lk(device->compile_mutex);
        device->all_pipelines.push_back(p);
        p->compiled = true;
        p->compile_pending = false;
    }
    return p;
}

static void qwen_ensure_gdn_pipelines(ggml_backend_vk_context * ctx) {
    if (g_qwen_gdn_pipes.bound_dev == ctx->device.get() && g_qwen_gdn_pipes.gdn_gt) {
        return;
    }
    std::lock_guard<std::mutex> lk(g_qwen_gdn_pipe_mtx);
    if (g_qwen_gdn_pipes.bound_dev == ctx->device.get() && g_qwen_gdn_pipes.gdn_gt) {
        return;
    }
    vk_device & dev = ctx->device;
    const uint32_t sg = dev->subgroup_size;
    g_qwen_gdn_pipes.gdn_gt = qwen_create_raw_spv_pipeline(
        dev, "qwen_ps5_gdn_gates", qwen_ps5_gdn_gates_spv, qwen_ps5_gdn_gates_spv_bytes,
        5, sizeof(QwenGdnGatesPushConstants), {64u, 1u, 1u}, false, 0);
    g_qwen_gdn_pipes.gdn_ip = qwen_create_raw_spv_pipeline(
        dev, "qwen_ps5_gdn_inplace", qwen_ps5_gdn_inplace_spv, qwen_ps5_gdn_inplace_spv_bytes,
        8, sizeof(QwenGdnInplacePushConstants), {1u, 1u, 8u}, true, sg);
    g_qwen_gdn_pipes.rng_128 = qwen_create_raw_spv_pipeline(
        dev, "qwen_ps5_rms_norm_gated128", qwen_ps5_rms_norm_gated128_spv, qwen_ps5_rms_norm_gated128_spv_bytes,
        4, sizeof(QwenRng128PushConstants), {128u, 1u, 1u}, true, sg);
    g_qwen_gdn_pipes.gdn_csl = qwen_create_raw_spv_pipeline(
        dev, "qwen_ps5_gdn_conv_silu_l2", qwen_ps5_gdn_conv_silu_l2_spv, qwen_ps5_gdn_conv_silu_l2_spv_bytes,
        3, sizeof(QwenGdnConvSiluL2PushConstants), {128u, 1u, 1u}, true, sg);
    g_qwen_gdn_pipes.gdn_cs1 = qwen_create_raw_spv_pipeline(
        dev, "qwen_ps5_gdn_conv_silu_l2_dec1", qwen_ps5_gdn_conv_silu_l2_dec1_spv, qwen_ps5_gdn_conv_silu_l2_dec1_spv_bytes,
        5, sizeof(QwenGdnConvSiluL2Dec1PushConstants), {128u, 1u, 1u}, true, sg);
    g_qwen_gdn_pipes.argmax_m = qwen_create_raw_spv_pipeline(
        dev, "qwen_ps5_argmax_margin", qwen_ps5_argmax_margin_spv, qwen_ps5_argmax_margin_spv_bytes,
        2, sizeof(QwenArgmaxMarginPushConstants), {256u, 1u, 1u}, sg == 64u, sg == 64u ? sg : 0u);
    if (sg == 64u) {
        g_qwen_gdn_pipes.mtp_sl = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_mtp_shortlist_q8_0", qwen_ps5_mtp_shortlist_q8_0_spv, qwen_ps5_mtp_shortlist_q8_0_spv_bytes,
            4, sizeof(QwenMtpShortlistPushConstants), {256u, 1u, 1u}, true, sg);
#if defined(GLIMMER15_NATIVE_TITLE)
        if (!g_qwen_glim_iq_lut_buf || g_qwen_glim_iq_lut_buf->size < 16384u) {
            if (g_qwen_glim_iq_lut_buf) {
                ggml_vk_destroy_buffer(g_qwen_glim_iq_lut_buf);
            }
            g_qwen_glim_iq_lut_buf = ggml_vk_create_buffer_check(
                dev,
                16384u,
                vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
                vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
            GGML_ASSERT(g_qwen_glim_iq_lut_buf && g_qwen_glim_iq_lut_buf->ptr != nullptr);
            qwen_fill_glim_iq_lut_16k(g_qwen_glim_iq_lut_buf->ptr);
            _mm_sfence();
            g_qwen_glim_plan1234_counts[3].store(1u, std::memory_order_relaxed);
        }
        if (!g_qwen_q4sk_pen_buf || g_qwen_q4sk_pen_buf->size < 4096u) {
            if (g_qwen_q4sk_pen_buf) {
                ggml_vk_destroy_buffer(g_qwen_q4sk_pen_buf);
            }
            g_qwen_q4sk_pen_buf = ggml_vk_create_buffer_check(
                dev,
                4096u,
                vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
                vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
            if (g_qwen_q4sk_pen_buf && g_qwen_q4sk_pen_buf->ptr) {
                std::memset(g_qwen_q4sk_pen_buf->ptr, 0, 4096u);
                _mm_sfence();
            }
        }
        if (g_qwen_glim_enable_gqa16_fa.load(std::memory_order_relaxed)) {
            constexpr size_t kGlimFaSplitBytes = 16ull * 32ull * 36ull * 132ull * sizeof(float); // supports n_tok up to 16
            if (!g_qwen_glim_fa_split_buf || g_qwen_glim_fa_split_buf->size < kGlimFaSplitBytes) {
                if (g_qwen_glim_fa_split_buf) {
                    ggml_vk_destroy_buffer(g_qwen_glim_fa_split_buf);
                }
                g_qwen_glim_fa_split_buf = ggml_vk_create_buffer_check(
                    dev,
                    kGlimFaSplitBytes,
                    vk::MemoryPropertyFlagBits::eDeviceLocal,
                    vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
            }
        }
        g_qwen_gdn_pipes.glim_fgu_iq2_xs_c1 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_ffn_gu_iq2_xs_c1", qwen_ps5_glim_ffn_gu_iq2_xs_c1_spv, qwen_ps5_glim_ffn_gu_iq2_xs_c1_spv_bytes,
            5, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_fgu_iq2_xs_c2 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_ffn_gu_iq2_xs_c2", qwen_ps5_glim_ffn_gu_iq2_xs_c2_spv, qwen_ps5_glim_ffn_gu_iq2_xs_c2_spv_bytes,
            5, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_fgu_iq2_xs_c3 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_ffn_gu_iq2_xs_c3", qwen_ps5_glim_ffn_gu_iq2_xs_c3_spv, qwen_ps5_glim_ffn_gu_iq2_xs_c3_spv_bytes,
            5, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_fgu_iq2_xs_c4 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_ffn_gu_iq2_xs_c4", qwen_ps5_glim_ffn_gu_iq2_xs_c4_spv, qwen_ps5_glim_ffn_gu_iq2_xs_c4_spv_bytes,
            5, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_fgu_iq2_xs_c5 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_ffn_gu_iq2_xs_c5", qwen_ps5_glim_ffn_gu_iq2_xs_c5_spv, qwen_ps5_glim_ffn_gu_iq2_xs_c5_spv_bytes,
            5, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_fgu_iq2_xs_c8 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_ffn_gu_iq2_xs_c8", qwen_ps5_glim_ffn_gu_iq2_xs_c8_spv, qwen_ps5_glim_ffn_gu_iq2_xs_c8_spv_bytes,
            5, sizeof(QwenGlimMatVecPushConstants), {8u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_fgu_iq2_s_c1 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_ffn_gu_iq2_s_c1", qwen_ps5_glim_ffn_gu_iq2_s_c1_spv, qwen_ps5_glim_ffn_gu_iq2_s_c1_spv_bytes,
            5, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_fgu_iq2_s_c2 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_ffn_gu_iq2_s_c2", qwen_ps5_glim_ffn_gu_iq2_s_c2_spv, qwen_ps5_glim_ffn_gu_iq2_s_c2_spv_bytes,
            5, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_fgu_iq2_s_c3 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_ffn_gu_iq2_s_c3", qwen_ps5_glim_ffn_gu_iq2_s_c3_spv, qwen_ps5_glim_ffn_gu_iq2_s_c3_spv_bytes,
            5, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_fgu_iq2_s_c4 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_ffn_gu_iq2_s_c4", qwen_ps5_glim_ffn_gu_iq2_s_c4_spv, qwen_ps5_glim_ffn_gu_iq2_s_c4_spv_bytes,
            5, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_fgu_iq2_s_c5 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_ffn_gu_iq2_s_c5", qwen_ps5_glim_ffn_gu_iq2_s_c5_spv, qwen_ps5_glim_ffn_gu_iq2_s_c5_spv_bytes,
            5, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_fgu_iq2_s_c8 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_ffn_gu_iq2_s_c8", qwen_ps5_glim_ffn_gu_iq2_s_c8_spv, qwen_ps5_glim_ffn_gu_iq2_s_c8_spv_bytes,
            5, sizeof(QwenGlimMatVecPushConstants), {8u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_fgu_iq4_xs_c1 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_ffn_gu_iq4_xs_c1", qwen_ps5_glim_ffn_gu_iq4_xs_c1_spv, qwen_ps5_glim_ffn_gu_iq4_xs_c1_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_fgu_iq4_xs_c2 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_ffn_gu_iq4_xs_c2", qwen_ps5_glim_ffn_gu_iq4_xs_c2_spv, qwen_ps5_glim_ffn_gu_iq4_xs_c2_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_fgu_iq4_xs_c3 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_ffn_gu_iq4_xs_c3", qwen_ps5_glim_ffn_gu_iq4_xs_c3_spv, qwen_ps5_glim_ffn_gu_iq4_xs_c3_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_fgu_iq4_xs_c4 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_ffn_gu_iq4_xs_c4", qwen_ps5_glim_ffn_gu_iq4_xs_c4_spv, qwen_ps5_glim_ffn_gu_iq4_xs_c4_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_fgu_iq4_xs_c5 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_ffn_gu_iq4_xs_c5", qwen_ps5_glim_ffn_gu_iq4_xs_c5_spv, qwen_ps5_glim_ffn_gu_iq4_xs_c5_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_fgu_iq4_xs_c6 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_ffn_gu_iq4_xs_c6", qwen_ps5_glim_ffn_gu_iq4_xs_c6_spv, qwen_ps5_glim_ffn_gu_iq4_xs_c6_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_fgu_iq4_xs_c8 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_ffn_gu_iq4_xs_c8", qwen_ps5_glim_ffn_gu_iq4_xs_c8_spv, qwen_ps5_glim_ffn_gu_iq4_xs_c8_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {8u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_fgu_iq4_xs_c12 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_ffn_gu_iq4_xs_c12", qwen_ps5_glim_ffn_gu_iq4_xs_c12_spv, qwen_ps5_glim_ffn_gu_iq4_xs_c12_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {8u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_qkvg_iq3_xxs_c1 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_qkvg_iq3_xxs_c1", qwen_ps5_glim_qkvg_iq3_xxs_c1_spv, qwen_ps5_glim_qkvg_iq3_xxs_c1_spv_bytes,
            7, sizeof(QwenGlimQkvgPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_qkvg_iq3_xxs_c2 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_qkvg_iq3_xxs_c2", qwen_ps5_glim_qkvg_iq3_xxs_c2_spv, qwen_ps5_glim_qkvg_iq3_xxs_c2_spv_bytes,
            7, sizeof(QwenGlimQkvgPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_qkvg_iq3_xxs_c3 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_qkvg_iq3_xxs_c3", qwen_ps5_glim_qkvg_iq3_xxs_c3_spv, qwen_ps5_glim_qkvg_iq3_xxs_c3_spv_bytes,
            7, sizeof(QwenGlimQkvgPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_qkvg_iq3_xxs_c4 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_qkvg_iq3_xxs_c4", qwen_ps5_glim_qkvg_iq3_xxs_c4_spv, qwen_ps5_glim_qkvg_iq3_xxs_c4_spv_bytes,
            7, sizeof(QwenGlimQkvgPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_qkvg_iq3_xxs_c5 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_qkvg_iq3_xxs_c5", qwen_ps5_glim_qkvg_iq3_xxs_c5_spv, qwen_ps5_glim_qkvg_iq3_xxs_c5_spv_bytes,
            7, sizeof(QwenGlimQkvgPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_qkvg_iq3_xxs_c8 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_qkvg_iq3_xxs_c8", qwen_ps5_glim_qkvg_iq3_xxs_c8_spv, qwen_ps5_glim_qkvg_iq3_xxs_c8_spv_bytes,
            7, sizeof(QwenGlimQkvgPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_qkvg_iq4_xs_c1 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_qkvg_iq4_xs_c1", qwen_ps5_glim_qkvg_iq4_xs_c1_spv, qwen_ps5_glim_qkvg_iq4_xs_c1_spv_bytes,
            6, sizeof(QwenGlimQkvgPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_qkvg_iq4_xs_c2 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_qkvg_iq4_xs_c2", qwen_ps5_glim_qkvg_iq4_xs_c2_spv, qwen_ps5_glim_qkvg_iq4_xs_c2_spv_bytes,
            6, sizeof(QwenGlimQkvgPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_qkvg_iq4_xs_c3 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_qkvg_iq4_xs_c3", qwen_ps5_glim_qkvg_iq4_xs_c3_spv, qwen_ps5_glim_qkvg_iq4_xs_c3_spv_bytes,
            6, sizeof(QwenGlimQkvgPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_qkvg_iq4_xs_c4 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_qkvg_iq4_xs_c4", qwen_ps5_glim_qkvg_iq4_xs_c4_spv, qwen_ps5_glim_qkvg_iq4_xs_c4_spv_bytes,
            6, sizeof(QwenGlimQkvgPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_qkvg_iq4_xs_c5 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_qkvg_iq4_xs_c5", qwen_ps5_glim_qkvg_iq4_xs_c5_spv, qwen_ps5_glim_qkvg_iq4_xs_c5_spv_bytes,
            6, sizeof(QwenGlimQkvgPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_qkvg_iq4_xs_c6 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_qkvg_iq4_xs_c6", qwen_ps5_glim_qkvg_iq4_xs_c6_spv, qwen_ps5_glim_qkvg_iq4_xs_c6_spv_bytes,
            6, sizeof(QwenGlimQkvgPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_qkvg_iq4_xs_c8 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_qkvg_iq4_xs_c8", qwen_ps5_glim_qkvg_iq4_xs_c8_spv, qwen_ps5_glim_qkvg_iq4_xs_c8_spv_bytes,
            6, sizeof(QwenGlimQkvgPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_mmv_iq2_xs_c1 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_mmv_iq2_xs_c1", qwen_ps5_glim_mmv_iq2_xs_c1_spv, qwen_ps5_glim_mmv_iq2_xs_c1_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_mmv_iq2_xs_c2 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_mmv_iq2_xs_c2", qwen_ps5_glim_mmv_iq2_xs_c2_spv, qwen_ps5_glim_mmv_iq2_xs_c2_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_mmv_iq2_xs_c3 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_mmv_iq2_xs_c3", qwen_ps5_glim_mmv_iq2_xs_c3_spv, qwen_ps5_glim_mmv_iq2_xs_c3_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_mmv_iq2_xs_c4 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_mmv_iq2_xs_c4", qwen_ps5_glim_mmv_iq2_xs_c4_spv, qwen_ps5_glim_mmv_iq2_xs_c4_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_mmv_iq2_xs_c5 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_mmv_iq2_xs_c5", qwen_ps5_glim_mmv_iq2_xs_c5_spv, qwen_ps5_glim_mmv_iq2_xs_c5_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_mmv_iq2_xs_c8 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_mmv_iq2_xs_c8", qwen_ps5_glim_mmv_iq2_xs_c8_spv, qwen_ps5_glim_mmv_iq2_xs_c8_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_mmv_iq3_xxs_c1 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_mmv_iq3_xxs_c1", qwen_ps5_glim_mmv_iq3_xxs_c1_spv, qwen_ps5_glim_mmv_iq3_xxs_c1_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_mmv_iq3_xxs_c2 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_mmv_iq3_xxs_c2", qwen_ps5_glim_mmv_iq3_xxs_c2_spv, qwen_ps5_glim_mmv_iq3_xxs_c2_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_mmv_iq3_xxs_c3 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_mmv_iq3_xxs_c3", qwen_ps5_glim_mmv_iq3_xxs_c3_spv, qwen_ps5_glim_mmv_iq3_xxs_c3_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_mmv_iq3_xxs_c4 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_mmv_iq3_xxs_c4", qwen_ps5_glim_mmv_iq3_xxs_c4_spv, qwen_ps5_glim_mmv_iq3_xxs_c4_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_mmv_iq3_xxs_c5 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_mmv_iq3_xxs_c5", qwen_ps5_glim_mmv_iq3_xxs_c5_spv, qwen_ps5_glim_mmv_iq3_xxs_c5_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_mmv_iq3_xxs_c8 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_mmv_iq3_xxs_c8", qwen_ps5_glim_mmv_iq3_xxs_c8_spv, qwen_ps5_glim_mmv_iq3_xxs_c8_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_mmv_iq4_xs_c1 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_mmv_iq4_xs_c1", qwen_ps5_glim_mmv_iq4_xs_c1_spv, qwen_ps5_glim_mmv_iq4_xs_c1_spv_bytes,
            3, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_mmv_iq4_xs_c2 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_mmv_iq4_xs_c2", qwen_ps5_glim_mmv_iq4_xs_c2_spv, qwen_ps5_glim_mmv_iq4_xs_c2_spv_bytes,
            3, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_mmv_iq4_xs_c3 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_mmv_iq4_xs_c3", qwen_ps5_glim_mmv_iq4_xs_c3_spv, qwen_ps5_glim_mmv_iq4_xs_c3_spv_bytes,
            3, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_mmv_iq4_xs_c4 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_mmv_iq4_xs_c4", qwen_ps5_glim_mmv_iq4_xs_c4_spv, qwen_ps5_glim_mmv_iq4_xs_c4_spv_bytes,
            3, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_mmv_iq4_xs_c5 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_mmv_iq4_xs_c5", qwen_ps5_glim_mmv_iq4_xs_c5_spv, qwen_ps5_glim_mmv_iq4_xs_c5_spv_bytes,
            3, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_mmv_iq4_xs_c6 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_mmv_iq4_xs_c6", qwen_ps5_glim_mmv_iq4_xs_c6_spv, qwen_ps5_glim_mmv_iq4_xs_c6_spv_bytes,
            3, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_mmv_iq4_xs_c8 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_mmv_iq4_xs_c8", qwen_ps5_glim_mmv_iq4_xs_c8_spv, qwen_ps5_glim_mmv_iq4_xs_c8_spv_bytes,
            3, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_mmv_iq4_xs_c12 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_mmv_iq4_xs_c12", qwen_ps5_glim_mmv_iq4_xs_c12_spv, qwen_ps5_glim_mmv_iq4_xs_c12_spv_bytes,
            3, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_wog_iq2_xs_c1 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_wog_iq2_xs_c1", qwen_ps5_glim_wog_iq2_xs_c1_spv, qwen_ps5_glim_wog_iq2_xs_c1_spv_bytes,
            5, sizeof(QwenGlimWogPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_wog_iq2_xs_c2 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_wog_iq2_xs_c2", qwen_ps5_glim_wog_iq2_xs_c2_spv, qwen_ps5_glim_wog_iq2_xs_c2_spv_bytes,
            5, sizeof(QwenGlimWogPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_wog_iq2_xs_c3 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_wog_iq2_xs_c3", qwen_ps5_glim_wog_iq2_xs_c3_spv, qwen_ps5_glim_wog_iq2_xs_c3_spv_bytes,
            5, sizeof(QwenGlimWogPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_wog_iq2_xs_c4 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_wog_iq2_xs_c4", qwen_ps5_glim_wog_iq2_xs_c4_spv, qwen_ps5_glim_wog_iq2_xs_c4_spv_bytes,
            5, sizeof(QwenGlimWogPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_wog_iq2_xs_c5 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_wog_iq2_xs_c5", qwen_ps5_glim_wog_iq2_xs_c5_spv, qwen_ps5_glim_wog_iq2_xs_c5_spv_bytes,
            5, sizeof(QwenGlimWogPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_wog_iq2_xs_c8 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_wog_iq2_xs_c8", qwen_ps5_glim_wog_iq2_xs_c8_spv, qwen_ps5_glim_wog_iq2_xs_c8_spv_bytes,
            5, sizeof(QwenGlimWogPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_wog_iq3_xxs_c1 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_wog_iq3_xxs_c1", qwen_ps5_glim_wog_iq3_xxs_c1_spv, qwen_ps5_glim_wog_iq3_xxs_c1_spv_bytes,
            5, sizeof(QwenGlimWogPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_wog_iq3_xxs_c2 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_wog_iq3_xxs_c2", qwen_ps5_glim_wog_iq3_xxs_c2_spv, qwen_ps5_glim_wog_iq3_xxs_c2_spv_bytes,
            5, sizeof(QwenGlimWogPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_wog_iq3_xxs_c3 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_wog_iq3_xxs_c3", qwen_ps5_glim_wog_iq3_xxs_c3_spv, qwen_ps5_glim_wog_iq3_xxs_c3_spv_bytes,
            5, sizeof(QwenGlimWogPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_wog_iq3_xxs_c4 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_wog_iq3_xxs_c4", qwen_ps5_glim_wog_iq3_xxs_c4_spv, qwen_ps5_glim_wog_iq3_xxs_c4_spv_bytes,
            5, sizeof(QwenGlimWogPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_wog_iq3_xxs_c5 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_wog_iq3_xxs_c5", qwen_ps5_glim_wog_iq3_xxs_c5_spv, qwen_ps5_glim_wog_iq3_xxs_c5_spv_bytes,
            5, sizeof(QwenGlimWogPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_wog_iq3_xxs_c8 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_wog_iq3_xxs_c8", qwen_ps5_glim_wog_iq3_xxs_c8_spv, qwen_ps5_glim_wog_iq3_xxs_c8_spv_bytes,
            5, sizeof(QwenGlimWogPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_wog_iq4_xs_c1 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_wog_iq4_xs_c1", qwen_ps5_glim_wog_iq4_xs_c1_spv, qwen_ps5_glim_wog_iq4_xs_c1_spv_bytes,
            4, sizeof(QwenGlimWogPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_wog_iq4_xs_c2 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_wog_iq4_xs_c2", qwen_ps5_glim_wog_iq4_xs_c2_spv, qwen_ps5_glim_wog_iq4_xs_c2_spv_bytes,
            4, sizeof(QwenGlimWogPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_wog_iq4_xs_c3 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_wog_iq4_xs_c3", qwen_ps5_glim_wog_iq4_xs_c3_spv, qwen_ps5_glim_wog_iq4_xs_c3_spv_bytes,
            4, sizeof(QwenGlimWogPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_wog_iq4_xs_c4 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_wog_iq4_xs_c4", qwen_ps5_glim_wog_iq4_xs_c4_spv, qwen_ps5_glim_wog_iq4_xs_c4_spv_bytes,
            4, sizeof(QwenGlimWogPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_wog_iq4_xs_c5 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_wog_iq4_xs_c5", qwen_ps5_glim_wog_iq4_xs_c5_spv, qwen_ps5_glim_wog_iq4_xs_c5_spv_bytes,
            4, sizeof(QwenGlimWogPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_wog_iq4_xs_c6 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_wog_iq4_xs_c6", qwen_ps5_glim_wog_iq4_xs_c6_spv, qwen_ps5_glim_wog_iq4_xs_c6_spv_bytes,
            4, sizeof(QwenGlimWogPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_wog_iq4_xs_c8 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_wog_iq4_xs_c8", qwen_ps5_glim_wog_iq4_xs_c8_spv, qwen_ps5_glim_wog_iq4_xs_c8_spv_bytes,
            4, sizeof(QwenGlimWogPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_gemm_iq2_xs = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_gemm_iq2_xs", qwen_ps5_glim_gemm_iq2_xs_spv, qwen_ps5_glim_gemm_iq2_xs_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {128u, 64u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_gemm_iq2_s = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_gemm_iq2_s", qwen_ps5_glim_gemm_iq2_s_spv, qwen_ps5_glim_gemm_iq2_s_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {128u, 64u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_gemm_iq3_xxs = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_gemm_iq3_xxs", qwen_ps5_glim_gemm_iq3_xxs_spv, qwen_ps5_glim_gemm_iq3_xxs_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {128u, 64u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_gemm_iq4_xs = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_gemm_iq4_xs", qwen_ps5_glim_gemm_iq4_xs_spv, qwen_ps5_glim_gemm_iq4_xs_spv_bytes,
            3, sizeof(QwenGlimMatVecPushConstants), {128u, 64u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_gemm_m_iq2_xs = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_gemm_m_iq2_xs", qwen_ps5_glim_gemm_m_iq2_xs_spv, qwen_ps5_glim_gemm_m_iq2_xs_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {64u, 32u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_gemm_m_iq2_s = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_gemm_m_iq2_s", qwen_ps5_glim_gemm_m_iq2_s_spv, qwen_ps5_glim_gemm_m_iq2_s_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {64u, 32u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_gemm_m_iq3_xxs = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_gemm_m_iq3_xxs", qwen_ps5_glim_gemm_m_iq3_xxs_spv, qwen_ps5_glim_gemm_m_iq3_xxs_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {64u, 32u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_gemm_m_iq4_xs = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_gemm_m_iq4_xs", qwen_ps5_glim_gemm_m_iq4_xs_spv, qwen_ps5_glim_gemm_m_iq4_xs_spv_bytes,
            3, sizeof(QwenGlimMatVecPushConstants), {64u, 32u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_gemm_d_iq2_xs = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_gemm_d_iq2_xs", qwen_ps5_glim_gemm_d_iq2_xs_spv, qwen_ps5_glim_gemm_d_iq2_xs_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {128u, 16u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_gemm_d_iq2_s = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_gemm_d_iq2_s", qwen_ps5_glim_gemm_d_iq2_s_spv, qwen_ps5_glim_gemm_d_iq2_s_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {128u, 16u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_gemm_d_iq3_xxs = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_gemm_d_iq3_xxs", qwen_ps5_glim_gemm_d_iq3_xxs_spv, qwen_ps5_glim_gemm_d_iq3_xxs_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {128u, 16u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_gemm_d_iq4_xs = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_gemm_d_iq4_xs", qwen_ps5_glim_gemm_d_iq4_xs_spv, qwen_ps5_glim_gemm_d_iq4_xs_spv_bytes,
            3, sizeof(QwenGlimMatVecPushConstants), {128u, 16u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_qkvg_gemm_iq4_xs = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_qkvg_gemm_iq4_xs", qwen_ps5_glim_qkvg_gemm_iq4_xs_spv, qwen_ps5_glim_qkvg_gemm_iq4_xs_spv_bytes,
            6, sizeof(QwenGlimMatVecPushConstants), {128u, 64u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_qkvg_gemm_m_iq4_xs = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_qkvg_gemm_m_iq4_xs", qwen_ps5_glim_qkvg_gemm_m_iq4_xs_spv, qwen_ps5_glim_qkvg_gemm_m_iq4_xs_spv_bytes,
            6, sizeof(QwenGlimMatVecPushConstants), {64u, 32u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_qkvg_gemm_d_iq4_xs = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_qkvg_gemm_d_iq4_xs", qwen_ps5_glim_qkvg_gemm_d_iq4_xs_spv, qwen_ps5_glim_qkvg_gemm_d_iq4_xs_spv_bytes,
            6, sizeof(QwenGlimMatVecPushConstants), {128u, 16u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_fgu_gemm_iq4_xs = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_fgu_gemm_iq4_xs", qwen_ps5_glim_fgu_gemm_iq4_xs_spv, qwen_ps5_glim_fgu_gemm_iq4_xs_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {64u, 64u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_fgu_gemm_d_iq4_xs = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_fgu_gemm_d_iq4_xs", qwen_ps5_glim_fgu_gemm_d_iq4_xs_spv, qwen_ps5_glim_fgu_gemm_d_iq4_xs_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {64u, 16u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_pnp = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_pnp_eq6656", qwen_ps5_glim_pnp_eq6656_spv, qwen_ps5_glim_pnp_eq6656_spv_bytes,
            6, sizeof(QwenGlimPnpPushConstants), {1u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_pnp_fp16 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_pnp_fp16", qwen_ps5_glim_pnp_fp16_spv, qwen_ps5_glim_pnp_fp16_spv_bytes,
            6, sizeof(QwenGlimPnpPushConstants), {1u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_qknr = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_qknorm_rope", qwen_ps5_glim_qknorm_rope_spv, qwen_ps5_glim_qknorm_rope_spv_bytes,
            6, sizeof(QwenGlimQkNormRopePushConstants), {1u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_eagle_prep = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_eagle_prep", qwen_ps5_glim_eagle_prep_spv, qwen_ps5_glim_eagle_prep_spv_bytes,
            3, sizeof(QwenGlimEaglePrepPushConstants), {1u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_eagle_swa = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_eagle_swa", qwen_ps5_glim_eagle_swa_spv, qwen_ps5_glim_eagle_swa_spv_bytes,
            4, sizeof(QwenGlimEagleSwaPushConstants), {1u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_eagle_lmh_sl = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_eagle_lmh_sl", qwen_ps5_glim_eagle_lmh_sl_spv, qwen_ps5_glim_eagle_lmh_sl_spv_bytes,
            5, sizeof(QwenGlimEagleLmhSlPushConstants), {1u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_dflash2_ops = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_dflash2_ops", qwen_ps5_glim_dflash2_ops_spv, qwen_ps5_glim_dflash2_ops_spv_bytes,
            4, sizeof(QwenGlimDflash2OpsPushConstants), {1u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_dflash2_attn = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_dflash2_attn", qwen_ps5_glim_dflash2_attn_spv, qwen_ps5_glim_dflash2_attn_spv_bytes,
            4, sizeof(QwenGlimDflash2AttnPushConstants), {1u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_dflash2_lmh_sl_iq3_xxs = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_dflash2_lmh_sl_iq3_xxs",
            qwen_ps5_glim_dflash2_lmh_sl_iq3_xxs_spv, qwen_ps5_glim_dflash2_lmh_sl_iq3_xxs_spv_bytes,
            5, sizeof(QwenGlimDf2LmhSlPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_dflash2_lmh_sl_iq4_xs = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_dflash2_lmh_sl_iq4_xs",
            qwen_ps5_glim_dflash2_lmh_sl_iq4_xs_spv, qwen_ps5_glim_dflash2_lmh_sl_iq4_xs_spv_bytes,
            4, sizeof(QwenGlimDf2LmhSlPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_lmh_top2_iq3_xxs_c1 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_lmh_top2_iq3_xxs_c1",
            qwen_ps5_glim_lmh_top2_iq3_xxs_c1_spv, qwen_ps5_glim_lmh_top2_iq3_xxs_c1_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_lmh_top2_iq3_xxs_c2 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_lmh_top2_iq3_xxs_c2",
            qwen_ps5_glim_lmh_top2_iq3_xxs_c2_spv, qwen_ps5_glim_lmh_top2_iq3_xxs_c2_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_lmh_top2_iq3_xxs_c3 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_lmh_top2_iq3_xxs_c3",
            qwen_ps5_glim_lmh_top2_iq3_xxs_c3_spv, qwen_ps5_glim_lmh_top2_iq3_xxs_c3_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_lmh_top2_iq3_xxs_c4 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_lmh_top2_iq3_xxs_c4",
            qwen_ps5_glim_lmh_top2_iq3_xxs_c4_spv, qwen_ps5_glim_lmh_top2_iq3_xxs_c4_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_lmh_top2_iq3_xxs_c5 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_lmh_top2_iq3_xxs_c5",
            qwen_ps5_glim_lmh_top2_iq3_xxs_c5_spv, qwen_ps5_glim_lmh_top2_iq3_xxs_c5_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_lmh_top2_iq3_xxs_c8 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_lmh_top2_iq3_xxs_c8",
            qwen_ps5_glim_lmh_top2_iq3_xxs_c8_spv, qwen_ps5_glim_lmh_top2_iq3_xxs_c8_spv_bytes,
            4, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_lmh_top2_iq4_xs_c1 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_lmh_top2_iq4_xs_c1",
            qwen_ps5_glim_lmh_top2_iq4_xs_c1_spv, qwen_ps5_glim_lmh_top2_iq4_xs_c1_spv_bytes,
            3, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_lmh_top2_iq4_xs_c2 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_lmh_top2_iq4_xs_c2",
            qwen_ps5_glim_lmh_top2_iq4_xs_c2_spv, qwen_ps5_glim_lmh_top2_iq4_xs_c2_spv_bytes,
            3, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_lmh_top2_iq4_xs_c3 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_lmh_top2_iq4_xs_c3",
            qwen_ps5_glim_lmh_top2_iq4_xs_c3_spv, qwen_ps5_glim_lmh_top2_iq4_xs_c3_spv_bytes,
            3, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_lmh_top2_iq4_xs_c4 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_lmh_top2_iq4_xs_c4",
            qwen_ps5_glim_lmh_top2_iq4_xs_c4_spv, qwen_ps5_glim_lmh_top2_iq4_xs_c4_spv_bytes,
            3, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_lmh_top2_iq4_xs_c5 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_lmh_top2_iq4_xs_c5",
            qwen_ps5_glim_lmh_top2_iq4_xs_c5_spv, qwen_ps5_glim_lmh_top2_iq4_xs_c5_spv_bytes,
            3, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_lmh_top2_iq4_xs_c6 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_lmh_top2_iq4_xs_c6",
            qwen_ps5_glim_lmh_top2_iq4_xs_c6_spv, qwen_ps5_glim_lmh_top2_iq4_xs_c6_spv_bytes,
            3, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_lmh_top2_iq4_xs_c8 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_lmh_top2_iq4_xs_c8",
            qwen_ps5_glim_lmh_top2_iq4_xs_c8_spv, qwen_ps5_glim_lmh_top2_iq4_xs_c8_spv_bytes,
            3, sizeof(QwenGlimMatVecPushConstants), {16u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_gqa16_fa = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_gqa16_fa",
            qwen_ps5_glim_gqa16_fa_spv, qwen_ps5_glim_gqa16_fa_spv_bytes,
            6, sizeof(QwenGlimGqa16FaPushConstants), {1u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_gqa16_fa_c8 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_gqa16_fa_c8",
            qwen_ps5_glim_gqa16_fa_c8_spv, qwen_ps5_glim_gqa16_fa_c8_spv_bytes,
            6, sizeof(QwenGlimGqa16FaPushConstants), {1u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.q4sk_extract = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_q4sk_extract",
            qwen_ps5_q4sk_extract_spv, qwen_ps5_q4sk_extract_spv_bytes,
            4, sizeof(QwenQ4skExtractPushConstants), {1u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_gqa16_prefill_fa = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_gqa16_prefill_fa",
            qwen_ps5_glim_gqa16_prefill_fa_spv, qwen_ps5_glim_gqa16_prefill_fa_spv_bytes,
            5, sizeof(QwenGlimGqa16PrefillFaPushConstants), {1u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_pack_x_fp16 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_pack_x_fp16",
            qwen_ps5_glim_pack_x_fp16_spv, qwen_ps5_glim_pack_x_fp16_spv_bytes,
            3, sizeof(QwenGlimPackXFp16PushConstants), {1u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_gemm_fp16_128x128 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_gemm_fp16_128x128",
            qwen_ps5_glim_gemm_fp16_128x128_spv, qwen_ps5_glim_gemm_fp16_128x128_spv_bytes,
            3, sizeof(QwenGlimFp16GemmPushConstants), {1u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_qkvg_gemm_fp16_128x128 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_qkvg_gemm_fp16_128x128",
            qwen_ps5_glim_qkvg_gemm_fp16_128x128_spv, qwen_ps5_glim_qkvg_gemm_fp16_128x128_spv_bytes,
            6, sizeof(QwenGlimFp16GemmPushConstants), {1u, 1u, 1u}, true, sg);
        g_qwen_gdn_pipes.glim_fgu_gemm_fp16_128x128 = qwen_create_raw_spv_pipeline(
            dev, "qwen_ps5_glim_fgu_gemm_fp16_128x128",
            qwen_ps5_glim_fgu_gemm_fp16_128x128_spv, qwen_ps5_glim_fgu_gemm_fp16_128x128_spv_bytes,
            4, sizeof(QwenGlimFp16GemmPushConstants), {1u, 1u, 1u}, true, sg);
#endif
    }
    g_qwen_gdn_pipes.bound_dev = dev.get();
}

static inline uint32_t qwen_f32_off(const ggml_backend_vk_context * ctx, const ggml_tensor * t) {
    return static_cast<uint32_t>(get_misalign_bytes(ctx, t) / sizeof(float));
}

} // namespace

extern "C" __attribute__((visibility("default"))) void qwen_gdn_conv_l2_stats(uint64_t * out2) noexcept {
    if (!out2) return;
    out2[0] = g_qwen_gdn_counts[3].load(std::memory_order_relaxed);
    out2[1] = g_qwen_gdn_counts[4].load(std::memory_order_relaxed);
}

extern "C" __attribute__((visibility("default"))) void qwen_gdn_fused_stats(uint64_t * out3) noexcept {
    if (!out3) return;
    for (int i = 0; i < 3; ++i) {
        out3[i] = g_qwen_gdn_counts[i].load(std::memory_order_relaxed);
    }
}

extern "C" __attribute__((visibility("default"))) uint64_t qwen_gpu_cache_rank_dispatch_count() noexcept {
    return g_qwen_gpu_cache_rank_dispatches.load(std::memory_order_relaxed);
}

extern "C" __attribute__((visibility("default"))) uint64_t qwen_argmax_margin_dispatch_count() noexcept {
    return g_qwen_argmax_margin_dispatches.load(std::memory_order_relaxed);
}

extern "C" __attribute__((visibility("default"))) uint64_t qwen_mtp_shortlist_dispatch_count() noexcept {
    return g_qwen_mtp_shortlist_dispatches.load(std::memory_order_relaxed);
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_fused_stats(uint64_t * out3) noexcept {
    if (!out3) return;
    for (int i = 0; i < 3; ++i) {
        out3[i] = g_qwen_glim_fused_counts[i].load(std::memory_order_relaxed);
    }
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_stage_a_stats(uint64_t * out4) noexcept {
    if (!out4) return;
    for (int i = 0; i < 4; ++i) {
        out4[i] = g_qwen_glim_stage_a_counts[i].load(std::memory_order_relaxed);
    }
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_stage_b_stats(uint64_t * out5) noexcept {
    if (!out5) return;
    for (int i = 0; i < 5; ++i) {
        out5[i] = g_qwen_glim_stage_b_counts[i].load(std::memory_order_relaxed);
    }
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_plan1234_stats(uint64_t * out4) noexcept {
    if (!out4) return;
    for (int i = 0; i < 4; ++i) {
        out4[i] = g_qwen_glim_plan1234_counts[i].load(std::memory_order_relaxed);
    }
}

#if defined(GLIMMER15_NATIVE_TITLE)
namespace {
#pragma pack(push, 1)
struct QwenRawBlockIQ2XS {
    uint16_t d;
    uint16_t qs[32];
    uint8_t  scales[8];
};
static_assert(sizeof(QwenRawBlockIQ2XS) == 74, "QwenRawBlockIQ2XS size");

struct QwenRawBlockIQ2S {
    uint16_t d;
    uint8_t  qs[64];
    uint8_t  qh[8];
    uint8_t  scales[8];
};
static_assert(sizeof(QwenRawBlockIQ2S) == 82, "QwenRawBlockIQ2S size");

struct QwenRawBlockIQ3XXS {
    uint16_t d;
    uint8_t  qs[96];
};
static_assert(sizeof(QwenRawBlockIQ3XXS) == 98, "QwenRawBlockIQ3XXS size");

struct QwenRawBlockIQ4XS {
    uint16_t d;
    uint16_t scales_h;
    uint8_t  scales_l[4];
    uint8_t  qs[128];
};
static_assert(sizeof(QwenRawBlockIQ4XS) == 136, "QwenRawBlockIQ4XS size");
#pragma pack(pop)

static void qwen_transpose_iq2_xs_4rows(const uint8_t * src4, uint8_t * dst4, uint32_t num_blocks_per_row) noexcept {
    const size_t row_bytes = size_t(num_blocks_per_row) * 74u;
    auto * dst_u32 = reinterpret_cast<uint32_t *>(dst4);
    const uint32_t n_pairs = num_blocks_per_row >> 1u;
    for (uint32_t p = 0; p < n_pairs; ++p) {
        uint32_t * tile = dst_u32 + size_t(p) * 148u;
        const QwenRawBlockIQ2XS * blk[4][2];
        for (uint32_t r = 0; r < 4; ++r) {
            const auto * rbase = reinterpret_cast<const QwenRawBlockIQ2XS *>(src4 + r * row_bytes);
            blk[r][0] = &rbase[2u * p + 0u];
            blk[r][1] = &rbase[2u * p + 1u];
        }
        for (uint32_t lane = 0; lane < 64; ++lane) {
            const uint32_t ix2    = lane >> 5u;
            const uint32_t itid32 = lane & 31u;
            tile[2u * lane + 0u] = uint32_t(blk[0][ix2]->qs[itid32]) | (uint32_t(blk[1][ix2]->qs[itid32]) << 16u);
            tile[2u * lane + 1u] = uint32_t(blk[2][ix2]->qs[itid32]) | (uint32_t(blk[3][ix2]->qs[itid32]) << 16u);
        }
        for (uint32_t ix2 = 0; ix2 < 2; ++ix2) {
            for (uint32_t w = 0; w < 8; ++w) {
                uint32_t packed = 0;
                for (uint32_t half = 0; half < 2; ++half) {
                    const uint32_t sub16 = 2u * w + half;
                    const uint32_t ib32  = sub16 >> 1u;
                    const uint32_t nsh   = 4u * (sub16 & 1u);
                    uint32_t nib4 = 0;
                    for (uint32_t r = 0; r < 4; ++r) {
                        const uint32_t nib = (uint32_t(blk[r][ix2]->scales[ib32]) >> nsh) & 0xFu;
                        nib4 |= (nib << (4u * r));
                    }
                    packed |= (nib4 << (16u * half));
                }
                tile[128u + ix2 * 8u + w] = packed;
            }
        }
        for (uint32_t ix2 = 0; ix2 < 2; ++ix2) {
            tile[144u + 2u * ix2 + 0u] = uint32_t(blk[0][ix2]->d) | (uint32_t(blk[1][ix2]->d) << 16u);
            tile[144u + 2u * ix2 + 1u] = uint32_t(blk[2][ix2]->d) | (uint32_t(blk[3][ix2]->d) << 16u);
        }
    }
}

static void qwen_transpose_iq2_s_4rows(const uint8_t * src4, uint8_t * dst4, uint32_t num_blocks_per_row) noexcept {
    const size_t row_bytes = size_t(num_blocks_per_row) * 82u;
    auto * dst_u32 = reinterpret_cast<uint32_t *>(dst4);
    const uint32_t n_pairs = num_blocks_per_row >> 1u;
    for (uint32_t p = 0; p < n_pairs; ++p) {
        uint32_t * tile = dst_u32 + size_t(p) * 164u;
        const QwenRawBlockIQ2S * blk[4][2];
        for (uint32_t r = 0; r < 4; ++r) {
            const auto * rbase = reinterpret_cast<const QwenRawBlockIQ2S *>(src4 + r * row_bytes);
            blk[r][0] = &rbase[2u * p + 0u];
            blk[r][1] = &rbase[2u * p + 1u];
        }
        for (uint32_t lane = 0; lane < 64; ++lane) {
            const uint32_t ix2    = lane >> 5u;
            const uint32_t itid32 = lane & 31u;
            const auto pack_qs_sg = [&](uint32_t r) -> uint32_t {
                return uint32_t(blk[r][ix2]->qs[itid32]) | (uint32_t(blk[r][ix2]->qs[32u + itid32]) << 8u);
            };
            tile[2u * lane + 0u] = pack_qs_sg(0) | (pack_qs_sg(1) << 16u);
            tile[2u * lane + 1u] = pack_qs_sg(2) | (pack_qs_sg(3) << 16u);
        }
        for (uint32_t w = 0; w < 16; ++w) {
            uint32_t packed_qh = 0;
            for (uint32_t b = 0; b < 4; ++b) {
                const uint32_t lane   = 4u * w + b;
                const uint32_t ix2    = lane >> 5u;
                const uint32_t itid32 = lane & 31u;
                const uint32_t ib32   = itid32 >> 2u;
                const uint32_t qsh    = 2u * (itid32 & 3u);
                uint32_t qh_byte = 0;
                for (uint32_t r = 0; r < 4; ++r) {
                    const uint32_t bits2 = (uint32_t(blk[r][ix2]->qh[ib32]) >> qsh) & 3u;
                    qh_byte |= (bits2 << (2u * r));
                }
                packed_qh |= (qh_byte << (8u * b));
            }
            tile[128u + w] = packed_qh;
        }
        for (uint32_t ix2 = 0; ix2 < 2; ++ix2) {
            for (uint32_t w = 0; w < 8; ++w) {
                uint32_t packed = 0;
                for (uint32_t half = 0; half < 2; ++half) {
                    const uint32_t sub16 = 2u * w + half;
                    const uint32_t ib32  = sub16 >> 1u;
                    const uint32_t nsh   = 4u * (sub16 & 1u);
                    uint32_t nib4 = 0;
                    for (uint32_t r = 0; r < 4; ++r) {
                        const uint32_t nib = (uint32_t(blk[r][ix2]->scales[ib32]) >> nsh) & 0xFu;
                        nib4 |= (nib << (4u * r));
                    }
                    packed |= (nib4 << (16u * half));
                }
                tile[144u + ix2 * 8u + w] = packed;
            }
        }
        for (uint32_t ix2 = 0; ix2 < 2; ++ix2) {
            tile[160u + 2u * ix2 + 0u] = uint32_t(blk[0][ix2]->d) | (uint32_t(blk[1][ix2]->d) << 16u);
            tile[160u + 2u * ix2 + 1u] = uint32_t(blk[2][ix2]->d) | (uint32_t(blk[3][ix2]->d) << 16u);
        }
    }
}

static void qwen_transpose_iq3_xxs_4rows(const uint8_t * src4, uint8_t * dst4, uint32_t num_blocks_per_row) noexcept {
    const size_t row_bytes = size_t(num_blocks_per_row) * 98u;
    auto * dst_u32 = reinterpret_cast<uint32_t *>(dst4);
    const uint32_t n_pairs = num_blocks_per_row >> 1u;
    for (uint32_t p = 0; p < n_pairs; ++p) {
        uint32_t * tile = dst_u32 + size_t(p) * 196u;
        const QwenRawBlockIQ3XXS * blk[4][2];
        for (uint32_t r = 0; r < 4; ++r) {
            const auto * rbase = reinterpret_cast<const QwenRawBlockIQ3XXS *>(src4 + r * row_bytes);
            blk[r][0] = &rbase[2u * p + 0u];
            blk[r][1] = &rbase[2u * p + 1u];
        }
        for (uint32_t lane = 0; lane < 64; ++lane) {
            const uint32_t ix2    = lane >> 5u;
            const uint32_t itid32 = lane & 31u;
            uint16_t q[4];
            for (uint32_t r = 0; r < 4; ++r) {
                std::memcpy(&q[r], &blk[r][ix2]->qs[2u * itid32], 2);
            }
            tile[2u * lane + 0u] = uint32_t(q[0]) | (uint32_t(q[1]) << 16u);
            tile[2u * lane + 1u] = uint32_t(q[2]) | (uint32_t(q[3]) << 16u);
        }
        for (uint32_t ix2 = 0; ix2 < 2; ++ix2) {
            for (uint32_t ib32 = 0; ib32 < 8; ++ib32) {
                for (uint32_t r = 0; r < 4; ++r) {
                    uint32_t ss = 0;
                    std::memcpy(&ss, &blk[r][ix2]->qs[64u + 4u * ib32], 4);
                    tile[128u + (ix2 * 8u + ib32) * 4u + r] = ss;
                }
            }
        }
        for (uint32_t ix2 = 0; ix2 < 2; ++ix2) {
            tile[192u + 2u * ix2 + 0u] = uint32_t(blk[0][ix2]->d) | (uint32_t(blk[1][ix2]->d) << 16u);
            tile[192u + 2u * ix2 + 1u] = uint32_t(blk[2][ix2]->d) | (uint32_t(blk[3][ix2]->d) << 16u);
        }
    }
}

static void qwen_transpose_iq4_xs_4rows(const uint8_t * src4, uint8_t * dst4, uint32_t num_blocks_per_row) noexcept {
    const size_t row_bytes = size_t(num_blocks_per_row) * 136u;
    auto * dst_u32 = reinterpret_cast<uint32_t *>(dst4);
    const uint32_t n_pairs = num_blocks_per_row >> 1u;
    for (uint32_t p = 0; p < n_pairs; ++p) {
        uint32_t * tile = dst_u32 + size_t(p) * 272u;
        const QwenRawBlockIQ4XS * blk[4][2];
        for (uint32_t r = 0; r < 4; ++r) {
            const auto * rbase = reinterpret_cast<const QwenRawBlockIQ4XS *>(src4 + r * row_bytes);
            blk[r][0] = &rbase[2u * p + 0u];
            blk[r][1] = &rbase[2u * p + 1u];
        }
        for (uint32_t lane = 0; lane < 64; ++lane) {
            const uint32_t ix2    = lane >> 5u;
            const uint32_t itid32 = lane & 31u;
            for (uint32_t r = 0; r < 4; ++r) {
                uint32_t q32 = 0;
                std::memcpy(&q32, &blk[r][ix2]->qs[4u * itid32], 4);
                tile[4u * lane + r] = q32;
            }
        }
        for (uint32_t ix2 = 0; ix2 < 2; ++ix2) {
            for (uint32_t r = 0; r < 4; ++r) {
                uint32_t sl32 = 0;
                std::memcpy(&sl32, blk[r][ix2]->scales_l, 4);
                tile[256u + 4u * ix2 + r] = uint32_t(blk[r][ix2]->d) | (uint32_t(blk[r][ix2]->scales_h) << 16u);
                tile[264u + 4u * ix2 + r] = sl32;
            }
        }
    }
}
} // namespace

extern "C" __attribute__((visibility("default"))) void qwen_vk_transpose_tensors_soa4(
    ggml_backend_t vk_be, ggml_tensor * const * tensors, size_t count) noexcept
{
    if (!vk_be || !tensors || count == 0) return;
    auto * ctx = static_cast<ggml_backend_vk_context *>(vk_be->context);
    if (!ctx || !ctx->device || ctx->device->subgroup_size != 64u) return;

    const auto t0 = std::chrono::steady_clock::now();
    ggml_backend_synchronize(vk_be);
    _mm_mfence();

    struct Soa4Job {
        ggml_tensor * tensor;
        uint8_t *     buf_base;
        size_t        buf_size;
        size_t        tensor_off;
        uint32_t      nblk_row;
        size_t        row4_bytes;
        uint32_t      r4_begin;
        uint32_t      r4_count;
        bool          host_cached;
    };

    std::vector<ggml_tensor *> unique_tensors;
    unique_tensors.reserve(count);
    std::unordered_set<ggml_tensor *> seen;
    seen.reserve(count * 2u);

    std::vector<Soa4Job> jobs;
    jobs.reserve(count * 2u);
    uint64_t total_bytes = 0;
    size_t max_row4_bytes = 0;

    for (size_t i = 0; i < count; ++i) {
        ggml_tensor * t = tensors[i];
        if (!t || !seen.insert(t).second) continue;
        if (static_cast<uint32_t>(t->op_params[15]) == kQwenGlimSoa4Magic) continue;
        if (t->type != GGML_TYPE_IQ2_XS && t->type != GGML_TYPE_IQ2_S &&
            t->type != GGML_TYPE_IQ3_XXS && t->type != GGML_TYPE_IQ4_XS) {
            continue;
        }
        GGML_ASSERT(ggml_is_contiguous(t) && t->ne[2] == 1 && t->ne[3] == 1 &&
                    (t->ne[0] & 511) == 0 && (t->ne[1] & 3) == 0);
        const vk_subbuffer sb =
            _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t, true);
        const size_t mis = get_misalign_bytes(ctx, t);
        const size_t nb  = ggml_nbytes(t);
        GGML_ASSERT(sb.buffer && sb.buffer->ptr != nullptr && mis == 0u && sb.offset + nb <= sb.buffer->size);

        const uint32_t nblk_row   = static_cast<uint32_t>(t->ne[0] / 256);
        const uint32_t total_r4   = static_cast<uint32_t>(t->ne[1] / 4);
        const size_t   row4_bytes = 4u * static_cast<size_t>(t->nb[1]);
        GGML_ASSERT(size_t(total_r4) * row4_bytes == nb && (row4_bytes & 15u) == 0u);

        const bool host_cached = static_cast<bool>(sb.buffer->memory_property_flags & vk::MemoryPropertyFlagBits::eHostCached);
        uint8_t * buf_base = static_cast<uint8_t *>(sb.buffer->ptr);
        max_row4_bytes = std::max(max_row4_bytes, row4_bytes);

        constexpr uint32_t kJobR4Chunk = 256u; // 1,024 rows (~2..7 MiB) per work-stealing slice
        for (uint32_t r4 = 0; r4 < total_r4; r4 += kJobR4Chunk) {
            const uint32_t take = std::min(kJobR4Chunk, total_r4 - r4);
            jobs.push_back({
                t, buf_base, sb.buffer->size, sb.offset, nblk_row, row4_bytes, r4, take, host_cached
            });
        }
        unique_tensors.push_back(t);
        total_bytes += nb;
    }

    if (unique_tensors.empty()) return;

    constexpr uint32_t kSubBatchR4 = 16u; // 64 rows fits comfortably inside Zen 2 private 512 KiB L2
    const size_t scratch_cap = std::max<size_t>(64u, max_row4_bytes * kSubBatchR4);
    std::atomic<size_t> next_job{0};

    auto worker_fn = [&]() {
        std::vector<uint8_t> scratch_in(scratch_cap + 64u);
        std::vector<uint8_t> scratch_out(scratch_cap + 64u);
        auto align32 = [](uint8_t * p) -> uint8_t * {
            const uintptr_t u = (reinterpret_cast<uintptr_t>(p) + 31u) & ~uintptr_t(31u);
            return reinterpret_cast<uint8_t *>(u);
        };
        uint8_t * s_in  = align32(scratch_in.data());
        uint8_t * s_out = align32(scratch_out.data());

        for (;;) {
            const size_t jidx = next_job.fetch_add(1u, std::memory_order_relaxed);
            if (jidx >= jobs.size()) break;
            const Soa4Job & jb = jobs[jidx];
            for (uint32_t sub = 0; sub < jb.r4_count; sub += kSubBatchR4) {
                const uint32_t n_r4 = std::min(kSubBatchR4, jb.r4_count - sub);
                const size_t byte_off = jb.tensor_off + size_t(jb.r4_begin + sub) * jb.row4_bytes;
                const size_t span_len = size_t(n_r4) * jb.row4_bytes;
                if (jb.host_cached) {
                    std::memcpy(s_in, jb.buf_base + byte_off, span_len);
                } else {
                    qwen_wc_stream_copy_span(s_in, jb.buf_base, byte_off, span_len, jb.buf_size);
                }
                for (uint32_t g = 0; g < n_r4; ++g) {
                    const uint8_t * g_src = s_in  + size_t(g) * jb.row4_bytes;
                    uint8_t *       g_dst = s_out + size_t(g) * jb.row4_bytes;
                    switch (jb.tensor->type) {
                        case GGML_TYPE_IQ2_XS:  qwen_transpose_iq2_xs_4rows(g_src,  g_dst, jb.nblk_row); break;
                        case GGML_TYPE_IQ2_S:   qwen_transpose_iq2_s_4rows(g_src,   g_dst, jb.nblk_row); break;
                        case GGML_TYPE_IQ3_XXS: qwen_transpose_iq3_xxs_4rows(g_src, g_dst, jb.nblk_row); break;
                        case GGML_TYPE_IQ4_XS:  qwen_transpose_iq4_xs_4rows(g_src,  g_dst, jb.nblk_row); break;
                        default: break;
                    }
                }
                std::memcpy(jb.buf_base + byte_off, s_out, span_len);
            }
        }
        _mm_sfence();
    };

    constexpr size_t kNumWorkers = 4u;
    std::array<std::thread, kNumWorkers - 1u> workers;
    for (size_t w = 0; w < kNumWorkers - 1u; ++w) {
        workers[w] = std::thread(worker_fn);
    }
    worker_fn();
    for (auto & th : workers) {
        if (th.joinable()) th.join();
    }
    _mm_mfence();

    {
        vk_device & dev = ctx->device;
        std::lock_guard<std::recursive_mutex> guard(dev->mutex);
        vk_context subctx = ggml_vk_create_temporary_context(dev->compute_queue->cmd_pool);
        ggml_vk_ctx_begin(dev, subctx);
        vk::MemoryBarrier mb(vk::AccessFlagBits::eHostWrite, vk::AccessFlagBits::eShaderRead);
        subctx->s->buffer->buf.pipelineBarrier(
            vk::PipelineStageFlagBits::eHost,
            vk::PipelineStageFlagBits::eComputeShader,
            {}, { mb }, {}, {});
        ggml_vk_ctx_end(subctx);
        ggml_vk_submit(subctx, dev->fence);
        VK_CHECK(dev->device.waitForFences({ dev->fence }, true, UINT64_MAX), "glimmer15_soa4_host_barrier", dev);
        dev->device.resetFences({ dev->fence });
        ggml_vk_queue_command_pools_cleanup(dev);
    }

    for (ggml_tensor * t : unique_tensors) {
        t->op_params[15] = static_cast<int32_t>(kQwenGlimSoa4Magic);
    }
    const uint64_t elapsed_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
    g_qwen_glim_stage_b_counts[0].fetch_add(unique_tensors.size(), std::memory_order_relaxed);
    g_qwen_glim_stage_b_counts[1].fetch_add(total_bytes, std::memory_order_relaxed);
    g_qwen_glim_stage_b_counts[2].fetch_add(elapsed_us, std::memory_order_relaxed);
}

#include "glimmer15_eagle_vulkan.inc"
#include "glimmer15_dflash2_vulkan.inc"
#endif

extern "C" void qwen_glim_begin_graph_pass(bool is_decode) noexcept {
    g_qwen_glim_is_decode_pass = is_decode;
    g_qwen_glim_decode_op_idx = 0u;
}

#if defined(GLIMMER15_NATIVE_TITLE)
static void qwen_glim_eager_alloc_quest_q_buf(ggml_backend_vk_context * ctx) noexcept;

extern "C" __attribute__((visibility("default"))) bool qwen_glim_fp16_prefill_ring_init(
    ggml_backend_t vk_be, uint64_t available_direct_bytes) noexcept
{
    if (!vk_be) return false;
    auto * ctx = static_cast<ggml_backend_vk_context *>(vk_be->context);
    if (!ctx || !ctx->device || ctx->device->subgroup_size != 64u) return false;
    std::lock_guard<std::mutex> lk(g_qwen_glim_fp16_ring_mtx);
    qwen_ensure_gdn_pipelines(ctx);

    // Allocate 54 MiB GL2-cached ping-pong FP16 activation/SwiGLU/gated tile ring + 8 MiB Quest Q capture BO eagerly at startup
    // (1.0-1.6 MiB per 128-col strip fits 100% inside PS5's 4 MiB GL2 cache; eager BO init eliminates mid-graph BO creation).
    if (!g_qwen_glim_fp16_x_ready.load(std::memory_order_relaxed) &&
        available_direct_bytes >= kQwenGlimFp16XBufBytes + (1048ull << 20)) {
        try {
            g_qwen_glim_fp16_x_buf = ggml_vk_create_buffer_check(
                ctx->device,
                kQwenGlimFp16XBufBytes,
                vk::MemoryPropertyFlagBits::eDeviceLocal,
                vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
            if (g_qwen_glim_fp16_x_buf && g_qwen_glim_fp16_x_buf->size >= kQwenGlimFp16XBufBytes) {
                g_qwen_glim_fp16_x_ready.store(true, std::memory_order_release);
            }
        } catch (...) {
            g_qwen_glim_fp16_x_buf.reset();
        }
        qwen_glim_eager_alloc_quest_q_buf(ctx);
    }
    return g_qwen_glim_fp16_x_ready.load(std::memory_order_relaxed);
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_fp16_gemm_stats(
    uint64_t * out_dispatches, uint64_t * out_x_bytes) noexcept
{
    if (out_dispatches) {
        *out_dispatches = g_qwen_glim_fp16_gemm_dispatches.load(std::memory_order_relaxed);
    }
    if (out_x_bytes) {
        *out_x_bytes = (g_qwen_glim_fp16_x_ready.load(std::memory_order_acquire) && g_qwen_glim_fp16_x_buf)
            ? static_cast<uint64_t>(g_qwen_glim_fp16_x_buf->size)
            : 0ull;
    }
}

extern "C" __attribute__((visibility("default"))) uint64_t qwen_glim_xfp16_elided_packs_count() noexcept {
    return g_qwen_glim_xfp16_elided_packs.load(std::memory_order_relaxed);
}

static inline void qwen_glim_emit_compute_raw_barrier(vk_context & subctx) {
    vk::MemoryBarrier mb(vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eShaderRead);
    subctx->s->buffer->buf.pipelineBarrier(
        vk::PipelineStageFlagBits::eComputeShader,
        vk::PipelineStageFlagBits::eComputeShader,
        {}, { mb }, {}, {});
}
#endif

void __wrap__Z22ggml_vk_wait_for_fenceP23ggml_backend_vk_context(ggml_backend_vk_context * ctx) {
#if defined(GLIMMER15_NATIVE_TITLE)
    if (ctx && ctx->device) {
        if (ctx->almost_ready_fence_pending) {
            VK_CHECK(ctx->device->device.waitForFences({ ctx->almost_ready_fence, ctx->fence }, true, UINT64_MAX),
                     "glimmer15_coalesced_fences", ctx->device);
            ctx->device->device.resetFences({ ctx->almost_ready_fence, ctx->fence });
            ctx->almost_ready_fence_pending = false;
        } else {
            VK_CHECK(ctx->device->device.waitForFences({ ctx->fence }, true, UINT64_MAX),
                     "glimmer15_fence", ctx->device);
            ctx->device->device.resetFences({ ctx->fence });
        }
        g_qwen_glim_stage_a_counts[3].fetch_add(1, std::memory_order_relaxed);
        return;
    }
#endif
    __real__Z22ggml_vk_wait_for_fenceP23ggml_backend_vk_context(ctx);
}

extern "C" __attribute__((visibility("default"))) bool qwen_vk_set_mtp_base_vocab_ids(
    const uint32_t * ids, uint32_t count) noexcept
{
    if (!ids || count == 0u || count > kQwenMtpMaxVocabIds) return false;
    std::lock_guard<std::mutex> lk(g_qwen_spec_buf_mtx);
    if (!g_qwen_spec_sel_buf || !g_qwen_spec_sel_buf->ptr ||
        g_qwen_spec_sel_buf->size < kQwenMtpVocabIdsOffset + static_cast<size_t>(count) * sizeof(uint32_t)) {
        return false;
    }
    auto * dst = reinterpret_cast<uint32_t *>(
        static_cast<uint8_t *>(g_qwen_spec_sel_buf->ptr) + kQwenMtpVocabIdsOffset);
    std::memcpy(dst, ids, static_cast<size_t>(count) * sizeof(uint32_t));
    g_qwen_mtp_base_vocab_count.store(count, std::memory_order_release);
    g_qwen_mtp_active_vocab_count.store(count, std::memory_order_release);
    return true;
}

extern "C" __attribute__((visibility("default"))) uint32_t qwen_vk_update_mtp_dynamic_vocab_ids(
    const uint32_t * extra_ids, uint32_t extra_count) noexcept
{
    const uint32_t base = g_qwen_mtp_base_vocab_count.load(std::memory_order_acquire);
    if (base == 0u || !g_qwen_spec_sel_buf || !g_qwen_spec_sel_buf->ptr) return 0u;
    const uint32_t room = (base < kQwenMtpMaxVocabIds) ? (kQwenMtpMaxVocabIds - base) : 0u;
    const uint32_t add  = (extra_ids && extra_count > 0u) ? std::min(extra_count, room) : 0u;
    if (add > 0u) {
        auto * dst = reinterpret_cast<uint32_t *>(
            static_cast<uint8_t *>(g_qwen_spec_sel_buf->ptr) + kQwenMtpVocabIdsOffset) + base;
        std::memcpy(dst, extra_ids, static_cast<size_t>(add) * sizeof(uint32_t));
    }
    const uint32_t total = base + add;
    g_qwen_mtp_active_vocab_count.store(total, std::memory_order_release);
    return total;
}

extern "C" __attribute__((visibility("default"))) bool qwen_vk_append_mtp_dynamic_vocab_id(uint32_t tok_id) noexcept {
    const uint32_t base = g_qwen_mtp_base_vocab_count.load(std::memory_order_acquire);
    const uint32_t cur  = g_qwen_mtp_active_vocab_count.load(std::memory_order_acquire);
    if (base == 0u || cur < base || cur >= kQwenMtpMaxVocabIds || !g_qwen_spec_sel_buf || !g_qwen_spec_sel_buf->ptr) {
        return false;
    }
    auto * dst = reinterpret_cast<uint32_t *>(
        static_cast<uint8_t *>(g_qwen_spec_sel_buf->ptr) + kQwenMtpVocabIdsOffset);
    dst[cur] = tok_id;
    g_qwen_mtp_active_vocab_count.store(cur + 1u, std::memory_order_release);
    return true;
}

extern "C" __attribute__((visibility("default"))) bool qwen_vk_mtp_shortlist_ready() noexcept {
    auto * owner = qwen_app::scheduler_slot_map_owner;
    if (!owner || !owner->backend()) return false;
    auto * vk_ctx = static_cast<ggml_backend_vk_context *>(owner->backend()->context);
    if (!vk_ctx || !vk_ctx->device || vk_ctx->device->subgroup_size != 64u) return false;
    return g_qwen_mtp_active_vocab_count.load(std::memory_order_acquire) > 0u &&
           g_qwen_spec_sel_buf != nullptr;
}

void __wrap__Z15ggml_vk_upscaleP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorPS6_(
    ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_tensor * src0, ggml_tensor * dst)
{
    qwen_relax_decode_submit_node_cap(ctx);
    if (!dst || dst->name[0] != 'q') {
        __real__Z15ggml_vk_upscaleP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorPS6_(ctx, subctx, src0, dst);
        return;
    }

    if (std::strncmp(dst->name, "qwen_mtp_sl_am", 14) == 0) {
        qwen_ensure_gdn_pipelines(ctx);
        auto & pipe = g_qwen_gdn_pipes.mtp_sl;
        const uint32_t n_active = g_qwen_mtp_active_vocab_count.load(std::memory_order_acquire);
        const ggml_tensor * t_x = dst->src[0];
        const ggml_tensor * t_w = dst->src[1];
        const uint32_t w_misalign = t_w ? get_misalign_bytes(ctx, t_w) : 3u;
        GGML_ASSERT(pipe && g_qwen_spec_sel_buf && n_active > 0u && t_x && t_w && (w_misalign & 3u) == 0u);
        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, pipe, 1);

        QwenMtpShortlistPushConstants pc{
            static_cast<uint32_t>(t_w->ne[1]),
            n_active,
            w_misalign,
            qwen_f32_off(ctx, t_x),
            0u,
            qwen_f32_off(ctx, dst),
        };

        const vk_subbuffer b_w   = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_w, true);
        const vk_subbuffer b_x   = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_x, true);
        const vk_subbuffer b_ids = { g_qwen_spec_sel_buf, kQwenMtpVocabIdsOffset, static_cast<size_t>(n_active) * sizeof(uint32_t) };
        const vk_subbuffer b_dst = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, dst, true);

        ggml_vk_dispatch_pipeline(ctx, subctx, pipe, { b_w, b_x, b_ids, b_dst }, pc, { 256u * 256u, 1u, 1u });
        g_qwen_argmax_margin_dispatches.fetch_add(1, std::memory_order_relaxed);
        g_qwen_mtp_shortlist_dispatches.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    if (std::strncmp(dst->name, "qwen_gdn_cs1_", 13) == 0) {
        qwen_ensure_gdn_pipelines(ctx);
        auto & pipe = g_qwen_gdn_pipes.gdn_cs1;
        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, pipe, 1);

        const ggml_tensor * t_sin  = dst->src[0];
        const ggml_tensor * t_x    = dst->src[1];
        const ggml_tensor * t_w    = dst->src[2];
        const ggml_tensor * t_sout = dst->src[3];

        const uint32_t qk_heads = static_cast<uint32_t>(dst->op_params[0]);
        float eps = 1e-6f;
        std::memcpy(&eps, &dst->op_params[1], sizeof(float));
        const uint32_t conv_channels = static_cast<uint32_t>(dst->ne[0]);
        const uint32_t n_tokens      = static_cast<uint32_t>(dst->ne[1]);

        QwenGdnConvSiluL2Dec1PushConstants pc{
            static_cast<uint32_t>(t_w->nb[1] / sizeof(float)),
            static_cast<uint32_t>(t_x->nb[1] / sizeof(float)),
            static_cast<uint32_t>(dst->nb[1] / sizeof(float)),
            n_tokens,
            qk_heads,
            qwen_f32_off(ctx, t_sin),
            qwen_f32_off(ctx, t_x),
            qwen_f32_off(ctx, t_w),
            qwen_f32_off(ctx, t_sout),
            qwen_f32_off(ctx, dst),
            eps / 128.0f,
            1.0f / std::sqrt(128.0f),
        };

        const vk_subbuffer b_sin  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_sin,  true);
        const vk_subbuffer b_x    = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_x,    true);
        const vk_subbuffer b_w    = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_w,    true);
        const vk_subbuffer b_sout = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_sout, true);
        const vk_subbuffer b_d    = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, dst,    true);

        ggml_vk_dispatch_pipeline(ctx, subctx, pipe, { b_sin, b_x, b_w, b_sout, b_d }, pc, { conv_channels, 1u, 1u });
        ctx->unsynced_nodes_written.push_back(t_sout);
        g_qwen_gdn_counts[3].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    if (std::strncmp(dst->name, "qwen_argmax_m", 13) == 0) {
        qwen_ensure_gdn_pipelines(ctx);
        auto & pipe = g_qwen_gdn_pipes.argmax_m;
        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, pipe, 1);

        const ggml_tensor * t_src = dst->src[0];
        const uint32_t n_vocab = static_cast<uint32_t>(t_src->ne[0]);
        const uint32_t n_out   = static_cast<uint32_t>(dst->ne[1]);
#if defined(GLIMMER15_NATIVE_TITLE)
        const bool is_pre_red = (g_qwen_lmh_top2_tensor == t_src);
        g_qwen_lmh_top2_tensor = nullptr;
        const uint32_t arg_vocab = is_pre_red ? (n_vocab | 0x80000000u) : n_vocab;
#else
        const uint32_t arg_vocab = n_vocab;
#endif

        QwenArgmaxMarginPushConstants pc{
            arg_vocab,
            static_cast<uint32_t>(t_src->nb[1] / sizeof(float)),
            static_cast<uint32_t>(dst->nb[1] / sizeof(uint32_t)),
            qwen_f32_off(ctx, t_src),
            qwen_f32_off(ctx, dst),
        };

        const vk_subbuffer b_src = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_src, true);
        const vk_subbuffer b_dst = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, dst,   true);

        ggml_vk_dispatch_pipeline(ctx, subctx, pipe, { b_src, b_dst }, pc, { 256u * 256u, n_out, 1u });
        g_qwen_argmax_margin_dispatches.fetch_add(1, std::memory_order_relaxed);
        return;
    }

#if defined(GLIMMER15_NATIVE_TITLE)
    if (std::strncmp(dst->name, "qwen_q4sk_m", 11) == 0) {
        qwen_ensure_gdn_pipelines(ctx);
        auto & pipe = g_qwen_gdn_pipes.q4sk_extract;
        GGML_ASSERT(pipe != nullptr && g_qwen_q4sk_pen_buf != nullptr && g_qwen_q4sk_pen_buf->ptr != nullptr &&
                    g_qwen_glim_fa_split_buf != nullptr);
        {
            std::lock_guard<std::mutex> lk(g_qwen_q4sk_pen_mtx);
            const uint32_t np = std::min<uint32_t>(g_qwen_q4sk_pen_host[0], 272u);
            std::memcpy(g_qwen_q4sk_pen_buf->ptr, g_qwen_q4sk_pen_host.data(), size_t(1u + np) * sizeof(uint32_t));
            _mm_sfence();
        }

        const ggml_tensor * t_src = dst->src[0];
        const uint32_t n_vocab = static_cast<uint32_t>(t_src->ne[0]);
        const uint32_t n_out   = static_cast<uint32_t>(dst->ne[1]);
        const uint32_t nb_s1   = static_cast<uint32_t>(t_src->nb[1] / sizeof(float));
        const uint32_t nb_d1   = static_cast<uint32_t>(dst->nb[1] / sizeof(uint32_t));
        const uint32_t base_s0 = qwen_f32_off(ctx, t_src);
        const uint32_t base_d0 = qwen_f32_off(ctx, dst);
        g_qwen_lmh_top2_tensor = nullptr;

        const vk_subbuffer b_src = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_src, true);
        const vk_subbuffer b_pen = { g_qwen_q4sk_pen_buf, 0u, 276ull * sizeof(uint32_t) };
        const vk_subbuffer b_dst = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, dst,   true);
        const vk_subbuffer b_scr = { g_qwen_glim_fa_split_buf, 0u, g_qwen_glim_fa_split_buf->size };

        g_qwen_last_q4sk_src_buf          = b_src.buffer;
        g_qwen_last_q4sk_src_off_bytes    = size_t(base_s0) * sizeof(float);
        g_qwen_last_q4sk_src_stride_bytes = t_src->nb[1];
        g_qwen_last_q4sk_n_vocab          = n_vocab;
        g_qwen_last_q4sk_n_out            = n_out;

        const uint32_t n_batches = (n_out + 15u) / 16u;
        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(
            ctx, pipe, 2u * std::max<uint32_t>(1u, n_batches));
        vk::MemoryBarrier mb_cs(
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite);

        for (uint32_t col0 = 0u; col0 < n_out; col0 += 16u) {
            const uint32_t cur_n = std::min<uint32_t>(16u, n_out - col0);
            if (col0 > 0u) {
                subctx->s->buffer->buf.pipelineBarrier(
                    vk::PipelineStageFlagBits::eComputeShader,
                    vk::PipelineStageFlagBits::eComputeShader,
                    {}, { mb_cs }, {}, {});
            }
            QwenQ4skExtractPushConstants pc0{
                0u, n_vocab, nb_s1, nb_d1,
                base_s0 + col0 * nb_s1,
                base_d0 + col0 * nb_d1,
            };
            ggml_vk_dispatch_pipeline(ctx, subctx, pipe, { b_src, b_pen, b_dst, b_scr }, pc0, { 32u, cur_n, 1u });
            subctx->s->buffer->buf.pipelineBarrier(
                vk::PipelineStageFlagBits::eComputeShader,
                vk::PipelineStageFlagBits::eComputeShader,
                {}, { mb_cs }, {}, {});
            QwenQ4skExtractPushConstants pc1{
                1u, n_vocab, nb_s1, nb_d1,
                base_s0 + col0 * nb_s1,
                base_d0 + col0 * nb_d1,
            };
            ggml_vk_dispatch_pipeline(ctx, subctx, pipe, { b_src, b_pen, b_dst, b_scr }, pc1, { 1u, cur_n, 1u });
        }
        g_qwen_q4sk_gpu_dispatches.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (std::strncmp(dst->name, "qwen_glim_fgu_", 14) == 0) {
        qwen_ensure_gdn_pipelines(ctx);
        const ggml_tensor * t_x    = dst->src[0];
        const ggml_tensor * t_gate = dst->src[1];
        const ggml_tensor * t_up   = dst->src[2];
        const uint32_t n_cols = static_cast<uint32_t>(dst->ne[1]);
        GGML_ASSERT(t_x && t_gate && t_up && n_cols >= 1u && n_cols <= 1024u &&
                    static_cast<uint32_t>(t_gate->op_params[15]) == kQwenGlimSoa4Magic &&
                    static_cast<uint32_t>(t_up->op_params[15])   == kQwenGlimSoa4Magic);
        const uint32_t x_mis = get_misalign_bytes(ctx, t_x);
        const uint32_t d_mis = get_misalign_bytes(ctx, dst);
        GGML_ASSERT((x_mis & 15u) == 0u && (d_mis & 3u) == 0u &&
                    get_misalign_bytes(ctx, t_gate) == 0u && get_misalign_bytes(ctx, t_up) == 0u);
        dst->op_params[4] = 0;
        dst->op_params[5] = 0;

        const bool strict_fgu_det = g_qwen_vk_strict_fp16_determinism.load(std::memory_order_relaxed);
        if ((n_cols > 16u || (n_cols >= 9u && !strict_fgu_det)) && t_gate->type == GGML_TYPE_IQ4_XS) {
            const vk_subbuffer b_gate = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_gate, false);
            const vk_subbuffer b_up   = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_up,   false);
            const vk_subbuffer b_x    = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_x,    true);
            const vk_subbuffer b_dst  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, dst,    true);

            if (n_cols > 64u && t_gate->ne[0] == 6656 && t_gate->ne[1] == 19968 &&
                ((d_mis | dst->nb[1]) & 15u) == 0u &&
                g_qwen_glim_fp16_x_ready.load(std::memory_order_acquire) &&
                g_qwen_gdn_pipes.glim_pack_x_fp16 &&
                g_qwen_gdn_pipes.glim_fgu_gemm_fp16_128x128)
            {
                const uint32_t n_k32      = 6656u >> 5u; // 208
                const uint32_t n_out_k32  = 19968u >> 5u; // 624
                const uint32_t n_wg_y     = (n_cols + 127u) >> 7u;
                const size_t   need_xb    = size_t(n_wg_y) * size_t(n_k32) * 8192ull;
                const size_t   need_xb_fd = size_t(n_wg_y) * size_t(n_out_k32) * 8192ull;
                if (kQwenGlimFp16X6656Off + need_xb <= g_qwen_glim_fp16_x_buf->size) {
                    ggml_tensor * pnp_src = t_x->view_src;
                    const bool have_pnp_xf16 =
                        (pnp_src != nullptr &&
                         static_cast<uint32_t>(pnp_src->op_params[4]) == kQwenGlimPnpXf16Magic &&
                         static_cast<uint32_t>(pnp_src->op_params[5]) == n_cols &&
                         t_x->view_offs == size_t(n_cols) * 6656ull * sizeof(float));
                    if (pnp_src != nullptr && static_cast<uint32_t>(pnp_src->op_params[4]) == kQwenGlimPnpXf16Magic) {
                        pnp_src->op_params[4] = 0;
                    }

                    const ggml_tensor * t_fd = dst->src[3];
                    const bool direct_xf16_out =
                        (t_fd != nullptr &&
                         t_fd->type == GGML_TYPE_IQ4_XS &&
                         static_cast<uint32_t>(t_fd->op_params[15]) == kQwenGlimSoa4Magic &&
                         t_fd->ne[0] == 19968 && t_fd->ne[1] == 6656 &&
                         get_misalign_bytes(ctx, t_fd) == 0u &&
                         need_xb_fd <= kQwenGlimFp16X6656Off &&
                         g_qwen_gdn_pipes.glim_gemm_fp16_128x128 != nullptr);

                    if (!ctx->unsynced_nodes_written.empty()) {
                        ggml_vk_sync_buffers(ctx, subctx);
                    } else if (have_pnp_xf16) {
                        qwen_glim_emit_compute_raw_barrier(subctx);
                    }
                    auto & p_pkx = g_qwen_gdn_pipes.glim_pack_x_fp16;
                    auto & p_g16 = g_qwen_gdn_pipes.glim_fgu_gemm_fp16_128x128;
                    _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, p_g16, 1u);

                    const vk_subbuffer b_xf = { g_qwen_glim_fp16_x_buf, kQwenGlimFp16X6656Off, need_xb };
                    if (!have_pnp_xf16) {
                        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, p_pkx, 1u);
                        ggml_vk_dispatch_pipeline(
                            ctx, subctx, p_pkx, { b_x, b_x, b_xf },
                            QwenGlimPackXFp16PushConstants{ 6656u, n_cols, x_mis / 16u, static_cast<uint32_t>(t_x->nb[1] / 16u), 0u, 0u, 0u },
                            { n_k32, n_wg_y, 1u });
                        qwen_glim_emit_compute_raw_barrier(subctx);
                    } else {
                        g_qwen_glim_xfp16_elided_packs.fetch_add(1, std::memory_order_relaxed);
                    }

                    if (direct_xf16_out) {
                        const vk_subbuffer b_xf_out = { g_qwen_glim_fp16_x_buf, 0u, need_xb_fd };
                        ggml_vk_dispatch_pipeline(
                            ctx, subctx, p_g16, { b_gate, b_up, b_xf, b_xf_out },
                            QwenGlimFp16GemmPushConstants{ n_k32, 19968u, n_cols, 0u, 0u },
                            { 312u, n_wg_y, 1u });
                        dst->op_params[4] = static_cast<int32_t>(kQwenGlimFguXf16Magic);
                        dst->op_params[5] = static_cast<int32_t>(n_cols);
                    } else {
                        ggml_vk_dispatch_pipeline(
                            ctx, subctx, p_g16, { b_gate, b_up, b_xf, b_dst },
                            QwenGlimFp16GemmPushConstants{ n_k32, 19968u, n_cols, d_mis / 4u, static_cast<uint32_t>(dst->nb[1] / sizeof(float)) },
                            { 312u, n_wg_y, 1u });
                    }

                    g_qwen_glim_stage_b_counts[4].fetch_add(1, std::memory_order_relaxed);
                    g_qwen_glim_fp16_gemm_dispatches.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
            }

            vk_pipeline & fgu_gpipe = (n_cols <= 16u && g_qwen_gdn_pipes.glim_fgu_gemm_d_iq4_xs)
                ? g_qwen_gdn_pipes.glim_fgu_gemm_d_iq4_xs
                : g_qwen_gdn_pipes.glim_fgu_gemm_iq4_xs;
            GGML_ASSERT(fgu_gpipe != nullptr);
            _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, fgu_gpipe, 1);
            QwenGlimMatVecPushConstants pc{
                static_cast<uint32_t>(t_gate->ne[0]),
                static_cast<uint32_t>(t_gate->ne[1]),
                n_cols,
                x_mis / 16u,
                static_cast<uint32_t>(t_x->nb[1] / 16u),
                d_mis / 4u,
                static_cast<uint32_t>(dst->nb[1] / sizeof(float)),
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, fgu_gpipe, { b_gate, b_up, b_x, b_dst }, pc,
                { static_cast<uint32_t>(t_gate->ne[1]), n_cols, 1u });
            g_qwen_glim_stage_b_counts[4].fetch_add(1, std::memory_order_relaxed);
            return;
        }

        // Stage 3A (Plan 8): On IQ4_XS, _c8/_c12 disable cooperative LDS activation caching (`N_CP > 3` -> `GLIM_IQ4_COOP_LDS = 0`);
        // route all `n_cols >= 7` IQ4_XS batches to swizzled `multi_c4` (`_c4`, `N_CP = 2`, `GLIM_IQ4_COOP_LDS = 1`)!
        const bool is_iq4_fgu = (t_gate->type == GGML_TYPE_IQ4_XS);
        const bool strict_f16 = is_iq4_fgu && g_qwen_vk_strict_fp16_determinism.load(std::memory_order_relaxed);
        const bool strict_c1_fgu = false;
        const bool use_c8   = is_iq4_fgu ? (!strict_f16 && n_cols >= 7u && n_cols <= 8u) : (n_cols >= 6u && n_cols <= 8u);
        const bool use_c12  = false;
        const bool multi_c4 = is_iq4_fgu ? (!use_c8 && n_cols >= 7u) : (!use_c8 && n_cols >= 9u);
        const uint32_t n_col_blks = multi_c4 ? ((n_cols + 3u) >> 2u) : 1u;
        const uint32_t fgu_grid_y = 1u;
        vk_pipeline & pipe = (t_gate->type == GGML_TYPE_IQ4_XS)
            ? ((n_cols == 1u && !strict_f16) ? g_qwen_gdn_pipes.glim_fgu_iq4_xs_c1
                              : ((n_cols <= 2u) ? g_qwen_gdn_pipes.glim_fgu_iq4_xs_c2
                                                : ((n_cols == 3u) ? g_qwen_gdn_pipes.glim_fgu_iq4_xs_c3
                                                                  : ((n_cols == 4u || multi_c4) ? g_qwen_gdn_pipes.glim_fgu_iq4_xs_c4
                                                                                                : ((n_cols == 5u) ? g_qwen_gdn_pipes.glim_fgu_iq4_xs_c5
                                                                                                                  : ((n_cols == 6u) ? g_qwen_gdn_pipes.glim_fgu_iq4_xs_c6
                                                                                                                                    : (use_c8 ? g_qwen_gdn_pipes.glim_fgu_iq4_xs_c8
                                                                                                                                              : g_qwen_gdn_pipes.glim_fgu_iq4_xs_c12)))))))
            : ((t_gate->type == GGML_TYPE_IQ2_S)
                ? ((n_cols == 1u) ? g_qwen_gdn_pipes.glim_fgu_iq2_s_c1
                                  : ((n_cols == 2u) ? g_qwen_gdn_pipes.glim_fgu_iq2_s_c2
                                                    : ((n_cols == 3u) ? g_qwen_gdn_pipes.glim_fgu_iq2_s_c3
                                                                      : ((n_cols == 4u || multi_c4) ? g_qwen_gdn_pipes.glim_fgu_iq2_s_c4
                                                                                                    : ((n_cols == 5u) ? g_qwen_gdn_pipes.glim_fgu_iq2_s_c5
                                                                                                                      : g_qwen_gdn_pipes.glim_fgu_iq2_s_c8)))))
                : ((n_cols == 1u) ? g_qwen_gdn_pipes.glim_fgu_iq2_xs_c1
                                  : ((n_cols == 2u) ? g_qwen_gdn_pipes.glim_fgu_iq2_xs_c2
                                                    : ((n_cols == 3u) ? g_qwen_gdn_pipes.glim_fgu_iq2_xs_c3
                                                                      : ((n_cols == 4u || multi_c4) ? g_qwen_gdn_pipes.glim_fgu_iq2_xs_c4
                                                                                                    : ((n_cols == 5u) ? g_qwen_gdn_pipes.glim_fgu_iq2_xs_c5
                                                                                                                      : g_qwen_gdn_pipes.glim_fgu_iq2_xs_c8))))));
        if (n_cols >= 2u) {
            g_qwen_glim_c3_dispatches.fetch_add(1, std::memory_order_relaxed);
        }
        GGML_ASSERT(pipe != nullptr);
        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, pipe, 1);

        QwenGlimMatVecPushConstants pc{
            static_cast<uint32_t>(t_gate->ne[0]),
            static_cast<uint32_t>(t_gate->ne[1]),
            n_cols,
            x_mis / 16u,
            static_cast<uint32_t>(t_x->nb[1] / 16u),
            d_mis / 4u,
            static_cast<uint32_t>(dst->nb[1] / sizeof(float)),
        };

        const vk_subbuffer b_x    = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_x,    true);
        const vk_subbuffer b_gate = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_gate, false);
        const vk_subbuffer b_up   = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_up,   false);
        const vk_subbuffer b_dst  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, dst,    true);

        if (t_gate->type == GGML_TYPE_IQ4_XS) {
            ggml_vk_dispatch_pipeline(
                ctx, subctx, pipe, { b_x, b_gate, b_up, b_dst }, pc,
                { static_cast<uint32_t>(t_gate->ne[1]) * n_col_blks, fgu_grid_y, 1u });
        } else {
            const vk_subbuffer b_lut = qwen_glim_lut_subbuffer(t_gate->type);
            ggml_vk_dispatch_pipeline(
                ctx, subctx, pipe, { b_x, b_gate, b_up, b_dst, b_lut }, pc,
                { static_cast<uint32_t>(t_gate->ne[1]) * n_col_blks, 1u, 1u });
            g_qwen_glim_plan1234_counts[2].fetch_add(1, std::memory_order_relaxed);
        }
        g_qwen_glim_fused_counts[1].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    if (std::strncmp(dst->name, "qwen_glim_qkvg_", 15) == 0) {
        qwen_ensure_gdn_pipelines(ctx);
        const ggml_tensor * t_x  = dst->src[0];
        const ggml_tensor * t_wq = dst->src[1];
        const ggml_tensor * t_wk = dst->src[2];
        const ggml_tensor * t_wv = dst->src[3];
        const ggml_tensor * t_wg = dst->src[4];
        const uint32_t n_cols = static_cast<uint32_t>(dst->ne[1]);
        GGML_ASSERT(t_x && t_wq && t_wk && t_wv && t_wg && n_cols >= 1u && n_cols <= 1024u && dst->ne[0] == 8704 &&
                    static_cast<uint32_t>(t_wq->op_params[15]) == kQwenGlimSoa4Magic &&
                    static_cast<uint32_t>(t_wk->op_params[15]) == kQwenGlimSoa4Magic &&
                    static_cast<uint32_t>(t_wv->op_params[15]) == kQwenGlimSoa4Magic &&
                    static_cast<uint32_t>(t_wg->op_params[15]) == kQwenGlimSoa4Magic);
        const uint32_t x_mis = get_misalign_bytes(ctx, t_x);
        const uint32_t d_mis = get_misalign_bytes(ctx, dst);
        GGML_ASSERT((x_mis & 15u) == 0u && (d_mis & 3u) == 0u &&
                    get_misalign_bytes(ctx, t_wq) == 0u && get_misalign_bytes(ctx, t_wk) == 0u &&
                    get_misalign_bytes(ctx, t_wv) == 0u && get_misalign_bytes(ctx, t_wg) == 0u);

        const bool strict_qkvg_det = g_qwen_vk_strict_fp16_determinism.load(std::memory_order_relaxed);
        if ((n_cols > 16u || (n_cols >= 9u && !strict_qkvg_det)) && t_wq->type == GGML_TYPE_IQ4_XS) {
            const vk_subbuffer b_wq  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_wq, false);
            const vk_subbuffer b_wk  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_wk, false);
            const vk_subbuffer b_wv  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_wv, false);
            const vk_subbuffer b_wg  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_wg, false);
            const vk_subbuffer b_x   = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_x,  true);
            const vk_subbuffer b_dst = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, dst,  true);

            if (n_cols > 64u && t_wq->ne[0] == 6656 && (d_mis & 15u) == 0u &&
                g_qwen_glim_fp16_x_ready.load(std::memory_order_acquire) &&
                g_qwen_gdn_pipes.glim_pack_x_fp16 &&
                g_qwen_gdn_pipes.glim_qkvg_gemm_fp16_128x128)
            {
                const uint32_t n_k32   = 6656u >> 5u; // 208
                const uint32_t n_wg_y  = (n_cols + 127u) >> 7u;
                const size_t   need_xb = size_t(n_wg_y) * size_t(n_k32) * 8192ull;
                if (kQwenGlimFp16X6656Off + need_xb <= g_qwen_glim_fp16_x_buf->size) {
                    ggml_tensor * pnp_src = t_x->view_src;
                    const bool have_pnp_xf16 =
                        (pnp_src != nullptr &&
                         static_cast<uint32_t>(pnp_src->op_params[4]) == kQwenGlimPnpXf16Magic &&
                         static_cast<uint32_t>(pnp_src->op_params[5]) == n_cols &&
                         t_x->view_offs == size_t(n_cols) * 6656ull * sizeof(float));
                    if (pnp_src != nullptr && static_cast<uint32_t>(pnp_src->op_params[4]) == kQwenGlimPnpXf16Magic) {
                        pnp_src->op_params[4] = 0;
                    }

                    if (!ctx->unsynced_nodes_written.empty()) {
                        ggml_vk_sync_buffers(ctx, subctx);
                    } else if (have_pnp_xf16) {
                        qwen_glim_emit_compute_raw_barrier(subctx);
                    }
                    auto & p_pkx = g_qwen_gdn_pipes.glim_pack_x_fp16;
                    auto & p_g16 = g_qwen_gdn_pipes.glim_qkvg_gemm_fp16_128x128;
                    _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, p_g16, 1u);

                    const vk_subbuffer b_xf = { g_qwen_glim_fp16_x_buf, kQwenGlimFp16X6656Off, need_xb };
                    if (!have_pnp_xf16) {
                        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, p_pkx, 1u);
                        ggml_vk_dispatch_pipeline(
                            ctx, subctx, p_pkx, { b_x, b_x, b_xf },
                            QwenGlimPackXFp16PushConstants{ 6656u, n_cols, x_mis / 16u, static_cast<uint32_t>(t_x->nb[1] / 16u), 0u, 0u, 0u },
                            { n_k32, n_wg_y, 1u });
                        qwen_glim_emit_compute_raw_barrier(subctx);
                    } else {
                        g_qwen_glim_xfp16_elided_packs.fetch_add(1, std::memory_order_relaxed);
                    }
                    ggml_vk_dispatch_pipeline(
                        ctx, subctx, p_g16, { b_wq, b_wk, b_wv, b_wg, b_xf, b_dst },
                        QwenGlimFp16GemmPushConstants{ n_k32, 8704u, n_cols, d_mis / 4u, 8704u },
                        { 68u, n_wg_y, 1u });

                    g_qwen_glim_stage_b_counts[3].fetch_add(1, std::memory_order_relaxed);
                    g_qwen_glim_fp16_gemm_dispatches.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
            }

            vk_pipeline & qkvg_gpipe = (n_cols <= 16u && g_qwen_gdn_pipes.glim_qkvg_gemm_d_iq4_xs)
                ? g_qwen_gdn_pipes.glim_qkvg_gemm_d_iq4_xs
                : ((n_cols <= 32u)
                    ? g_qwen_gdn_pipes.glim_qkvg_gemm_m_iq4_xs
                    : g_qwen_gdn_pipes.glim_qkvg_gemm_iq4_xs);
            GGML_ASSERT(qkvg_gpipe != nullptr);
            _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, qkvg_gpipe, 1);
            QwenGlimMatVecPushConstants pc{
                static_cast<uint32_t>(t_wq->ne[0]),
                8704u,
                n_cols,
                x_mis / 16u,
                static_cast<uint32_t>(t_x->nb[1] / 16u),
                d_mis / 4u,
                8704u,
            };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, qkvg_gpipe, { b_wq, b_wk, b_wv, b_wg, b_x, b_dst }, pc,
                { 8704u, n_cols, 1u });
            g_qwen_glim_stage_b_counts[3].fetch_add(1, std::memory_order_relaxed);
            if (n_cols <= 32u) {
                g_qwen_glim_plan1234_counts[1].fetch_add(1, std::memory_order_relaxed);
            }
            return;
        }

        const bool is_iq4_qkvg = (t_wq->type == GGML_TYPE_IQ4_XS);
        const bool strict_f16  = is_iq4_qkvg && g_qwen_vk_strict_fp16_determinism.load(std::memory_order_relaxed);
        const bool strict_c1_qkvg = false;
        const bool use_c8   = is_iq4_qkvg ? (!strict_f16 && n_cols >= 7u && n_cols <= 8u) : (n_cols >= 6u && n_cols <= 8u);
        const bool multi_c4 = is_iq4_qkvg ? (!use_c8 && n_cols >= 7u) : (n_cols >= 9u);
        const uint32_t n_col_blks = multi_c4 ? ((n_cols + 3u) >> 2u) : 1u;
        const uint32_t qkvg_grid_y = 1u;
        vk_pipeline & pipe = (t_wq->type == GGML_TYPE_IQ4_XS)
            ? ((n_cols == 1u && !strict_f16) ? g_qwen_gdn_pipes.glim_qkvg_iq4_xs_c1
                              : ((n_cols <= 2u) ? g_qwen_gdn_pipes.glim_qkvg_iq4_xs_c2
                                                : ((n_cols == 3u) ? g_qwen_gdn_pipes.glim_qkvg_iq4_xs_c3
                                                                  : ((n_cols == 4u || multi_c4) ? g_qwen_gdn_pipes.glim_qkvg_iq4_xs_c4
                                                                                                : ((n_cols == 5u) ? g_qwen_gdn_pipes.glim_qkvg_iq4_xs_c5
                                                                                                                  : ((n_cols == 6u) ? g_qwen_gdn_pipes.glim_qkvg_iq4_xs_c6 : g_qwen_gdn_pipes.glim_qkvg_iq4_xs_c8))))))
            : ((n_cols == 1u) ? g_qwen_gdn_pipes.glim_qkvg_iq3_xxs_c1
                              : ((n_cols == 2u) ? g_qwen_gdn_pipes.glim_qkvg_iq3_xxs_c2
                                                : ((n_cols == 3u) ? g_qwen_gdn_pipes.glim_qkvg_iq3_xxs_c3
                                                                  : ((n_cols == 4u || multi_c4) ? g_qwen_gdn_pipes.glim_qkvg_iq3_xxs_c4
                                                                                                : (use_c8 ? g_qwen_gdn_pipes.glim_qkvg_iq3_xxs_c8 : g_qwen_gdn_pipes.glim_qkvg_iq3_xxs_c5)))));
        if (n_cols >= 2u) {
            g_qwen_glim_c3_dispatches.fetch_add(1, std::memory_order_relaxed);
        }
        GGML_ASSERT(pipe != nullptr);
        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, pipe, 1);

        QwenGlimQkvgPushConstants pc{
            static_cast<uint32_t>(t_wq->ne[0]),
            n_cols,
            x_mis / 16u,
            static_cast<uint32_t>(t_x->nb[1] / 16u),
            d_mis / 4u,
        };

        const vk_subbuffer b_x   = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_x,  true);
        const vk_subbuffer b_wq  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_wq, false);
        const vk_subbuffer b_wk  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_wk, false);
        const vk_subbuffer b_wv  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_wv, false);
        const vk_subbuffer b_wg  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_wg, false);
        const vk_subbuffer b_dst = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, dst,  true);

        if (t_wq->type == GGML_TYPE_IQ4_XS) {
            ggml_vk_dispatch_pipeline(ctx, subctx, pipe, { b_x, b_wq, b_wk, b_wv, b_wg, b_dst }, pc, { 8704u * n_col_blks, qkvg_grid_y, 1u });
        } else {
            const vk_subbuffer b_lut = qwen_glim_lut_subbuffer(t_wq->type);
            ggml_vk_dispatch_pipeline(ctx, subctx, pipe, { b_x, b_wq, b_wk, b_wv, b_wg, b_dst, b_lut }, pc, { 8704u * n_col_blks, 1u, 1u });
            g_qwen_glim_plan1234_counts[2].fetch_add(1, std::memory_order_relaxed);
        }
        g_qwen_glim_fused_counts[0].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    if (std::strncmp(dst->name, "qwen_glim_wog_", 14) == 0) {
        qwen_ensure_gdn_pipelines(ctx);
        const ggml_tensor * t_x    = dst->src[0];
        const ggml_tensor * t_a    = dst->src[1];
        const ggml_tensor * t_gate = dst->src[2];
        const uint32_t n_cols = static_cast<uint32_t>(dst->ne[1]);
        GGML_ASSERT(t_a && t_x && t_gate && n_cols >= 1u &&
                    (n_cols <= 16u || (t_a->type == GGML_TYPE_IQ4_XS && n_cols <= 1024u)) &&
                    static_cast<uint32_t>(t_a->op_params[15]) == kQwenGlimSoa4Magic);
        const uint32_t x_mis = get_misalign_bytes(ctx, t_x);
        const uint32_t g_mis = get_misalign_bytes(ctx, t_gate);
        const uint32_t d_mis = get_misalign_bytes(ctx, dst);
        GGML_ASSERT(get_misalign_bytes(ctx, t_a) == 0u &&
                    (x_mis & 15u) == 0u && (g_mis & 15u) == 0u && (d_mis & 3u) == 0u);

        const bool strict_wog_det = g_qwen_vk_strict_fp16_determinism.load(std::memory_order_relaxed);
        if ((n_cols > 16u || (n_cols >= 9u && !strict_wog_det)) && t_a->type == GGML_TYPE_IQ4_XS && t_a->ne[0] == 4096 && t_a->ne[1] == 6656 &&
            g_qwen_glim_fp16_x_ready.load(std::memory_order_acquire) &&
            g_qwen_gdn_pipes.glim_pack_x_fp16)
        {
            const vk_subbuffer b_a    = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_a,    false);
            const vk_subbuffer b_x    = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_x,    true);
            const vk_subbuffer b_dst  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, dst,    true);
            const vk_subbuffer b_gate = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_gate, true);

            if (n_cols > 64u && ((d_mis | dst->nb[1]) & 15u) == 0u &&
                g_qwen_gdn_pipes.glim_gemm_fp16_128x128)
            {
                const uint32_t n_k32   = 4096u >> 5u; // 128
                const uint32_t n_wg_y  = (n_cols + 127u) >> 7u;
                const size_t   need_xb = size_t(n_wg_y) * size_t(n_k32) * 8192ull;
                if (need_xb <= g_qwen_glim_fp16_x_buf->size) {
                    if (!ctx->unsynced_nodes_written.empty()) {
                        ggml_vk_sync_buffers(ctx, subctx);
                    }
                    auto & p_pkx = g_qwen_gdn_pipes.glim_pack_x_fp16;
                    auto & p_g16 = g_qwen_gdn_pipes.glim_gemm_fp16_128x128;
                    _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, p_pkx, 1u);
                    _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, p_g16, 1u);

                    const vk_subbuffer b_xf = { g_qwen_glim_fp16_x_buf, 0u, need_xb };
                    ggml_vk_dispatch_pipeline(
                        ctx, subctx, p_pkx, { b_x, b_gate, b_xf },
                        QwenGlimPackXFp16PushConstants{
                            4096u, n_cols, x_mis / 16u, static_cast<uint32_t>(t_x->nb[1] / 16u),
                            g_mis / 16u, static_cast<uint32_t>(t_gate->nb[1] / 16u), 1u },
                        { n_k32, n_wg_y, 1u });
                    qwen_glim_emit_compute_raw_barrier(subctx);
                    ggml_vk_dispatch_pipeline(
                        ctx, subctx, p_g16, { b_a, b_xf, b_dst },
                        QwenGlimFp16GemmPushConstants{ n_k32, 6656u, n_cols, d_mis / 4u, static_cast<uint32_t>(dst->nb[1] / sizeof(float)) },
                        { 52u, n_wg_y, 1u });

                    g_qwen_glim_stage_b_counts[3].fetch_add(1, std::memory_order_relaxed);
                    g_qwen_glim_stage_a_counts[2].fetch_add(1, std::memory_order_relaxed);
                    g_qwen_glim_fp16_gemm_dispatches.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
            }

            // Short-batch / Tree-16 WOG (N = 7..64): fuse `X * sigmoid(Gate)` -> FP32 scratch (`<= 1.0 MiB` in GL2) + single-tile GEMM!
            vk_pipeline & wog_gpipe = (n_cols <= 16u && g_qwen_gdn_pipes.glim_gemm_d_iq4_xs)
                ? g_qwen_gdn_pipes.glim_gemm_d_iq4_xs
                : ((n_cols <= 32u)
                    ? g_qwen_gdn_pipes.glim_gemm_m_iq4_xs
                    : g_qwen_gdn_pipes.glim_gemm_iq4_xs);
            if (wog_gpipe) {
                if (!ctx->unsynced_nodes_written.empty()) {
                    ggml_vk_sync_buffers(ctx, subctx);
                }
                auto & p_pkx = g_qwen_gdn_pipes.glim_pack_x_fp16;
                _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, p_pkx, 1u);
                _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, wog_gpipe, 1u);

                const vk_subbuffer b_xf32 = { g_qwen_glim_fp16_x_buf, 0u, size_t(n_cols) * 4096ull * sizeof(float) };
                ggml_vk_dispatch_pipeline(
                    ctx, subctx, p_pkx, { b_x, b_gate, b_xf32 },
                    QwenGlimPackXFp16PushConstants{
                        4096u, n_cols, x_mis / 16u, static_cast<uint32_t>(t_x->nb[1] / 16u),
                        g_mis / 16u, static_cast<uint32_t>(t_gate->nb[1] / 16u), 2u },
                    { 8u, n_cols, 1u });
                qwen_glim_emit_compute_raw_barrier(subctx);
                ggml_vk_dispatch_pipeline(
                    ctx, subctx, wog_gpipe, { b_a, b_xf32, b_dst },
                    QwenGlimMatVecPushConstants{
                        4096u, 6656u, n_cols, 0u, 1024u, d_mis / 4u, static_cast<uint32_t>(dst->nb[1] / sizeof(float)) },
                    { 6656u, n_cols, 1u });

                g_qwen_glim_stage_b_counts[3].fetch_add(1, std::memory_order_relaxed);
                g_qwen_glim_stage_a_counts[2].fetch_add(1, std::memory_order_relaxed);
                if (n_cols <= 32u) {
                    g_qwen_glim_plan1234_counts[1].fetch_add(1, std::memory_order_relaxed);
                }
                return;
            }
        }

        const bool is_iq4_wog = (t_a->type == GGML_TYPE_IQ4_XS);
        const bool strict_wog_f16 = is_iq4_wog && g_qwen_vk_strict_fp16_determinism.load(std::memory_order_relaxed);
        const bool strict_c1_wog = false;
        const bool use_c8   = is_iq4_wog ? (!strict_wog_f16 && n_cols >= 7u && n_cols <= 8u) : (n_cols >= 6u && n_cols <= 8u);
        const bool multi_c4 = is_iq4_wog ? (!use_c8 && n_cols >= 7u) : (n_cols >= 9u);
        const uint32_t n_col_blks = multi_c4 ? ((n_cols + 3u) >> 2u) : 1u;
        const uint32_t wog_grid_y = 1u;
        vk_pipeline * pipe_ptr = nullptr;
        if (t_a->type == GGML_TYPE_IQ2_XS) {
            pipe_ptr = (n_cols == 1u) ? &g_qwen_gdn_pipes.glim_wog_iq2_xs_c1
                                      : ((n_cols == 2u) ? &g_qwen_gdn_pipes.glim_wog_iq2_xs_c2
                                                        : ((n_cols == 3u) ? &g_qwen_gdn_pipes.glim_wog_iq2_xs_c3
                                                                          : ((n_cols == 4u || multi_c4) ? &g_qwen_gdn_pipes.glim_wog_iq2_xs_c4
                                                                                                        : (use_c8 ? &g_qwen_gdn_pipes.glim_wog_iq2_xs_c8 : &g_qwen_gdn_pipes.glim_wog_iq2_xs_c5))));
        } else if (t_a->type == GGML_TYPE_IQ3_XXS) {
            pipe_ptr = (n_cols == 1u) ? &g_qwen_gdn_pipes.glim_wog_iq3_xxs_c1
                                      : ((n_cols == 2u) ? &g_qwen_gdn_pipes.glim_wog_iq3_xxs_c2
                                                        : ((n_cols == 3u) ? &g_qwen_gdn_pipes.glim_wog_iq3_xxs_c3
                                                                          : ((n_cols == 4u || multi_c4) ? &g_qwen_gdn_pipes.glim_wog_iq3_xxs_c4
                                                                                                        : (use_c8 ? &g_qwen_gdn_pipes.glim_wog_iq3_xxs_c8 : &g_qwen_gdn_pipes.glim_wog_iq3_xxs_c5))));
        } else {
            pipe_ptr = (n_cols == 1u && !strict_wog_f16) ? &g_qwen_gdn_pipes.glim_wog_iq4_xs_c1
                                      : ((n_cols <= 2u) ? &g_qwen_gdn_pipes.glim_wog_iq4_xs_c2
                                                        : ((n_cols == 3u) ? &g_qwen_gdn_pipes.glim_wog_iq4_xs_c3
                                                                          : ((n_cols == 4u || multi_c4) ? &g_qwen_gdn_pipes.glim_wog_iq4_xs_c4
                                                                                                        : ((n_cols == 5u) ? &g_qwen_gdn_pipes.glim_wog_iq4_xs_c5
                                                                                                                          : ((n_cols == 6u) ? &g_qwen_gdn_pipes.glim_wog_iq4_xs_c6 : &g_qwen_gdn_pipes.glim_wog_iq4_xs_c8)))));
        }
        if (n_cols >= 2u) {
            g_qwen_glim_c3_dispatches.fetch_add(1, std::memory_order_relaxed);
        }
        GGML_ASSERT(pipe_ptr && *pipe_ptr);
        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, *pipe_ptr, 1);

        QwenGlimWogPushConstants pc{
            static_cast<uint32_t>(t_a->ne[0]),
            static_cast<uint32_t>(t_a->ne[1]),
            n_cols,
            x_mis / 16u,
            static_cast<uint32_t>(t_x->nb[1] / 16u),
            d_mis / 4u,
            static_cast<uint32_t>(dst->nb[1] / sizeof(float)),
            g_mis / 16u,
            static_cast<uint32_t>(t_gate->nb[1] / 16u),
        };

        const vk_subbuffer b_a    = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_a,    false);
        const vk_subbuffer b_x    = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_x,    true);
        const vk_subbuffer b_dst  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, dst,    true);
        const vk_subbuffer b_gate = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_gate, true);

        if (t_a->type == GGML_TYPE_IQ4_XS) {
            ggml_vk_dispatch_pipeline(ctx, subctx, *pipe_ptr, { b_a, b_x, b_dst, b_gate }, pc, { static_cast<uint32_t>(t_a->ne[1]) * n_col_blks, wog_grid_y, 1u });
        } else {
            const vk_subbuffer b_lut = qwen_glim_lut_subbuffer(t_a->type);
            ggml_vk_dispatch_pipeline(ctx, subctx, *pipe_ptr, { b_a, b_x, b_dst, b_gate, b_lut }, pc, { static_cast<uint32_t>(t_a->ne[1]) * n_col_blks, 1u, 1u });
            g_qwen_glim_plan1234_counts[2].fetch_add(1, std::memory_order_relaxed);
        }
        g_qwen_glim_fused_counts[2].fetch_add(1, std::memory_order_relaxed);
        g_qwen_glim_stage_a_counts[2].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    if (std::strncmp(dst->name, "qwen_glim_pnp", 13) == 0) {
        qwen_ensure_gdn_pipelines(ctx);
        auto & pipe = g_qwen_gdn_pipes.glim_pnp;
        const ggml_tensor * t_x   = dst->src[0];
        const ggml_tensor * t_w1  = dst->src[1];
        const ggml_tensor * t_rin = dst->src[2];
        const ggml_tensor * t_w2  = dst->src[3];
        GGML_ASSERT(pipe && t_x && t_w1 && t_rin && t_w2 && dst->ne[0] == 6656 && (dst->ne[1] & 1) == 0);
        const uint32_t n_cols = static_cast<uint32_t>(dst->ne[1] / 2);
        GGML_ASSERT(n_cols >= 1u && t_x->ne[1] == n_cols && t_rin->ne[1] == n_cols);
        const uint32_t x_mis  = get_misalign_bytes(ctx, t_x);
        const uint32_t w1_mis = get_misalign_bytes(ctx, t_w1);
        const uint32_t r_mis  = get_misalign_bytes(ctx, t_rin);
        const uint32_t w2_mis = get_misalign_bytes(ctx, t_w2);
        const uint32_t d_mis  = get_misalign_bytes(ctx, dst);
        GGML_ASSERT(((x_mis | w1_mis | r_mis | w2_mis | d_mis) & 3u) == 0u);

        float eps1 = 1e-8f;
        float eps2 = 1e-5f;
        std::memcpy(&eps1, &dst->op_params[1], sizeof(float));
        std::memcpy(&eps2, &dst->op_params[2], sizeof(float));

        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, pipe, 1);

        const vk_subbuffer b_x   = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_x,   true);
        const vk_subbuffer b_w1  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_w1,  true);
        const vk_subbuffer b_rin = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_rin, true);
        const vk_subbuffer b_w2  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_w2,  true);
        const vk_subbuffer b_dst = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, dst,   true);

        vk_subbuffer b_tap = b_dst;
        uint32_t tap_enable = 0u;
        uint32_t tap_f32_off = 0u;
        uint32_t tap_flush_flags = 0u;
        qwen_glim_prepare_pnpf_direct_tap(
            ctx, dst->name, b_dst, n_cols, &b_tap, &tap_enable, &tap_f32_off, &tap_flush_flags);

        QwenGlimPnpPushConstants pc{
            n_cols,
            x_mis / 4u,
            static_cast<uint32_t>(t_x->nb[1] / sizeof(float)),
            w1_mis / 4u,
            r_mis / 4u,
            static_cast<uint32_t>(t_rin->nb[1] / sizeof(float)),
            w2_mis / 4u,
            d_mis / 4u,
            eps1,
            eps2,
            tap_enable,
            tap_f32_off,
        };

        const uint32_t n_wg_y_pnp  = (n_cols + 127u) >> 7u;
        const size_t   need_xb_pnp = size_t(n_wg_y_pnp) * 208ull * 8192ull;
        dst->op_params[4] = 0;
        dst->op_params[5] = 0;
        if (dst->op_params[3] == 1 &&
            !g_qwen_vk_strict_fp16_determinism.load(std::memory_order_relaxed) &&
            tap_enable == 0u &&
            n_cols > 64u && n_cols <= 1024u &&
            g_qwen_glim_fp16_x_ready.load(std::memory_order_acquire) &&
            g_qwen_gdn_pipes.glim_pnp_fp16 &&
            g_qwen_gdn_pipes.glim_pack_x_fp16 &&
            g_qwen_gdn_pipes.glim_qkvg_gemm_fp16_128x128 &&
            g_qwen_gdn_pipes.glim_fgu_gemm_fp16_128x128 &&
            kQwenGlimFp16X6656Off + need_xb_pnp <= g_qwen_glim_fp16_x_buf->size)
        {
            auto & p_f16 = g_qwen_gdn_pipes.glim_pnp_fp16;
            _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, p_f16, 1u);
            const vk_subbuffer b_xf_pnp = { g_qwen_glim_fp16_x_buf, kQwenGlimFp16X6656Off, need_xb_pnp };
            ggml_vk_dispatch_pipeline(
                ctx, subctx, p_f16, { b_x, b_w1, b_rin, b_w2, b_dst, b_xf_pnp }, pc,
                { n_wg_y_pnp * 32u, 1u, 1u });
            dst->op_params[4] = static_cast<int32_t>(kQwenGlimPnpXf16Magic);
            dst->op_params[5] = static_cast<int32_t>(n_cols);
        } else {
            ggml_vk_dispatch_pipeline(ctx, subctx, pipe, { b_x, b_w1, b_rin, b_w2, b_dst, b_tap }, pc, { n_cols, 1u, 1u });
        }
        qwen_glim_maybe_capture_eagle_tap(ctx, subctx, dst->name, b_dst, d_mis, n_cols);
        qwen_glim_finish_pnpf_direct_tap(subctx, b_dst, d_mis, n_cols, tap_flush_flags);
        g_qwen_glim_stage_a_counts[0].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    if (std::strncmp(dst->name, "qwen_glim_qknr_", 15) == 0) {
        qwen_ensure_gdn_pipelines(ctx);
        auto & pipe = g_qwen_gdn_pipes.glim_qknr;
        const ggml_tensor * t_q   = dst->src[0];
        const ggml_tensor * t_k   = dst->src[1];
        const ggml_tensor * t_wq  = dst->src[2];
        const ggml_tensor * t_wk  = dst->src[3];
        const ggml_tensor * t_pos = dst->src[4];
        const uint32_t n_tok = static_cast<uint32_t>(dst->ne[1]);
        GGML_ASSERT(pipe && t_q && t_k && t_wq && t_wk && t_pos && dst->ne[0] == 4352 && n_tok >= 1u);
        const uint32_t q_mis   = get_misalign_bytes(ctx, t_q);
        const uint32_t k_mis   = get_misalign_bytes(ctx, t_k);
        const uint32_t wq_mis  = get_misalign_bytes(ctx, t_wq);
        const uint32_t wk_mis  = get_misalign_bytes(ctx, t_wk);
        const uint32_t pos_mis = get_misalign_bytes(ctx, t_pos);
        const uint32_t d_mis   = get_misalign_bytes(ctx, dst);
        GGML_ASSERT(((q_mis | k_mis | wq_mis | wk_mis | d_mis) & 7u) == 0u && (pos_mis & 3u) == 0u &&
                    ((t_q->nb[1] | t_q->nb[2] | t_k->nb[1] | t_k->nb[2]) & 7u) == 0u);

        const uint32_t use_rope    = static_cast<uint32_t>(dst->op_params[1]);
        const uint32_t n_rot_pairs = static_cast<uint32_t>(dst->op_params[2]);
        float eps = 1e-5f;
        float theta_scale = 1.0f;
        float freq_scale = 1.0f;
        float attn_factor = 1.0f;
        std::memcpy(&eps,         &dst->op_params[3], sizeof(float));
        std::memcpy(&theta_scale, &dst->op_params[4], sizeof(float));
        std::memcpy(&freq_scale,  &dst->op_params[5], sizeof(float));
        std::memcpy(&attn_factor, &dst->op_params[6], sizeof(float));

        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, pipe, 1);

        QwenGlimQkNormRopePushConstants pc{
            n_tok,
            q_mis / 8u,
            static_cast<uint32_t>(t_q->nb[1] / 8u),
            static_cast<uint32_t>(t_q->nb[2] / 8u),
            k_mis / 8u,
            static_cast<uint32_t>(t_k->nb[1] / 8u),
            static_cast<uint32_t>(t_k->nb[2] / 8u),
            wq_mis / 8u,
            wk_mis / 8u,
            pos_mis / 4u,
            d_mis / 8u,
            use_rope,
            n_rot_pairs,
            eps,
            theta_scale,
            freq_scale,
            attn_factor,
        };

        const vk_subbuffer b_q   = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_q,   true);
        const vk_subbuffer b_k   = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_k,   true);
        const vk_subbuffer b_wq  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_wq,  true);
        const vk_subbuffer b_wk  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_wk,  true);
        const vk_subbuffer b_pos = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_pos, true);
        const vk_subbuffer b_dst = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, dst,   true);

        ggml_vk_dispatch_pipeline(ctx, subctx, pipe, { b_q, b_k, b_wq, b_wk, b_pos, b_dst }, pc, { 34u, n_tok, 1u });
        g_qwen_glim_stage_a_counts[1].fetch_add(1, std::memory_order_relaxed);
        return;
    }
#endif

    if (std::strncmp(dst->name, "qwen_gdn_csl_", 13) == 0) {
        qwen_ensure_gdn_pipelines(ctx);
        auto & pipe = g_qwen_gdn_pipes.gdn_csl;
        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, pipe, 1);

        const ggml_tensor * t_in = dst->src[0];
        const ggml_tensor * t_w  = dst->src[1];

        const uint32_t qk_heads = static_cast<uint32_t>(dst->op_params[0]);
        float eps = 1e-6f;
        std::memcpy(&eps, &dst->op_params[1], sizeof(float));
        const uint32_t conv_channels = static_cast<uint32_t>(dst->ne[0]);
        const uint32_t n_seq_tokens  = static_cast<uint32_t>(dst->ne[1]);
        const uint32_t n_seqs        = static_cast<uint32_t>(dst->ne[2]);

        QwenGdnConvSiluL2PushConstants pc{
            static_cast<uint32_t>(t_in->nb[1] / sizeof(float)),
            static_cast<uint32_t>(t_in->nb[2] / sizeof(float)),
            static_cast<uint32_t>(t_w->nb[1] / sizeof(float)),
            static_cast<uint32_t>(dst->nb[1] / sizeof(float)),
            static_cast<uint32_t>(dst->nb[2] / sizeof(float)),
            qk_heads,
            qwen_f32_off(ctx, t_in),
            qwen_f32_off(ctx, t_w),
            qwen_f32_off(ctx, dst),
            eps / 128.0f,
            1.0f / std::sqrt(128.0f),
        };

        const vk_subbuffer b_in = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_in, true);
        const vk_subbuffer b_w  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_w,  true);
        const vk_subbuffer b_d  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, dst,  true);

        ggml_vk_dispatch_pipeline(ctx, subctx, pipe, { b_in, b_w, b_d }, pc, { conv_channels, n_seq_tokens, n_seqs });
        g_qwen_gdn_counts[4].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    if (std::strncmp(dst->name, "qwen_gdn_gt_", 12) == 0) {
        qwen_ensure_gdn_pipelines(ctx);
        auto & pipe = g_qwen_gdn_pipes.gdn_gt;
        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, pipe, 1);

        const ggml_tensor * t_b  = dst->src[0];
        const ggml_tensor * t_a  = dst->src[1];
        const ggml_tensor * t_dt = dst->src[2];
        const ggml_tensor * t_sa = dst->src[3];

        const uint32_t num_v_heads = static_cast<uint32_t>(dst->ne[0]);
        const uint32_t n_tokens    = static_cast<uint32_t>(dst->ne[1] * dst->ne[2]);

        QwenGdnGatesPushConstants pc{
            num_v_heads,
            n_tokens,
            static_cast<uint32_t>(t_b->nb[1] / sizeof(float)),
            static_cast<uint32_t>(t_a->nb[1] / sizeof(float)),
            qwen_f32_off(ctx, t_b),
            qwen_f32_off(ctx, t_a),
            qwen_f32_off(ctx, t_dt),
            qwen_f32_off(ctx, t_sa),
            qwen_f32_off(ctx, dst),
        };

        const vk_subbuffer b_b  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_b,  true);
        const vk_subbuffer b_a  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_a,  true);
        const vk_subbuffer b_dt = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_dt, true);
        const vk_subbuffer b_sa = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_sa, true);
        const vk_subbuffer b_d  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, dst,  true);

        ggml_vk_dispatch_pipeline(ctx, subctx, pipe, { b_b, b_a, b_dt, b_sa, b_d }, pc, { 64u, n_tokens, 1u });
        g_qwen_gdn_counts[0].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    if (std::strncmp(dst->name, "qwen_gdn_ip_", 12) == 0) {
        qwen_ensure_gdn_pipelines(ctx);
        auto & pipe = g_qwen_gdn_pipes.gdn_ip;
        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, pipe, 1);

        const ggml_tensor * t_q    = dst->src[0];
        const ggml_tensor * t_k    = dst->src[1];
        const ggml_tensor * t_v    = dst->src[2];
        const ggml_tensor * t_g    = dst->src[3];
        const ggml_tensor * t_beta = dst->src[4];
        const ggml_tensor * t_sin  = dst->src[5];
        const ggml_tensor * t_sout = dst->src[6];

        const uint32_t S_v      = static_cast<uint32_t>(t_v->ne[0]);
        const uint32_t H        = static_cast<uint32_t>(t_v->ne[1]);
        const uint32_t n_tokens = static_cast<uint32_t>(t_v->ne[2]);
        const uint32_t n_seqs   = static_cast<uint32_t>(t_v->ne[3]);

        QwenGdnInplacePushConstants pc{
            H, n_tokens, n_seqs,
            static_cast<uint32_t>(t_q->nb[1] / sizeof(float)),
            static_cast<uint32_t>(t_q->nb[2] / sizeof(float)),
            static_cast<uint32_t>(t_q->nb[3] / sizeof(float)),
            static_cast<uint32_t>(t_v->nb[1] / sizeof(float)),
            static_cast<uint32_t>(t_v->nb[2] / sizeof(float)),
            static_cast<uint32_t>(t_v->nb[3] / sizeof(float)),
            static_cast<uint32_t>(t_beta->nb[1] / sizeof(float)),
            static_cast<uint32_t>(t_beta->nb[2] / sizeof(float)),
            static_cast<uint32_t>(t_beta->nb[3] / sizeof(float)),
            static_cast<uint32_t>(t_q->ne[1]),
            static_cast<uint32_t>(t_v->ne[3] / t_q->ne[3]),
            1.0f / std::sqrt(static_cast<float>(S_v)),
            qwen_f32_off(ctx, t_q),
            qwen_f32_off(ctx, t_k),
            qwen_f32_off(ctx, t_v),
            qwen_f32_off(ctx, t_g),
            qwen_f32_off(ctx, t_beta),
            qwen_f32_off(ctx, t_sin),
            qwen_f32_off(ctx, t_sout),
            qwen_f32_off(ctx, dst),
        };

        const vk_subbuffer b_q    = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_q,    true);
        const vk_subbuffer b_k    = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_k,    true);
        const vk_subbuffer b_v    = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_v,    true);
        const vk_subbuffer b_g    = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_g,    true);
        const vk_subbuffer b_beta = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_beta, true);
        const vk_subbuffer b_sin  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_sin,  true);
        const vk_subbuffer b_sout = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_sout, true);
        const vk_subbuffer b_d    = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, dst,    true);

        ggml_vk_dispatch_pipeline(
            ctx, subctx, pipe, { b_q, b_k, b_v, b_g, b_beta, b_sin, b_sout, b_d }, pc, { H, n_seqs, S_v });
        ctx->unsynced_nodes_written.push_back(t_sout);
        g_qwen_gdn_counts[1].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    if (std::strncmp(dst->name, "qwen_rng_128_", 13) == 0) {
        qwen_ensure_gdn_pipelines(ctx);
        auto & pipe = g_qwen_gdn_pipes.rng_128;
        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, pipe, 1);

        const ggml_tensor * t_x = dst->src[0];
        const ggml_tensor * t_w = dst->src[1];
        const ggml_tensor * t_z = dst->src[2];

        float eps = 1e-6f;
        std::memcpy(&eps, &dst->op_params[1], sizeof(float));

        const uint32_t H        = static_cast<uint32_t>(dst->ne[1]);
        const uint32_t n_tokens = static_cast<uint32_t>(dst->ne[2] * dst->ne[3]);

        QwenRng128PushConstants pc{
            H,
            static_cast<uint32_t>(t_z->nb[1] / sizeof(float)),
            static_cast<uint32_t>(t_z->nb[2] / sizeof(float)),
            qwen_f32_off(ctx, t_x),
            qwen_f32_off(ctx, t_w),
            qwen_f32_off(ctx, t_z),
            qwen_f32_off(ctx, dst),
            eps,
        };

        const vk_subbuffer b_x = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_x, true);
        const vk_subbuffer b_w = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_w, true);
        const vk_subbuffer b_z = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_z, true);
        const vk_subbuffer b_d = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, dst, true);

        ggml_vk_dispatch_pipeline(ctx, subctx, pipe, { b_x, b_w, b_z, b_d }, pc, { 128u, H, n_tokens });
        g_qwen_gdn_counts[2].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    __real__Z15ggml_vk_upscaleP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorPS6_(ctx, subctx, src0, dst);
}

void __wrap__Z15ggml_vk_mul_matP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi(
    ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_cgraph * cgraph, int node_idx)
{
    qwen_relax_decode_submit_node_cap(ctx);
#if defined(GLIMMER15_NATIVE_TITLE)
    ggml_tensor * dst = (cgraph && node_idx >= 0 && node_idx < cgraph->n_nodes) ? cgraph->nodes[node_idx] : nullptr;
    const ggml_tensor * t_a = dst ? dst->src[0] : nullptr;
    const ggml_tensor * t_x = dst ? dst->src[1] : nullptr;
    const bool a_is_soa4 = (t_a && static_cast<uint32_t>(t_a->op_params[15]) == kQwenGlimSoa4Magic);
    if (a_is_soa4 &&
        ctx && ctx->device && ctx->device->subgroup_size == 64u && ctx->num_additional_fused_ops == 0 &&
        dst && t_a && t_x &&
        dst->type == GGML_TYPE_F32 && t_x->type == GGML_TYPE_F32 &&
        (t_a->type == GGML_TYPE_IQ2_XS || t_a->type == GGML_TYPE_IQ2_S ||
         t_a->type == GGML_TYPE_IQ3_XXS || t_a->type == GGML_TYPE_IQ4_XS) &&
        dst->ne[1] >= 1 && dst->ne[2] == 1 && dst->ne[3] == 1 &&
        t_a->ne[2] == 1 && t_a->ne[3] == 1 &&
        t_x->ne[1] == dst->ne[1] && t_x->ne[2] == 1 && t_x->ne[3] == 1 &&
        t_a->ne[0] == t_x->ne[0] && t_a->ne[1] == dst->ne[0] &&
        (t_a->ne[0] & 511) == 0 && (t_a->ne[1] & 3) == 0 &&
        ggml_is_contiguous(t_a) &&
        t_x->nb[0] == sizeof(float) && (t_x->nb[1] & 15u) == 0u &&
        dst->nb[0] == sizeof(float) && (dst->nb[1] & 3u) == 0u &&
        ggml_nbytes(t_a) <= ctx->device->properties.limits.maxStorageBufferRange &&
        (static_cast<uint64_t>(t_a->ne[1]) + 15ull) / 16ull <= ctx->device->properties.limits.maxComputeWorkGroupCount[0])
    {
        const uint32_t x_mis = get_misalign_bytes(ctx, t_x);
        const uint32_t d_mis = get_misalign_bytes(ctx, dst);
        if (get_misalign_bytes(ctx, t_a) == 0u && (x_mis & 15u) == 0u && (d_mis & 3u) == 0u) {
            qwen_ensure_gdn_pipelines(ctx);
            const uint32_t n_cols = static_cast<uint32_t>(dst->ne[1]);
            const bool is_iq4_mmv     = (t_a->type == GGML_TYPE_IQ4_XS);
            const bool strict_mmv_det = is_iq4_mmv && g_qwen_vk_strict_fp16_determinism.load(std::memory_order_relaxed);
            const bool strict_c1_mmv  = false;
            const bool can_single_c8  = is_iq4_mmv
                ? (!strict_mmv_det && n_cols >= 7u && n_cols <= 8u)
                : (n_cols >= 6u && n_cols <= 8u && t_a->type != GGML_TYPE_IQ2_S);
            const bool can_single_c12 = false;
            const bool can_multi_c4   = (!strict_c1_mmv && !can_single_c8 &&
                                         (is_iq4_mmv
                                             ? (strict_mmv_det && n_cols >= 7u && n_cols <= 16u)
                                             : (n_cols >= 9u && n_cols <= 16u && t_a->type != GGML_TYPE_IQ2_S)) &&
                                         ((static_cast<uint64_t>(t_a->ne[1]) * ((n_cols + 3u) >> 2u) + 15ull) / 16ull <=
                                          ctx->device->properties.limits.maxComputeWorkGroupCount[0]));
            const bool use_gemm   = (!strict_c1_mmv && !can_single_c8 && !can_single_c12 && !can_multi_c4 &&
                                     (n_cols >= 9u || t_a->type == GGML_TYPE_IQ2_S));
            const bool use_gemm_d = (use_gemm && n_cols <= 16u);
            const bool use_gemm_m = (use_gemm && !use_gemm_d && n_cols <= 32u);
            const uint32_t mmv_col_blks = can_multi_c4 ? ((n_cols + 3u) >> 2u) : 1u;
            vk_pipeline * pipe_ptr = nullptr;
            if (use_gemm_d) {
                if (t_a->type == GGML_TYPE_IQ2_XS)       pipe_ptr = &g_qwen_gdn_pipes.glim_gemm_d_iq2_xs;
                else if (t_a->type == GGML_TYPE_IQ2_S)   pipe_ptr = &g_qwen_gdn_pipes.glim_gemm_d_iq2_s;
                else if (t_a->type == GGML_TYPE_IQ3_XXS) pipe_ptr = &g_qwen_gdn_pipes.glim_gemm_d_iq3_xxs;
                else                                     pipe_ptr = &g_qwen_gdn_pipes.glim_gemm_d_iq4_xs;
                g_qwen_glim_c3_dispatches.fetch_add(1, std::memory_order_relaxed);
            } else if (use_gemm_m) {
                if (t_a->type == GGML_TYPE_IQ2_XS)       pipe_ptr = &g_qwen_gdn_pipes.glim_gemm_m_iq2_xs;
                else if (t_a->type == GGML_TYPE_IQ2_S)   pipe_ptr = &g_qwen_gdn_pipes.glim_gemm_m_iq2_s;
                else if (t_a->type == GGML_TYPE_IQ3_XXS) pipe_ptr = &g_qwen_gdn_pipes.glim_gemm_m_iq3_xxs;
                else                                     pipe_ptr = &g_qwen_gdn_pipes.glim_gemm_m_iq4_xs;
            } else if (use_gemm) {
                if (t_a->type == GGML_TYPE_IQ2_XS)       pipe_ptr = &g_qwen_gdn_pipes.glim_gemm_iq2_xs;
                else if (t_a->type == GGML_TYPE_IQ2_S)   pipe_ptr = &g_qwen_gdn_pipes.glim_gemm_iq2_s;
                else if (t_a->type == GGML_TYPE_IQ3_XXS) pipe_ptr = &g_qwen_gdn_pipes.glim_gemm_iq3_xxs;
                else                                     pipe_ptr = &g_qwen_gdn_pipes.glim_gemm_iq4_xs;
            } else {
                if (t_a->type == GGML_TYPE_IQ2_XS) {
                    pipe_ptr = (n_cols == 1u) ? &g_qwen_gdn_pipes.glim_mmv_iq2_xs_c1
                                              : ((n_cols == 2u) ? &g_qwen_gdn_pipes.glim_mmv_iq2_xs_c2
                                                                : ((n_cols == 3u) ? &g_qwen_gdn_pipes.glim_mmv_iq2_xs_c3
                                                                                  : ((n_cols == 4u || can_multi_c4) ? &g_qwen_gdn_pipes.glim_mmv_iq2_xs_c4
                                                                                                                    : (can_single_c8 ? &g_qwen_gdn_pipes.glim_mmv_iq2_xs_c8 : &g_qwen_gdn_pipes.glim_mmv_iq2_xs_c5))));
                } else if (t_a->type == GGML_TYPE_IQ3_XXS) {
                    const ggml_tensor * next_am =
                        (cgraph && node_idx + 1 < cgraph->n_nodes) ? cgraph->nodes[node_idx + 1] : nullptr;
                    const bool fuse_lmh_top2 =
                        (!can_multi_c4 && n_cols <= 8u && d_mis == 0u &&
                         t_a->ne[0] == 6656 && t_a->ne[1] == 202048 &&
                         next_am && next_am->op == GGML_OP_UPSCALE && next_am->src[0] == dst &&
                         std::strncmp(next_am->name, "qwen_argmax_m", 13) == 0 &&
                         static_cast<uint32_t>(dst->nb[1] / sizeof(float)) >= ((static_cast<uint32_t>(t_a->ne[1]) + 15u) >> 4u) * 4u);
                    if (fuse_lmh_top2) {
                        g_qwen_lmh_top2_tensor = dst;
                        pipe_ptr = (n_cols == 1u) ? &g_qwen_gdn_pipes.glim_lmh_top2_iq3_xxs_c1
                                                  : ((n_cols == 2u) ? &g_qwen_gdn_pipes.glim_lmh_top2_iq3_xxs_c2
                                                                    : ((n_cols == 3u) ? &g_qwen_gdn_pipes.glim_lmh_top2_iq3_xxs_c3
                                                                                      : ((n_cols == 4u) ? &g_qwen_gdn_pipes.glim_lmh_top2_iq3_xxs_c4
                                                                                                        : (can_single_c8 ? &g_qwen_gdn_pipes.glim_lmh_top2_iq3_xxs_c8
                                                                                                                         : &g_qwen_gdn_pipes.glim_lmh_top2_iq3_xxs_c5))));
                    } else {
                        g_qwen_lmh_top2_tensor = nullptr;
                        pipe_ptr = (n_cols == 1u) ? &g_qwen_gdn_pipes.glim_mmv_iq3_xxs_c1
                                                  : ((n_cols == 2u) ? &g_qwen_gdn_pipes.glim_mmv_iq3_xxs_c2
                                                                    : ((n_cols == 3u) ? &g_qwen_gdn_pipes.glim_mmv_iq3_xxs_c3
                                                                                      : ((n_cols == 4u || can_multi_c4) ? &g_qwen_gdn_pipes.glim_mmv_iq3_xxs_c4
                                                                                                                        : (can_single_c8 ? &g_qwen_gdn_pipes.glim_mmv_iq3_xxs_c8 : &g_qwen_gdn_pipes.glim_mmv_iq3_xxs_c5))));
                    }
                } else {
                    const ggml_tensor * next_am =
                        (cgraph && node_idx + 1 < cgraph->n_nodes) ? cgraph->nodes[node_idx + 1] : nullptr;
                    const bool fuse_lmh_top2 =
                        (!can_multi_c4 && !can_single_c12 && (n_cols <= 8u || strict_c1_mmv) && d_mis == 0u &&
                         t_a->ne[0] == 6656 && t_a->ne[1] == 202048 &&
                         next_am && next_am->op == GGML_OP_UPSCALE && next_am->src[0] == dst &&
                         std::strncmp(next_am->name, "qwen_argmax_m", 13) == 0 &&
                         static_cast<uint32_t>(dst->nb[1] / sizeof(float)) >= ((static_cast<uint32_t>(t_a->ne[1]) + 15u) >> 4u) * 4u);
                    if (fuse_lmh_top2) {
                        g_qwen_lmh_top2_tensor = dst;
                        pipe_ptr = (n_cols == 1u && !strict_mmv_det) ? &g_qwen_gdn_pipes.glim_lmh_top2_iq4_xs_c1
                                                  : ((n_cols <= 2u) ? &g_qwen_gdn_pipes.glim_lmh_top2_iq4_xs_c2
                                                                    : ((n_cols == 3u) ? &g_qwen_gdn_pipes.glim_lmh_top2_iq4_xs_c3
                                                                                      : ((n_cols == 4u) ? &g_qwen_gdn_pipes.glim_lmh_top2_iq4_xs_c4
                                                                                                        : ((n_cols == 5u) ? &g_qwen_gdn_pipes.glim_lmh_top2_iq4_xs_c5
                                                                                                                          : ((n_cols == 6u) ? &g_qwen_gdn_pipes.glim_lmh_top2_iq4_xs_c6
                                                                                                                                            : &g_qwen_gdn_pipes.glim_lmh_top2_iq4_xs_c8)))));
                    } else {
                        g_qwen_lmh_top2_tensor = nullptr;
                        pipe_ptr = (n_cols == 1u && !strict_mmv_det) ? &g_qwen_gdn_pipes.glim_mmv_iq4_xs_c1
                                                  : ((n_cols <= 2u) ? &g_qwen_gdn_pipes.glim_mmv_iq4_xs_c2
                                                                    : ((n_cols == 3u) ? &g_qwen_gdn_pipes.glim_mmv_iq4_xs_c3
                                                                                      : ((n_cols == 4u || can_multi_c4) ? &g_qwen_gdn_pipes.glim_mmv_iq4_xs_c4
                                                                                                                        : ((n_cols == 5u) ? &g_qwen_gdn_pipes.glim_mmv_iq4_xs_c5
                                                                                                                                          : ((n_cols == 6u) ? &g_qwen_gdn_pipes.glim_mmv_iq4_xs_c6
                                                                                                                                                            : (can_single_c8 ? &g_qwen_gdn_pipes.glim_mmv_iq4_xs_c8 : &g_qwen_gdn_pipes.glim_mmv_iq4_xs_c12))))));
                    }
                }
                if (n_cols >= 2u) {
                    g_qwen_glim_c3_dispatches.fetch_add(1, std::memory_order_relaxed);
                }
            }
            const bool have_fgu_xf16 =
                (static_cast<uint32_t>(t_x->op_params[4]) == kQwenGlimFguXf16Magic &&
                 static_cast<uint32_t>(t_x->op_params[5]) == n_cols);
            if (static_cast<uint32_t>(t_x->op_params[4]) == kQwenGlimFguXf16Magic) {
                const_cast<ggml_tensor *>(t_x)->op_params[4] = 0;
            }
            if (use_gemm && t_a->type == GGML_TYPE_IQ4_XS && n_cols > 64u && n_cols <= 1024u &&
                ((d_mis | dst->nb[1]) & 15u) == 0u &&
                g_qwen_glim_fp16_x_ready.load(std::memory_order_acquire) &&
                g_qwen_gdn_pipes.glim_pack_x_fp16 &&
                g_qwen_gdn_pipes.glim_gemm_fp16_128x128)
            {
                const uint32_t total_rows = static_cast<uint32_t>(t_a->ne[1]);
                const uint32_t n_k32      = static_cast<uint32_t>(t_a->ne[0]) >> 5u;
                const uint32_t n_wg_x     = (total_rows + 127u) >> 7u;
                const uint32_t n_wg_y     = (n_cols + 127u) >> 7u;
                const size_t   need_xb    = size_t(n_wg_y) * size_t(n_k32) * 8192ull;
                if (n_wg_x <= ctx->device->properties.limits.maxComputeWorkGroupCount[0] &&
                    need_xb <= kQwenGlimFp16X6656Off) {
                    if (!ctx->unsynced_nodes_written.empty()) {
                        ggml_vk_sync_buffers(ctx, subctx);
                    } else if (have_fgu_xf16) {
                        qwen_glim_emit_compute_raw_barrier(subctx);
                    }
                    auto & p_pkx = g_qwen_gdn_pipes.glim_pack_x_fp16;
                    auto & p_g16 = g_qwen_gdn_pipes.glim_gemm_fp16_128x128;
                    _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, p_g16, 1u);

                    const vk_subbuffer b_a   = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_a, false);
                    const vk_subbuffer b_x   = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_x, true);
                    const vk_subbuffer b_dst = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, dst, true);
                    const vk_subbuffer b_xf  = { g_qwen_glim_fp16_x_buf, 0u, need_xb };

                    if (!have_fgu_xf16) {
                        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, p_pkx, 1u);
                        ggml_vk_dispatch_pipeline(
                            ctx, subctx, p_pkx, { b_x, b_x, b_xf },
                            QwenGlimPackXFp16PushConstants{
                                static_cast<uint32_t>(t_a->ne[0]), n_cols, x_mis / 16u,
                                static_cast<uint32_t>(t_x->nb[1] / 16u), 0u, 0u, 0u },
                            { n_k32, n_wg_y, 1u });
                        qwen_glim_emit_compute_raw_barrier(subctx);
                    } else {
                        g_qwen_glim_xfp16_elided_packs.fetch_add(1, std::memory_order_relaxed);
                    }
                    ggml_vk_dispatch_pipeline(
                        ctx, subctx, p_g16, { b_a, b_xf, b_dst },
                        QwenGlimFp16GemmPushConstants{
                            n_k32, total_rows, n_cols, d_mis / 4u,
                            static_cast<uint32_t>(dst->nb[1] / sizeof(float)) },
                        { n_wg_x, n_wg_y, 1u });

                    g_qwen_glim_stage_b_counts[3].fetch_add(1, std::memory_order_relaxed);
                    g_qwen_glim_fp16_gemm_dispatches.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
            }
            if (pipe_ptr && *pipe_ptr) {
                _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(ctx, *pipe_ptr, 1);
                QwenGlimMatVecPushConstants pc{
                    static_cast<uint32_t>(t_a->ne[0]),
                    static_cast<uint32_t>(t_a->ne[1]),
                    n_cols,
                    x_mis / 16u,
                    static_cast<uint32_t>(t_x->nb[1] / 16u),
                    d_mis / 4u,
                    static_cast<uint32_t>(dst->nb[1] / sizeof(float)),
                };
                const vk_subbuffer b_a   = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_a, false);
                const vk_subbuffer b_x   = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, t_x, true);
                const vk_subbuffer b_dst = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, dst, true);
                const uint32_t mmv_grid_x = use_gemm ? static_cast<uint32_t>(t_a->ne[1]) : (static_cast<uint32_t>(t_a->ne[1]) * mmv_col_blks);
                const uint32_t mmv_grid_y = (use_gemm || strict_c1_mmv) ? n_cols : 1u;
                if (t_a->type == GGML_TYPE_IQ4_XS) {
                    ggml_vk_dispatch_pipeline(
                        ctx, subctx, *pipe_ptr, { b_a, b_x, b_dst }, pc,
                        { mmv_grid_x, mmv_grid_y, 1u });
                } else {
                    const vk_subbuffer b_lut = qwen_glim_lut_subbuffer(t_a->type);
                    ggml_vk_dispatch_pipeline(
                        ctx, subctx, *pipe_ptr, { b_a, b_x, b_dst, b_lut }, pc,
                        { mmv_grid_x, use_gemm ? n_cols : 1u, 1u });
                    if (!use_gemm) {
                        g_qwen_glim_plan1234_counts[2].fetch_add(1, std::memory_order_relaxed);
                    }
                }
                if (use_gemm) {
                    g_qwen_glim_stage_b_counts[3].fetch_add(1, std::memory_order_relaxed);
                    if (use_gemm_m || use_gemm_d) {
                        g_qwen_glim_plan1234_counts[1].fetch_add(1, std::memory_order_relaxed);
                    }
                } else {
                    g_qwen_glim_fused_counts[2].fetch_add(1, std::memory_order_relaxed);
                }
                return;
            }
        }
    }
    GGML_ASSERT(!a_is_soa4 && "SOA4-transposed tensor must never fall through to upstream ggml_vk_mul_mat");
#else
    ggml_tensor * dst = (cgraph && node_idx >= 0 && node_idx < cgraph->n_nodes) ? cgraph->nodes[node_idx] : nullptr;
    ggml_tensor * src0 = dst ? dst->src[0] : nullptr;
    ggml_tensor * src1 = dst ? dst->src[1] : nullptr;
    if (ctx && ctx->num_additional_fused_ops == 0 && dst && src0 && src1 &&
        dst->ne[1] > 32 && (dst->ne[1] % 32) == 0 && dst->ne[1] <= 512 &&
        dst->ne[2] == 1 && dst->ne[3] == 1 &&
        src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src1->ne[1] == dst->ne[1] && src1->ne[2] == 1 && src1->ne[3] == 1)
    {
        const ggml_tensor d_orig = *dst;
        ggml_tensor s1_view = *src1;
        s1_view.view_src = src1->view_src ? src1->view_src : src1;
        s1_view.ne[1] = 32;
        s1_view.nb[2] = 32 * src1->nb[1];
        s1_view.nb[3] = s1_view.nb[2];

        dst->view_src = d_orig.view_src ? d_orig.view_src : dst;
        dst->ne[1] = 32;
        dst->nb[2] = 32 * d_orig.nb[1];
        dst->nb[3] = dst->nb[2];
        dst->src[1] = &s1_view;

        for (int64_t off = 0; off < d_orig.ne[1]; off += 32) {
            s1_view.view_offs = src1->view_offs + static_cast<size_t>(off) * src1->nb[1];
            s1_view.data      = static_cast<uint8_t *>(s1_view.view_src->data) + s1_view.view_offs;
            dst->view_offs    = d_orig.view_offs + static_cast<size_t>(off) * d_orig.nb[1];
            ctx->prealloc_y_last_pipeline_used = nullptr;
            ctx->prealloc_y_last_tensor_used   = nullptr;
            __real__Z15ggml_vk_mul_matP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi(ctx, subctx, cgraph, node_idx);
        }
        ctx->prealloc_y_last_pipeline_used = nullptr;
        ctx->prealloc_y_last_tensor_used   = nullptr;
        *dst = d_orig;
        return;
    }
#endif
    __real__Z15ggml_vk_mul_matP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi(ctx, subctx, cgraph, node_idx);
}

void __wrap__Z18ggml_vk_mul_mat_idP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi(
    ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_cgraph * cgraph, int node_idx)
{
    qwen_relax_decode_submit_node_cap(ctx);
    ggml_tensor * dst = (cgraph && node_idx >= 0 && node_idx < cgraph->n_nodes) ? cgraph->nodes[node_idx] : nullptr;
    ggml_tensor * src0 = dst ? dst->src[0] : nullptr;
    ggml_tensor * src1 = dst ? dst->src[1] : nullptr;
    ggml_tensor * src2 = dst ? dst->src[2] : nullptr;
    if (ctx && ctx->num_additional_fused_ops == 0 && dst && src0 && src1 && src2 &&
        dst->ne[2] > 32 && (dst->ne[2] % 32) == 0 && dst->ne[2] <= 512 && dst->ne[3] == 1 &&
        src1->ne[2] == dst->ne[2] && src1->ne[3] == 1 &&
        src2->ne[1] == dst->ne[2] && src2->ne[2] == 1 && src2->ne[3] == 1)
    {
        const ggml_tensor d_orig = *dst;
        ggml_tensor s1_view = *src1;
        s1_view.view_src = src1->view_src ? src1->view_src : src1;
        s1_view.ne[2] = 32;
        s1_view.nb[3] = 32 * src1->nb[2];

        ggml_tensor s2_view = *src2;
        s2_view.view_src = src2->view_src ? src2->view_src : src2;
        s2_view.ne[1] = 32;
        s2_view.nb[2] = 32 * src2->nb[1];
        s2_view.nb[3] = s2_view.nb[2];

        dst->view_src = d_orig.view_src ? d_orig.view_src : dst;
        dst->ne[2] = 32;
        dst->nb[3] = 32 * d_orig.nb[2];
        dst->src[1] = &s1_view;
        dst->src[2] = &s2_view;

        for (int64_t off = 0; off < d_orig.ne[2]; off += 32) {
            s1_view.view_offs = src1->view_offs + static_cast<size_t>(off) * src1->nb[2];
            s1_view.data      = static_cast<uint8_t *>(s1_view.view_src->data) + s1_view.view_offs;
            s2_view.view_offs = src2->view_offs + static_cast<size_t>(off) * src2->nb[1];
            s2_view.data      = static_cast<uint8_t *>(s2_view.view_src->data) + s2_view.view_offs;
            dst->view_offs    = d_orig.view_offs + static_cast<size_t>(off) * d_orig.nb[2];
            ctx->prealloc_y_last_pipeline_used = nullptr;
            ctx->prealloc_y_last_tensor_used   = nullptr;
            __real__Z18ggml_vk_mul_mat_idP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi(ctx, subctx, cgraph, node_idx);
        }
        ctx->prealloc_y_last_pipeline_used = nullptr;
        ctx->prealloc_y_last_tensor_used   = nullptr;
        *dst = d_orig;
        return;
    }
    __real__Z18ggml_vk_mul_mat_idP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_cgraphi(ctx, subctx, cgraph, node_idx);
}

#if defined(GLIMMER15_NATIVE_TITLE)
extern "C" __attribute__((visibility("default"))) void qwen_vk_set_strict_fp16_determinism(bool enable) noexcept {
    g_qwen_vk_strict_fp16_determinism.store(enable, std::memory_order_relaxed);
}

#if defined(GLIMMER15_NATIVE_TITLE)
extern "C" __attribute__((visibility("default"))) void qwen_vk_set_q4sk_pen_ids(
    const int32_t * pen_ids,
    uint32_t n_pen_ids,
    uint32_t n_vocab) noexcept
{
    std::lock_guard<std::mutex> lk(g_qwen_q4sk_pen_mtx);
    uint32_t n_uniq = 0u;
    if (pen_ids && n_pen_ids > 0u && n_vocab > 0u) {
        const uint32_t lim = std::min<uint32_t>(n_pen_ids, 272u);
        for (uint32_t i = 0u; i < lim; ++i) {
            const int32_t pid = pen_ids[i];
            if (pid < 0 || static_cast<uint32_t>(pid) >= n_vocab) continue;
            const uint32_t up = static_cast<uint32_t>(pid);
            bool dup = false;
            for (uint32_t j = 0u; j < n_uniq; ++j) {
                if (g_qwen_q4sk_pen_host[1u + j] == up) {
                    dup = true;
                    break;
                }
            }
            if (!dup && n_uniq < 272u) {
                g_qwen_q4sk_pen_host[1u + n_uniq] = up;
                ++n_uniq;
            }
        }
    }
    g_qwen_q4sk_pen_host[0] = n_uniq;
}

extern "C" __attribute__((visibility("default"))) bool qwen_vk_read_last_q4sk_full_logits_col(
    int32_t req_col,
    float * dst,
    uint32_t n_vocab) noexcept
{
    if (!dst || !g_qwen_last_q4sk_src_buf || !g_qwen_last_q4sk_src_buf->ptr ||
        g_qwen_last_q4sk_n_vocab != n_vocab || g_qwen_last_q4sk_n_out == 0u) {
        return false;
    }
    const uint32_t col = (req_col < 0) ? (g_qwen_last_q4sk_n_out - 1u) : static_cast<uint32_t>(req_col);
    if (col >= g_qwen_last_q4sk_n_out) return false;
    const size_t copy_b = size_t(n_vocab) * sizeof(float);
    const size_t off_b  = g_qwen_last_q4sk_src_off_bytes + size_t(col) * g_qwen_last_q4sk_src_stride_bytes;
    if (off_b + copy_b > g_qwen_last_q4sk_src_buf->size) return false;
    _mm_mfence();
    qwen_wc_stream_copy_span(
        reinterpret_cast<uint8_t *>(dst),
        static_cast<const uint8_t *>(g_qwen_last_q4sk_src_buf->ptr),
        off_b,
        copy_b,
        g_qwen_last_q4sk_src_buf->size);
    return true;
}

extern "C" __attribute__((visibility("default"))) uint64_t qwen_q4sk_gpu_dispatch_count() noexcept {
    return g_qwen_q4sk_gpu_dispatches.load(std::memory_order_relaxed);
}
#endif

extern "C" __attribute__((visibility("default"))) void qwen_glim_set_enable_gqa16_fa(bool enable) noexcept {
    g_qwen_glim_enable_gqa16_fa.store(enable, std::memory_order_relaxed);
}

static bool qwen_glim_try_dispatch_gqa16_fa(
    ggml_backend_vk_context * ctx,
    vk_context & subctx,
    const ggml_tensor * q,
    const ggml_tensor * k,
    const ggml_tensor * v,
    const ggml_tensor * mask,
    const ggml_tensor * sinks,
    ggml_tensor * dst)
{
    if (!g_qwen_glim_enable_gqa16_fa.load(std::memory_order_relaxed) ||
        g_qwen_vk_strict_fp16_determinism.load(std::memory_order_relaxed)) {
        return false;
    }
    if (!ctx || !ctx->device || ctx->device->subgroup_size != 64u ||
        !q || !k || !v || !mask || sinks != nullptr || !dst) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || mask->type != GGML_TYPE_F16 ||
        k->type != GGML_TYPE_Q8_0 || v->type != GGML_TYPE_Q4_0) {
        return false;
    }
    if (q->ne[0] != 128 || k->ne[0] != 128 || v->ne[0] != 128 || dst->ne[0] != 128 ||
        q->ne[1] < 2 || q->ne[1] > 16 ||
        q->ne[2] != 32 || k->ne[2] != 2 || v->ne[2] != 2 ||
        q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 ||
        k->ne[1] < 1024 || v->ne[1] != k->ne[1] ||
        mask->ne[0] < k->ne[1] || mask->ne[1] < q->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1 ||
        dst->ne[1] != 32 || dst->ne[2] != q->ne[1] || dst->ne[3] != 1) {
        return false;
    }
    if (q->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) || mask->nb[0] != 2u ||
        k->nb[0] != 34u || v->nb[0] != ((v->type == GGML_TYPE_Q8_0) ? 34u : 18u)) {
        return false;
    }
    float scale = 1.0f, max_bias = 0.0f, logit_softcap = 0.0f;
    std::memcpy(&scale,         reinterpret_cast<const float *>(dst->op_params) + 0, sizeof(float));
    std::memcpy(&max_bias,      reinterpret_cast<const float *>(dst->op_params) + 1, sizeof(float));
    std::memcpy(&logit_softcap, reinterpret_cast<const float *>(dst->op_params) + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    const uint32_t v_blk_sz = (v->type == GGML_TYPE_Q8_0) ? 34u : 18u;
    const uint32_t q_mis = get_misalign_bytes(ctx, q);
    const uint32_t k_mis = get_misalign_bytes(ctx, k);
    const uint32_t v_mis = get_misalign_bytes(ctx, v);
    const uint32_t m_mis = get_misalign_bytes(ctx, mask);
    const uint32_t d_mis = get_misalign_bytes(ctx, dst);
    if (((q_mis | d_mis) & 15u) != 0u || ((q->nb[1] | q->nb[2] | dst->nb[1] | dst->nb[2]) & 15u) != 0u ||
        ((m_mis | mask->nb[1]) & 1u) != 0u ||
        (k_mis % 34u) != 0u || (k->nb[1] % 34u) != 0u || (k->nb[2] % 34u) != 0u ||
        (v_mis % v_blk_sz) != 0u || (v->nb[1] % v_blk_sz) != 0u || (v->nb[2] % v_blk_sz) != 0u) {
        return false;
    }

    qwen_ensure_gdn_pipelines(ctx);
    if (!g_qwen_gdn_pipes.glim_gqa16_fa) {
        return false;
    }
    constexpr size_t kGlimFaSplitBytes = 16ull * 32ull * 36ull * 132ull * sizeof(float);
    if (!g_qwen_glim_fa_split_buf || g_qwen_glim_fa_split_buf->size < kGlimFaSplitBytes) {
        if (g_qwen_glim_fa_split_buf) {
            ggml_vk_destroy_buffer(g_qwen_glim_fa_split_buf);
        }
        g_qwen_glim_fa_split_buf = ggml_vk_create_buffer_check(
            ctx->device,
            kGlimFaSplitBytes,
            vk::MemoryPropertyFlagBits::eDeviceLocal,
            vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
        if (!g_qwen_glim_fa_split_buf) {
            return false;
        }
    }

    const uint32_t n_tok    = static_cast<uint32_t>(q->ne[1]);
    const uint32_t kv_len   = static_cast<uint32_t>(k->ne[1]);
    const bool     use_fa8  = (n_tok >= 6u && g_qwen_gdn_pipes.glim_gqa16_fa_c8 != nullptr);
    const uint32_t tile_q   = use_fa8 ? 8u : 5u;
    const uint32_t n_ttiles = (n_tok + tile_q - 1u) / tile_q;
    const uint32_t max_sk   = std::max<uint32_t>(1u, 36u / n_ttiles);
    uint32_t split_k  = 1u;
    uint32_t split_kv = (kv_len + 15u) & ~15u;
    if (kv_len > 32u) {
        split_kv = std::max<uint32_t>(16u, ((kv_len + max_sk - 1u) / max_sk + 15u) & ~15u);
        split_k  = std::min<uint32_t>(max_sk, (kv_len + split_kv - 1u) / split_kv);
    }

    const vk_subbuffer b_q   = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, q,    true);
    const vk_subbuffer b_k   = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, k,    true);
    const vk_subbuffer b_v   = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, v,    true);
    const vk_subbuffer b_m   = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, mask, true);
    const vk_subbuffer b_dst = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, dst,  true);
    const vk_subbuffer b_sp  = { g_qwen_glim_fa_split_buf, 0u, g_qwen_glim_fa_split_buf->size };
    if (!b_q.buffer || !b_k.buffer || !b_v.buffer || !b_m.buffer || !b_dst.buffer ||
        b_k.size > ctx->device->properties.limits.maxStorageBufferRange ||
        b_v.size > ctx->device->properties.limits.maxStorageBufferRange) {
        return false;
    }

    QwenGlimGqa16FaPushConstants pc{
        0u,
        n_tok,
        kv_len,
        split_kv,
        split_k,
        (v->type == GGML_TYPE_Q8_0) ? 1u : 0u,
        q_mis / 4u,
        static_cast<uint32_t>(q->nb[1] / 4u),
        static_cast<uint32_t>(q->nb[2] / 4u),
        k_mis / 34u,
        static_cast<uint32_t>(k->nb[1] / 34u),
        static_cast<uint32_t>(k->nb[2] / 34u),
        v_mis / v_blk_sz,
        static_cast<uint32_t>(v->nb[1] / v_blk_sz),
        static_cast<uint32_t>(v->nb[2] / v_blk_sz),
        m_mis / 2u,
        static_cast<uint32_t>(mask->nb[1] / 2u),
        d_mis / 4u,
        static_cast<uint32_t>(dst->nb[1] / 4u),
        static_cast<uint32_t>(dst->nb[2] / 4u),
        scale,
    };

    auto & pipe = use_fa8 ? g_qwen_gdn_pipes.glim_gqa16_fa_c8 : g_qwen_gdn_pipes.glim_gqa16_fa;
    auto & merge_pipe = g_qwen_gdn_pipes.glim_gqa16_fa;
    _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(
        ctx, pipe, 1u);
    if (split_k > 1u) {
        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(
            ctx, merge_pipe, 1u);
    }

    ggml_vk_dispatch_pipeline(
        ctx, subctx, pipe,
        { b_q, b_k, b_v, b_m, b_sp, b_dst },
        pc, { split_k, 2u, n_ttiles });

    if (split_k > 1u) {
        vk::MemoryBarrier mb(vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eShaderRead);
        subctx->s->buffer->buf.pipelineBarrier(
            vk::PipelineStageFlagBits::eComputeShader,
            vk::PipelineStageFlagBits::eComputeShader,
            {}, { mb }, {}, {});
        pc.mode = 1u;
        ggml_vk_dispatch_pipeline(
            ctx, subctx, merge_pipe,
            { b_q, b_k, b_v, b_m, b_sp, b_dst },
            pc, { 2u, n_tok, 1u });
    }
    return true;
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_set_enable_gqa16_prefill_fa(bool enable) noexcept {
    g_qwen_glim_enable_gqa16_prefill_fa.store(enable, std::memory_order_relaxed);
}

static bool qwen_glim_try_dispatch_gqa16_prefill_fa(
    ggml_backend_vk_context * ctx,
    vk_context & subctx,
    const ggml_tensor * q,
    const ggml_tensor * k,
    const ggml_tensor * v,
    const ggml_tensor * mask,
    const ggml_tensor * sinks,
    ggml_tensor * dst)
{
    if (!g_qwen_glim_enable_gqa16_prefill_fa.load(std::memory_order_relaxed)) {
        return false;
    }
    if (!ctx || !ctx->device || ctx->device->subgroup_size != 64u ||
        !q || !k || !v || !mask || sinks != nullptr || !dst) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || mask->type != GGML_TYPE_F16 ||
        k->type != GGML_TYPE_Q8_0 || v->type != GGML_TYPE_Q4_0) {
        return false;
    }
    if (q->ne[0] != 128 || k->ne[0] != 128 || v->ne[0] != 128 || dst->ne[0] != 128 ||
        q->ne[1] < 32 || q->ne[1] > 2048 ||
        q->ne[2] != 32 || k->ne[2] != 2 || v->ne[2] != 2 ||
        q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 ||
        k->ne[1] < 64 || v->ne[1] != k->ne[1] ||
        mask->ne[0] < k->ne[1] || mask->ne[1] < q->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1 ||
        dst->ne[1] != 32 || dst->ne[2] != q->ne[1] || dst->ne[3] != 1) {
        return false;
    }
    if (q->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) || mask->nb[0] != 2u ||
        k->nb[0] != 34u || v->nb[0] != 18u) {
        return false;
    }
    float scale = 1.0f, max_bias = 0.0f, logit_softcap = 0.0f;
    std::memcpy(&scale,         reinterpret_cast<const float *>(dst->op_params) + 0, sizeof(float));
    std::memcpy(&max_bias,      reinterpret_cast<const float *>(dst->op_params) + 1, sizeof(float));
    std::memcpy(&logit_softcap, reinterpret_cast<const float *>(dst->op_params) + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    const uint32_t q_mis = get_misalign_bytes(ctx, q);
    const uint32_t k_mis = get_misalign_bytes(ctx, k);
    const uint32_t v_mis = get_misalign_bytes(ctx, v);
    const uint32_t m_mis = get_misalign_bytes(ctx, mask);
    const uint32_t d_mis = get_misalign_bytes(ctx, dst);
    if (((q_mis | d_mis) & 15u) != 0u || ((q->nb[1] | q->nb[2] | dst->nb[1] | dst->nb[2]) & 15u) != 0u ||
        ((m_mis | mask->nb[1]) & 1u) != 0u ||
        (k_mis % 34u) != 0u || (k->nb[1] % 34u) != 0u || (k->nb[2] % 34u) != 0u ||
        (v_mis % 18u) != 0u || (v->nb[1] % 18u) != 0u || (v->nb[2] % 18u) != 0u) {
        return false;
    }

    qwen_ensure_gdn_pipelines(ctx);
    if (!g_qwen_gdn_pipes.glim_gqa16_prefill_fa) {
        return false;
    }

    const vk_subbuffer b_q   = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, q,    true);
    const vk_subbuffer b_k   = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, k,    true);
    const vk_subbuffer b_v   = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, v,    true);
    const vk_subbuffer b_m   = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, mask, true);
    const vk_subbuffer b_dst = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, dst,  true);
    if (!b_q.buffer || !b_k.buffer || !b_v.buffer || !b_m.buffer || !b_dst.buffer ||
        b_k.size > ctx->device->properties.limits.maxStorageBufferRange ||
        b_v.size > ctx->device->properties.limits.maxStorageBufferRange) {
        return false;
    }

    const uint32_t n_tok      = static_cast<uint32_t>(q->ne[1]);
    const uint32_t kv_len     = static_cast<uint32_t>(k->ne[1]);
    const uint32_t n_qt_tiles = (n_tok + 3u) >> 2u;

    const QwenGlimGqa16PrefillFaPushConstants pc{
        n_tok,
        kv_len,
        q_mis / 4u,
        static_cast<uint32_t>(q->nb[1] / 4u),
        static_cast<uint32_t>(q->nb[2] / 4u),
        k_mis / 34u,
        static_cast<uint32_t>(k->nb[1] / 34u),
        static_cast<uint32_t>(k->nb[2] / 34u),
        v_mis / 18u,
        static_cast<uint32_t>(v->nb[1] / 18u),
        static_cast<uint32_t>(v->nb[2] / 18u),
        m_mis / 2u,
        static_cast<uint32_t>(mask->nb[1] / 2u),
        d_mis / 4u,
        static_cast<uint32_t>(dst->nb[1] / 4u),
        static_cast<uint32_t>(dst->nb[2] / 4u),
        scale,
    };

    auto & pipe = g_qwen_gdn_pipes.glim_gqa16_prefill_fa;
    _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(
        ctx, pipe, 1u);

    ggml_vk_dispatch_pipeline(
        ctx, subctx, pipe,
        { b_q, b_k, b_v, b_m, b_dst },
        pc, { n_qt_tiles, 2u, 1u });

    g_qwen_glim_plan1234_counts[0].fetch_add(1, std::memory_order_relaxed);
    return true;
}

namespace {
static std::atomic<bool>     g_qwen_glim_quest_q_armed{false};
static std::atomic<uint32_t> g_qwen_glim_quest_q_max_toks{32u};
static std::atomic<uint32_t> g_qwen_glim_quest_q_captured_toks{0u};
static std::atomic<uint32_t> g_qwen_glim_quest_q_layer_mask{0u};
static constexpr uint32_t    kQwenGlimQuestMaxLayers = 8u;
static constexpr uint32_t    kQwenGlimQuestMaxToks   = 64u;
static constexpr size_t      kQwenGlimQuestTokBytes  = 32ull * 128ull * sizeof(float); // 16,384 B
static constexpr size_t      kQwenGlimQuestLayerStride = size_t(kQwenGlimQuestMaxToks) * kQwenGlimQuestTokBytes; // 1 MiB
} // namespace

static void qwen_glim_eager_alloc_quest_q_buf(ggml_backend_vk_context * ctx) noexcept {
    if (!ctx || !ctx->device) return;
    constexpr size_t kTotalQuestBufBytes = size_t(kQwenGlimQuestMaxLayers) * kQwenGlimQuestLayerStride; // 8 MiB
    if (!g_qwen_glim_quest_q_buf || g_qwen_glim_quest_q_buf->size < kTotalQuestBufBytes) {
        try {
            if (g_qwen_glim_quest_q_buf) {
                ggml_vk_destroy_buffer(g_qwen_glim_quest_q_buf);
            }
            g_qwen_glim_quest_q_buf = ggml_vk_create_buffer_check(
                ctx->device,
                kTotalQuestBufBytes,
                vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
                vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
        } catch (...) {
            g_qwen_glim_quest_q_buf.reset();
        }
    }
}

static void qwen_glim_maybe_capture_quest_q(
    ggml_backend_vk_context * ctx,
    vk_context & subctx,
    const ggml_tensor * q,
    const ggml_tensor * k) noexcept
{
    if (!g_qwen_glim_quest_q_armed.load(std::memory_order_relaxed)) {
        return;
    }
    if (!ctx || !ctx->device || !subctx || !subctx->s || !subctx->s->buffer || !q || !k) {
        return;
    }
    if (q->type != GGML_TYPE_F32 || q->ne[0] != 128 || q->ne[2] != 32 || q->ne[1] < 1 || q->ne[3] != 1) {
        return;
    }
    const ggml_tensor * k_root = k->view_src ? k->view_src : k;
    if (!k_root || std::strncmp(k_root->name, "cache_k_l", 9) != 0) {
        return; // Ignore SWA layers ("cache_swa_k_l...")
    }
    const int il = std::atoi(k_root->name + 9);
    if (il < 0) return;
    const uint32_t g_slot = static_cast<uint32_t>(il) / 4u;
    if (g_slot >= kQwenGlimQuestMaxLayers) return;

    constexpr size_t kTotalQuestBufBytes = size_t(kQwenGlimQuestMaxLayers) * kQwenGlimQuestLayerStride; // 8 MiB
    if (!g_qwen_glim_quest_q_buf || g_qwen_glim_quest_q_buf->size < kTotalQuestBufBytes) {
        if (g_qwen_glim_quest_q_buf) {
            ggml_vk_destroy_buffer(g_qwen_glim_quest_q_buf);
        }
        g_qwen_glim_quest_q_buf = ggml_vk_create_buffer_check(
            ctx->device,
            kTotalQuestBufBytes,
            vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
        if (!g_qwen_glim_quest_q_buf || !g_qwen_glim_quest_q_buf->ptr) {
            return;
        }
    }

    const uint32_t n_tok   = static_cast<uint32_t>(q->ne[1]);
    const uint32_t req_max = std::max<uint32_t>(1u, std::min<uint32_t>(
        g_qwen_glim_quest_q_max_toks.load(std::memory_order_relaxed), kQwenGlimQuestMaxToks));
    const uint32_t take    = std::min<uint32_t>(n_tok, req_max);
    const uint32_t t_start = n_tok - take;

    const vk_subbuffer b_q = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, q, true);
    if (!b_q.buffer) return;
    const uint32_t q_mis = get_misalign_bytes(ctx, q);
    const size_t dst_base = size_t(g_slot) * kQwenGlimQuestLayerStride;

    vk::CommandBuffer & cmd = subctx->s->buffer->buf;
    vk::BufferMemoryBarrier b_pre(
        vk::AccessFlagBits::eShaderWrite,
        vk::AccessFlagBits::eTransferRead,
        VK_QUEUE_FAMILY_IGNORED,
        VK_QUEUE_FAMILY_IGNORED,
        b_q.buffer->buffer,
        0u,
        VK_WHOLE_SIZE);
    cmd.pipelineBarrier(
        vk::PipelineStageFlagBits::eComputeShader,
        vk::PipelineStageFlagBits::eTransfer,
        {}, {}, { b_pre }, {});

    if (q->nb[2] == 128ull * sizeof(float) && q->nb[1] == kQwenGlimQuestTokBytes) {
        const size_t src_off = b_q.offset + size_t(q_mis) + size_t(t_start) * kQwenGlimQuestTokBytes;
        const size_t copy_sz = size_t(take) * kQwenGlimQuestTokBytes;
        if (src_off + copy_sz > b_q.buffer->size || dst_base + copy_sz > g_qwen_glim_quest_q_buf->size) {
            return;
        }
        vk::BufferCopy bc(src_off, dst_base, copy_sz);
        cmd.copyBuffer(b_q.buffer->buffer, g_qwen_glim_quest_q_buf->buffer, { bc });
    } else {
        std::vector<vk::BufferCopy> regions;
        regions.reserve(size_t(take) * 32u);
        for (uint32_t ti = 0u; ti < take; ++ti) {
            for (uint32_t h = 0u; h < 32u; ++h) {
                const size_t s_off = b_q.offset + size_t(q_mis) +
                                     size_t(t_start + ti) * q->nb[1] + size_t(h) * q->nb[2];
                const size_t d_off = dst_base + size_t(ti) * kQwenGlimQuestTokBytes + size_t(h) * 128ull * sizeof(float);
                if (s_off + 512u <= b_q.buffer->size && d_off + 512u <= g_qwen_glim_quest_q_buf->size) {
                    regions.emplace_back(s_off, d_off, 512u);
                }
            }
        }
        if (regions.empty()) return;
        cmd.copyBuffer(b_q.buffer->buffer, g_qwen_glim_quest_q_buf->buffer, regions);
    }

    vk::BufferMemoryBarrier b_post(
        vk::AccessFlagBits::eTransferWrite,
        vk::AccessFlagBits::eHostRead,
        VK_QUEUE_FAMILY_IGNORED,
        VK_QUEUE_FAMILY_IGNORED,
        g_qwen_glim_quest_q_buf->buffer,
        dst_base,
        size_t(take) * kQwenGlimQuestTokBytes);
    cmd.pipelineBarrier(
        vk::PipelineStageFlagBits::eTransfer,
        vk::PipelineStageFlagBits::eHost,
        {}, {}, { b_post }, {});

    g_qwen_glim_quest_q_captured_toks.store(take, std::memory_order_release);
    g_qwen_glim_quest_q_layer_mask.fetch_or(1u << g_slot, std::memory_order_acq_rel);
}

extern "C" __attribute__((visibility("default"))) void qwen_glim_quest_q_arm(
    bool enable, uint32_t max_q_toks) noexcept
{
    if (enable) {
        const uint32_t clamped = std::max<uint32_t>(1u, std::min<uint32_t>(max_q_toks, kQwenGlimQuestMaxToks));
        g_qwen_glim_quest_q_max_toks.store(clamped, std::memory_order_relaxed);
        g_qwen_glim_quest_q_captured_toks.store(0u, std::memory_order_relaxed);
        g_qwen_glim_quest_q_layer_mask.store(0u, std::memory_order_relaxed);
    }
    g_qwen_glim_quest_q_armed.store(enable, std::memory_order_release);
}

extern "C" __attribute__((visibility("default"))) uint32_t qwen_glim_quest_q_read(
    float * dst_f32, uint32_t max_layers, uint32_t * out_n_layers) noexcept
{
    if (out_n_layers) *out_n_layers = 0u;
    if (!dst_f32 || max_layers == 0u || !g_qwen_glim_quest_q_buf || !g_qwen_glim_quest_q_buf->ptr) {
        return 0u;
    }
    const uint32_t take = g_qwen_glim_quest_q_captured_toks.load(std::memory_order_acquire);
    const uint32_t mask = g_qwen_glim_quest_q_layer_mask.load(std::memory_order_acquire);
    if (take == 0u || mask == 0u || take > kQwenGlimQuestMaxToks) {
        return 0u;
    }
    const uint8_t * base = static_cast<const uint8_t *>(g_qwen_glim_quest_q_buf->ptr);
    const size_t copy_bytes_per_layer = size_t(take) * kQwenGlimQuestTokBytes;
    uint32_t n_copied_layers = 0u;
    const uint32_t lim = std::min<uint32_t>(max_layers, kQwenGlimQuestMaxLayers);
    for (uint32_t l = 0u; l < lim; ++l) {
        if ((mask & (1u << l)) == 0u) break;
        std::memcpy(
            reinterpret_cast<uint8_t *>(dst_f32) + size_t(l) * copy_bytes_per_layer,
            base + size_t(l) * kQwenGlimQuestLayerStride,
            copy_bytes_per_layer);
        ++n_copied_layers;
    }
    if (out_n_layers) *out_n_layers = n_copied_layers;
    return (n_copied_layers > 0u) ? take : 0u;
}
#endif

void __wrap__Z18ggml_vk_flash_attnP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorS8_S8_S8_S8_PS6_(
    ggml_backend_vk_context * ctx, vk_context & subctx,
    const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v,
    const ggml_tensor * mask, const ggml_tensor * sinks, ggml_tensor * dst)
{
    qwen_relax_decode_submit_node_cap(ctx);
#if defined(GLIMMER15_NATIVE_TITLE)
    qwen_glim_maybe_capture_quest_q(ctx, subctx, q, k);
    constexpr int64_t kPrefillFaChunkQ = 128;
    ggml_tensor k_span_view{};
    ggml_tensor v_span_view{};
    ggml_tensor m_span_view{};
    if (ctx && q && k && v && mask && dst && qwen_kv_get_kq_mask_span &&
        q->ne[1] >= 64 && q->ne[3] == 1 &&
        k->ne[1] >= 128 && k->ne[1] == v->ne[1] && k->ne[3] == 1 && v->ne[3] == 1 &&
        k->view_offs == 0 && v->view_offs == 0 && mask->view_offs == 0 &&
        mask->type == GGML_TYPE_F16 && mask->nb[0] == sizeof(uint16_t) &&
        mask->ne[0] == k->ne[1] && mask->ne[1] == q->ne[1] && mask->ne[2] == 1 && mask->ne[3] == 1 &&
        k->nb[1] == k->nb[2] * static_cast<size_t>(k->ne[2]) &&
        v->nb[1] == v->nb[2] * static_cast<size_t>(v->ne[2]))
    {
        const ggml_tensor * k_root_span = k->view_src ? k->view_src : k;
        const bool is_swa_kv = (k_root_span != nullptr && std::strncmp(k_root_span->name, "cache_swa_", 10) == 0);
        const uint32_t tagged_orig_kv = static_cast<uint32_t>(k->ne[1]) | (is_swa_kv ? 0x80000000u : 0u);
        uint32_t span_c0 = 0u;
        uint32_t span_kv = 0u;
        if (qwen_kv_get_kq_mask_span(
                mask->data,
                tagged_orig_kv,
                static_cast<uint32_t>(q->ne[1]),
                &span_c0,
                &span_kv))
        {
            k_span_view           = *k;
            k_span_view.view_src  = k->view_src ? k->view_src : const_cast<ggml_tensor *>(k);
            k_span_view.ne[1]     = static_cast<int64_t>(span_kv);
            k_span_view.nb[3]     = static_cast<size_t>(span_kv) * k->nb[1];
            k_span_view.view_offs = static_cast<size_t>(span_c0) * k->nb[1];
            k_span_view.data      = static_cast<uint8_t *>(k->data) + k_span_view.view_offs;

            v_span_view           = *v;
            v_span_view.view_src  = v->view_src ? v->view_src : const_cast<ggml_tensor *>(v);
            v_span_view.ne[1]     = static_cast<int64_t>(span_kv);
            v_span_view.nb[3]     = static_cast<size_t>(span_kv) * v->nb[1];
            v_span_view.view_offs = static_cast<size_t>(span_c0) * v->nb[1];
            v_span_view.data      = static_cast<uint8_t *>(v->data) + v_span_view.view_offs;

            m_span_view           = *mask;
            m_span_view.view_src  = mask->view_src ? mask->view_src : const_cast<ggml_tensor *>(mask);
            m_span_view.ne[0]     = static_cast<int64_t>(span_kv);
            m_span_view.nb[1]     = static_cast<size_t>(span_kv) * sizeof(uint16_t);
            m_span_view.nb[2]     = static_cast<size_t>(q->ne[1]) * m_span_view.nb[1];
            m_span_view.nb[3]     = m_span_view.nb[2];

            if (qwen_glim_try_dispatch_gqa16_prefill_fa(
                    ctx, subctx, q, &k_span_view, &v_span_view, &m_span_view, sinks, dst)) {
                return;
            }
            if ((get_misalign_bytes(ctx, &k_span_view) |
                 get_misalign_bytes(ctx, &v_span_view) |
                 get_misalign_bytes(ctx, &m_span_view)) == 0u) {
                k    = &k_span_view;
                v    = &v_span_view;
                mask = &m_span_view;
            }
        }
    }
    if (qwen_glim_try_dispatch_gqa16_prefill_fa(ctx, subctx, q, k, v, mask, sinks, dst)) {
        return;
    }
#else
    constexpr int64_t kPrefillFaChunkQ = 32;
#endif
    if (ctx && q && k && v && mask && dst &&
        q->ne[1] > kPrefillFaChunkQ && q->ne[1] <= 2048 && q->ne[3] == 1 &&
        mask->ne[1] == q->ne[1] && mask->ne[2] == 1 && mask->ne[3] == 1 &&
        dst->ne[2] == q->ne[1] && dst->ne[3] == 1)
    {
        const int64_t n_q = q->ne[1];
        ggml_tensor q_view = *q;
        q_view.view_src = q->view_src ? q->view_src : const_cast<ggml_tensor *>(q);

        ggml_tensor m_view = *mask;
        m_view.view_src = mask->view_src ? mask->view_src : const_cast<ggml_tensor *>(mask);

        ggml_tensor d_view = *dst;
        d_view.view_src = dst->view_src ? dst->view_src : dst;

        for (int64_t off = 0; off < n_q; off += kPrefillFaChunkQ) {
            const int64_t chunk = std::min<int64_t>(kPrefillFaChunkQ, n_q - off);
            q_view.ne[1]     = chunk;
            q_view.view_offs = q->view_offs + static_cast<size_t>(off) * q->nb[1];
            q_view.data      = static_cast<uint8_t *>(q_view.view_src->data) + q_view.view_offs;

            m_view.ne[1]     = chunk;
            m_view.nb[2]     = static_cast<size_t>(chunk) * mask->nb[1];
            m_view.nb[3]     = m_view.nb[2];
            m_view.view_offs = mask->view_offs + static_cast<size_t>(off) * mask->nb[1];
            m_view.data      = static_cast<uint8_t *>(m_view.view_src->data) + m_view.view_offs;

            d_view.ne[2]     = chunk;
            d_view.nb[3]     = static_cast<size_t>(chunk) * dst->nb[2];
            d_view.view_offs = dst->view_offs + static_cast<size_t>(off) * dst->nb[2];
            d_view.data      = static_cast<uint8_t *>(d_view.view_src->data) + d_view.view_offs;

            __real__Z18ggml_vk_flash_attnP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorS8_S8_S8_S8_PS6_(
                ctx, subctx, &q_view, k, v, &m_view, sinks, &d_view);
            g_qwen_glim_plan1234_counts[0].fetch_add(1, std::memory_order_relaxed);
        }
        return;
    }
#if defined(GLIMMER15_NATIVE_TITLE)
    if (qwen_glim_try_dispatch_gqa16_fa(ctx, subctx, q, k, v, mask, sinks, dst)) {
        return;
    }
#endif
    __real__Z18ggml_vk_flash_attnP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEPK11ggml_tensorS8_S8_S8_S8_PS6_(
        ctx, subctx, q, k, v, mask, sinks, dst);
}

void __wrap__Z16ggml_vk_topk_moeP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEP11ggml_cgraphi(
    ggml_backend_vk_context * ctx, vk_context & subctx, ggml_cgraph * cgraph, int node_idx)
{
    qwen_relax_decode_submit_node_cap(ctx);
    if (ctx && cgraph && node_idx >= 0 &&
        node_idx + 7 < cgraph->n_nodes &&
        node_idx + ctx->num_additional_fused_ops < cgraph->n_nodes &&
        ctx->fused_topk_moe_mode == TOPK_MOE_EARLY_SOFTMAX_NORM &&
        qwen_app::routing_policy(qwen_app_route_mode()).cache_rank)
    {
        ggml_tensor * prob_node = cgraph->nodes[node_idx];
        ggml_tensor * clamp = cgraph->nodes[node_idx + 7];
        auto * owner = qwen_app::scheduler_slot_map_owner;
        if (prob_node && clamp && clamp->op == GGML_OP_CLAMP && owner && owner->backend() &&
            ctx == static_cast<ggml_backend_vk_context *>(owner->backend()->context) &&
            std::strncmp(prob_node->name, "ffn_moe_probs-", 14) == 0)
        {
            const float clamp_max = ggml_get_op_params_f32(clamp, 1);
            const char * p = prob_node->name + 14;
            unsigned il = 0;
            bool ok_il = (*p >= '0' && *p <= '9');
            while (ok_il && *p >= '0' && *p <= '9') {
                il = il * 10u + unsigned(*p - '0');
                ++p;
                if (il >= 64u) ok_il = false;
            }
            if (ok_il && *p == '\0' && std::isfinite(clamp_max) &&
                il < owner->layer_count() && owner->has_source(il)) {
                const ggml_tensor * slot_map = owner->device_map_tensor(il);
                ggml_tensor * logits = prob_node->src[0];
                ggml_tensor * weights = cgraph->nodes[node_idx + ctx->num_additional_fused_ops];
                ggml_tensor * ids = cgraph->nodes[node_idx + 3];
                if (slot_map && slot_map->buffer && logits && weights && ids &&
                    logits->type == GGML_TYPE_F32 &&
                    weights->type == GGML_TYPE_F32 &&
                    ids->type == GGML_TYPE_I32 &&
                    logits->ne[0] == static_cast<int64_t>(owner->expert_count()) &&
                    logits->ne[1] >= 1 && logits->ne[1] <= 4 &&
                    weights->ne[1] <= logits->ne[0])
                {
                    if (qwen_shadow_register_layer_router && il < 40u &&
                        logits->op == GGML_OP_MUL_MAT && logits->src[0] && logits->src[1] &&
                        logits->src[0]->type == GGML_TYPE_F32 && logits->src[1]->type == GGML_TYPE_F32 &&
                        logits->src[0]->ne[0] == 2048 && logits->src[0]->ne[1] == 256 &&
                        logits->src[1]->ne[0] == 2048) {
                        const vk_subbuffer w_sb   = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, logits->src[0], true);
                        const vk_subbuffer cur_sb = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, logits->src[1], true);
                        const size_t w_off   = w_sb.offset   + get_misalign_bytes(ctx, logits->src[0]);
                        const size_t cur_off = cur_sb.offset + get_misalign_bytes(ctx, logits->src[1]);
                        if (w_sb.buffer && w_sb.buffer->ptr &&
                            w_off + 256u * 2048u * sizeof(float) <= w_sb.buffer->size &&
                            cur_sb.buffer && cur_sb.buffer->ptr &&
                            cur_off + 2048u * sizeof(float) <= cur_sb.buffer->size) {
                            const unsigned n_cur_rows =
                                (logits->src[1]->nb[1] == 2048u * sizeof(float) &&
                                 cur_off + static_cast<size_t>(logits->ne[1]) * 2048u * sizeof(float) <= cur_sb.buffer->size)
                                    ? static_cast<unsigned>(logits->ne[1])
                                    : 1u;
                            qwen_shadow_register_layer_router(
                                il,
                                reinterpret_cast<const float *>(static_cast<const uint8_t *>(w_sb.buffer->ptr) + w_off),
                                reinterpret_cast<const float *>(static_cast<const uint8_t *>(cur_sb.buffer->ptr) + cur_off),
                                n_cur_rows);
                        }
                    }
                    const uint32_t idx = static_cast<uint32_t>(std::ceil(std::log2(float(prob_node->ne[0]))));
                    if (idx < num_topk_moe_pipelines) {
                        const bool use_push = prob_node->ne[0] != (1u << idx);
                        vk_pipeline & pipeline = ctx->device->pipeline_topk_moe[idx][use_push];
                        _Z37ggml_pipeline_request_descriptor_setsP23ggml_backend_vk_contextRNSt3__110shared_ptrI18vk_pipeline_structEEj(
                            ctx, pipeline, 1);

                        const vk_subbuffer logits_buf  = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, logits, false);
                        const vk_subbuffer slot_buf    = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, slot_map, true);
                        const vk_subbuffer weights_buf = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, weights, false);
                        const vk_subbuffer ids_buf     = _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, ids, false);
                        const uint32_t slot_off = static_cast<uint32_t>(get_misalign_bytes(ctx, slot_map) / sizeof(int32_t));

                        vk_op_topk_moe_push_constants pc{};
                        pc.n_rows         = static_cast<uint32_t>(logits->ne[1]);
                        pc.n_experts_push = static_cast<uint32_t>(logits->ne[0]);
                        pc.n_expert_used  = static_cast<uint32_t>(weights->ne[1]);
                        pc.clamp_min      = ggml_get_op_params_f32(clamp, 0);
                        pc.clamp_max      = clamp_max;
                        pc.gating_func    = 0u;
                        pc.has_bias       = 2u | (slot_off << 2);
                        pc.with_norm      = 1u;
                        if (ctx->fused_topk_moe_scale) {
                            pc.output_scale = ggml_get_op_params_f32(weights, 0);
                            pc.output_bias  = ggml_get_op_params_f32(weights, 1);
                        } else {
                            pc.output_scale = 1.0f;
                            pc.output_bias  = 0.0f;
                        }

                        ggml_vk_dispatch_pipeline(
                            ctx, subctx, pipeline,
                            { logits_buf, slot_buf, weights_buf, ids_buf },
                            pc,
                            { (pc.n_rows + 3u) / 4u, 1u, 1u });
                        qwen_record_topk_sel_trace(ctx, subctx, cgraph, node_idx, prob_node, ids_buf, ids, il);
                        g_qwen_gpu_cache_rank_dispatches.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        }
    }
    __real__Z16ggml_vk_topk_moeP23ggml_backend_vk_contextRNSt3__110shared_ptrI17vk_context_structEEP11ggml_cgraphi(
        ctx, subctx, cgraph, node_idx);
    if (g_qwen_spec_sel_trace_active && ctx && cgraph && node_idx >= 0 && node_idx + 3 < cgraph->n_nodes &&
        ctx->fused_topk_moe_mode == TOPK_MOE_EARLY_SOFTMAX_NORM) {
        ggml_tensor * prob_node = cgraph->nodes[node_idx];
        ggml_tensor * ids = cgraph->nodes[node_idx + 3];
        if (prob_node && ids && ids->type == GGML_TYPE_I32 &&
            std::strncmp(prob_node->name, "ffn_moe_probs-", 14) == 0) {
            const char * p = prob_node->name + 14;
            unsigned il = 0;
            bool ok_il = (*p >= '0' && *p <= '9');
            while (ok_il && *p >= '0' && *p <= '9') {
                il = il * 10u + unsigned(*p - '0');
                ++p;
                if (il >= kQwenSpecSelMaxLayers) ok_il = false;
            }
            if (ok_il && *p == '\0') {
                const vk_subbuffer ids_buf =
                    _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(ctx, ids, false);
                qwen_record_topk_sel_trace(ctx, subctx, cgraph, node_idx, prob_node, ids_buf, ids, il);
            }
        }
    }
}

// === Route ②: All-Hit Layer Continuous GPU Multi-Split Execution + Route ① Fast GPU Recurrent Snapshot ===
extern "C" __attribute__((weak)) bool qwen_completed_routes_is_active() noexcept;
extern "C" __attribute__((weak)) int32_t qwen_app_moe_slot_map_layer(const ggml_tensor * src) noexcept;
extern "C" __attribute__((weak)) bool qwen_app_moe_check_all_hit_readonly(
    int32_t il, const int32_t * ids_ptr, size_t n_ids) noexcept;
extern "C" __attribute__((weak)) bool qwen_app_moe_commit_all_hit_layer(
    ggml_backend_t backend, int32_t il, const ggml_tensor * src, ggml_tensor * dst,
    const int32_t * ids_ptr, size_t n_ids) noexcept;
extern "C" __attribute__((weak)) bool qwen_app_moe_refill_and_publish_layer(
    ggml_backend_t backend, int32_t il, const ggml_tensor * src, ggml_tensor * dst,
    const int32_t * ids_ptr, size_t n_ids) noexcept;
extern "C" __attribute__((weak)) uint64_t qwen_app_moe_total_misses() noexcept;

namespace {

struct QwenSchedSplitCompat {
    int backend_id;
    int i_start;
    int i_end;
    struct ggml_tensor ** inputs;
    int n_inputs;
    int inputs_capacity;
    struct ggml_cgraph graph;
};

struct QwenSchedCompat {
    bool is_reset;
    bool is_alloc;
    int n_backends;
    ggml_backend_t backends[16];
    ggml_backend_buffer_type_t bufts[16];
    ggml_gallocr_t galloc;
    struct ggml_hash_set hash_set;
    int * hv_tensor_backend_ids;
    struct ggml_tensor ** hv_tensor_copies;
    int * node_backend_ids;
    int * leaf_backend_ids;
    int * prev_node_backend_ids;
    int * prev_leaf_backend_ids;
    struct ggml_cgraph graph;
    struct QwenSchedSplitCompat * splits;
    int n_splits;
    int splits_capacity;
    int n_copies;
    int cur_copy;
    int next_copy;
    ggml_backend_event_t events[16][4];
    struct ggml_tensor ** graph_inputs;
    int n_graph_inputs;
    int graph_inputs_capacity;
    struct ggml_context * ctx;
    ggml_backend_sched_eval_callback callback_eval;
    void * callback_eval_user_data;
    ggml_backend_sched_copy_callback callback_copy;
    void * callback_copy_user_data;
    ggml_backend_sched_realloc_callback callback_realloc;
    void * callback_realloc_user_data;
    char * context_buffer;
    size_t context_buffer_size;
    bool op_offload;
    int debug;
    int graph_size;
    int prev_graph_size;
    int debug_realloc;
};

static_assert(offsetof(QwenSchedCompat, n_splits) == 0x1c0, "ggml_backend_sched n_splits offset mismatch");
static_assert(offsetof(QwenSchedCompat, callback_eval) == 0x3f0, "ggml_backend_sched callback_eval offset mismatch");
static_assert(offsetof(QwenSchedCompat, callback_copy) == 0x400, "ggml_backend_sched callback_copy offset mismatch");

static std::atomic<uint64_t> g_qwen_cont_windows_all_hit{0};
static std::atomic<uint64_t> g_qwen_cont_elided_syncs{0};
static std::atomic<uint64_t> g_qwen_cont_window_replays{0};
static std::atomic<uint64_t> g_qwen_cont_zero_replay_rescues{0};
static std::atomic<uint64_t> g_qwen_cont_ext_ckpt_reuses{0};
static std::atomic<uint64_t> g_qwen_cont_single_splits{0};
static std::atomic<uint32_t> g_qwen_cont_window_width{1};
static std::atomic<uint32_t> g_qwen_cont_clean_pass_streak{0};
static std::atomic<uint64_t> g_qwen_mtp_gpu_snapshots{0};
static std::atomic<uint64_t> g_qwen_mtp_gpu_restores{0};

static std::vector<QwenCkptSpan> g_qwen_mtp_saved_spans;

static inline const ggml_tensor * qwen_unwrap_view_root(const ggml_tensor * t) noexcept {
    while (t && t->view_src) t = t->view_src;
    return t;
}

static inline bool qwen_is_view_like_op(enum ggml_op op) noexcept {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

static void qwen_record_ckpt_copies(
    ggml_backend_vk_context * vk_ctx,
    const std::vector<QwenCkptSpan> & spans,
    bool to_checkpoint)
{
    if (spans.empty() || !vk_ctx || !g_qwen_spec_ckpt_buf) return;
    bool has_work = false;
    for (const auto & sp : spans) {
        if (!sp.buf || sp.size == 0u) continue;
        if (to_checkpoint && sp.ckpt_buf) continue;
        has_work = true;
        break;
    }
    if (!has_work) return;

    vk_context subctx = ggml_vk_get_compute_ctx(vk_ctx);
    vk::CommandBuffer & cmd = subctx->s->buffer->buf;

    vk::MemoryBarrier mb_pre(
        vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite | vk::AccessFlagBits::eHostWrite,
        vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite);
    cmd.pipelineBarrier(
        vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eTransfer | vk::PipelineStageFlagBits::eHost,
        vk::PipelineStageFlagBits::eTransfer,
        {},
        { mb_pre },
        {},
        {});

    for (const auto & sp : spans) {
        if (!sp.buf || sp.size == 0u) continue;
        if (to_checkpoint) {
            if (sp.ckpt_buf) continue; // Externally snapshotted in mem_storage[0]; zero duplicate save!
            vk::BufferCopy bc(sp.src_off, sp.ckpt_off, sp.size);
            cmd.copyBuffer(sp.buf->buffer, g_qwen_spec_ckpt_buf->buffer, { bc });
        } else {
            vk::Buffer src_vk = sp.ckpt_buf ? sp.ckpt_buf->buffer : g_qwen_spec_ckpt_buf->buffer;
            vk::BufferCopy bc(sp.ckpt_off, sp.src_off, sp.size);
            cmd.copyBuffer(src_vk, sp.buf->buffer, { bc });
        }
    }

    vk::MemoryBarrier mb_post(
        vk::AccessFlagBits::eTransferWrite,
        vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite |
        vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite);
    cmd.pipelineBarrier(
        vk::PipelineStageFlagBits::eTransfer,
        vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eTransfer,
        {},
        { mb_post },
        {},
        {});
}

struct QwenRawBufRange {
    vk_buffer_struct * raw_ptr;
    vk_buffer buf;
    size_t off;
    size_t end;
    int16_t state_split = -1;
    int32_t max_reader_node = -1;
};

static bool qwen_build_merged_ckpt_spans(
    std::vector<QwenRawBufRange> & raw_ranges,
    size_t ckpt_base_offset,
    size_t ckpt_capacity,
    std::vector<QwenCkptSpan> & out_spans,
    size_t * out_bytes_used = nullptr)
{
    out_spans.clear();
    if (out_bytes_used) *out_bytes_used = 0u;
    if (raw_ranges.empty()) return true;
    std::sort(raw_ranges.begin(), raw_ranges.end(), [](const QwenRawBufRange & a, const QwenRawBufRange & b) {
        if (a.state_split != b.state_split) return a.state_split < b.state_split;
        if (a.raw_ptr != b.raw_ptr) return a.raw_ptr < b.raw_ptr;
        if (a.off != b.off) return a.off < b.off;
        return a.end < b.end;
    });
    size_t cursor = 0u;
    QwenRawBufRange cur = raw_ranges[0];
    auto flush_cur = [&]() -> bool {
        const size_t sz = cur.end - cur.off;
        const size_t aligned_cursor = (cursor + 15u) & ~size_t(15u);
        if (aligned_cursor > ckpt_capacity || sz > ckpt_capacity - aligned_cursor) {
            return false;
        }
        out_spans.push_back({ cur.buf, nullptr, cur.off, ckpt_base_offset + aligned_cursor, sz, cur.state_split, cur.max_reader_node });
        cursor = aligned_cursor + sz;
        return true;
    };
    for (size_t i = 1; i < raw_ranges.size(); ++i) {
        const auto & nxt = raw_ranges[i];
        // Never merge across distinct state_split tags; for pre-window galloc_buf tensors (state_split < 0),
        // merge only genuinely overlapping views (nxt.off < cur.end) so distinct adjacent root tensors keep exact liveness.
        const bool can_merge =
            (nxt.state_split == cur.state_split) &&
            (nxt.raw_ptr == cur.raw_ptr) &&
            ((cur.state_split >= 0) ? (nxt.off <= cur.end) : (nxt.off < cur.end));
        if (can_merge) {
            if (nxt.end > cur.end) cur.end = nxt.end;
            if (nxt.max_reader_node > cur.max_reader_node) cur.max_reader_node = nxt.max_reader_node;
        } else {
            if (!flush_cur()) return false;
            cur = nxt;
        }
    }
    if (!flush_cur()) return false;
    if (out_bytes_used) *out_bytes_used = (cursor + 15u) & ~size_t(15u);
    return true;
}

struct QwenSpecTraceScope {
    bool prev_;
    explicit QwenSpecTraceScope(bool en) noexcept : prev_(g_qwen_spec_sel_trace_active) {
        g_qwen_spec_sel_trace_active = en;
        if (en) {
            qwen_clear_traced_layers();
            qwen_clear_bndry_captures();
        }
    }
    ~QwenSpecTraceScope() {
        qwen_clear_bndry_captures();
        g_qwen_spec_sel_trace_active = prev_;
    }
};

struct QwenSchedSplitsRestoreGuard {
    QwenSchedCompat * sc_;
    QwenSchedSplitCompat * orig_splits_;
    int orig_n_splits_;
    explicit QwenSchedSplitsRestoreGuard(QwenSchedCompat * sc) noexcept
        : sc_(sc), orig_splits_(sc->splits), orig_n_splits_(sc->n_splits) {}
    ~QwenSchedSplitsRestoreGuard() {
        sc_->splits = orig_splits_;
        sc_->n_splits = orig_n_splits_;
    }
};

} // namespace

extern "C" __attribute__((visibility("default"))) void qwen_vk_init_continuous_decode_buffers(bool enable_mtp_slice) noexcept {
    auto * owner = qwen_app::scheduler_slot_map_owner;
    if (!owner || !owner->backend()) return;
    auto * vk_ctx = static_cast<ggml_backend_vk_context *>(owner->backend()->context);
    if (!vk_ctx || !vk_ctx->device) return;
    std::lock_guard<std::mutex> lk(g_qwen_spec_buf_mtx);
    try {
        ggml_backend_synchronize(owner->backend());
        if (vk_ctx->prealloc_size_add_rms_partials < 16384u) {
            vk_ctx->prealloc_size_add_rms_partials = 16384u;
        }
        if (!g_qwen_spec_sel_buf || g_qwen_spec_sel_buf->size < kQwenSpecSelTotalBufBytes) {
            if (g_qwen_spec_sel_buf) {
                ggml_vk_destroy_buffer(g_qwen_spec_sel_buf);
            }
            g_qwen_spec_sel_buf = ggml_vk_create_buffer_check(
                vk_ctx->device,
                kQwenSpecSelTotalBufBytes,
                vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent | vk::MemoryPropertyFlagBits::eHostCached,
                vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
            if (g_qwen_spec_sel_buf && g_qwen_spec_sel_buf->ptr) {
                std::memset(g_qwen_spec_sel_buf->ptr, 0xff, kQwenSpecSelBufBytes);
                std::memset(
                    static_cast<uint8_t *>(g_qwen_spec_sel_buf->ptr) + kQwenMtpVocabIdsOffset,
                    0,
                    kQwenSpecSelTotalBufBytes - kQwenSpecSelBufBytes);
            }
            g_qwen_mtp_base_vocab_count.store(0u, std::memory_order_release);
            g_qwen_mtp_active_vocab_count.store(0u, std::memory_order_release);
        }
        const size_t want_ckpt = kQwenSpecWindowCkptBytes + (enable_mtp_slice ? kQwenMtpRecrCkptBytes : 0u);
        if (!g_qwen_spec_ckpt_buf || g_qwen_spec_ckpt_buf->size < want_ckpt) {
            if (g_qwen_spec_ckpt_buf) {
                ggml_vk_destroy_buffer(g_qwen_spec_ckpt_buf);
            }
            g_qwen_spec_ckpt_buf = ggml_vk_create_buffer_device(vk_ctx->device, want_ckpt);
        }
    } catch (...) {
        // Non-fatal: falls back to single-split execution if Direct-RAM cannot admit checkpoint buffer.
    }
}

extern "C" __attribute__((visibility("default"))) void qwen_vk_continuous_decode_stats(uint64_t * out5) noexcept {
    if (!out5) return;
    out5[0] = g_qwen_cont_windows_all_hit.load(std::memory_order_relaxed);
    out5[1] = g_qwen_cont_elided_syncs.load(std::memory_order_relaxed);
    out5[2] = g_qwen_cont_window_replays.load(std::memory_order_relaxed);
    out5[3] = g_qwen_cont_single_splits.load(std::memory_order_relaxed);
    out5[4] = g_qwen_cont_window_width.load(std::memory_order_relaxed);
}

extern "C" __attribute__((visibility("default"))) uint32_t qwen_vk_continuous_window_width() noexcept {
    return g_qwen_cont_window_width.load(std::memory_order_relaxed);
}

extern "C" __attribute__((visibility("default"))) uint64_t qwen_vk_continuous_zero_replay_count() noexcept {
    return g_qwen_cont_zero_replay_rescues.load(std::memory_order_relaxed);
}

extern "C" __attribute__((visibility("default"))) uint64_t qwen_vk_continuous_ext_ckpt_reuse_count() noexcept {
    return g_qwen_cont_ext_ckpt_reuses.load(std::memory_order_relaxed);
}

extern "C" __attribute__((visibility("default"))) void qwen_vk_set_ext_recurrent_ckpt_active(bool active) noexcept {
    g_qwen_ext_recr_active.store(active, std::memory_order_release);
}

extern "C" __attribute__((visibility("default"))) void qwen_vk_publish_ext_recurrent_ckpt(
    ggml_tensor * const * org, ggml_tensor * const * cpy, size_t count) noexcept
{
    try {
        auto * owner = qwen_app::scheduler_slot_map_owner;
        if (!owner || !owner->backend() || !org || !cpy || count == 0u) return;
        ggml_backend_t vk_backend = owner->backend();
        auto * vk_ctx = static_cast<ggml_backend_vk_context *>(vk_backend->context);
        if (!vk_ctx) return;
        ggml_backend_buffer_type_t vk_buft = ggml_backend_get_default_buffer_type(vk_backend);

        std::vector<QwenExtRecrEntry> fresh;
        fresh.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const ggml_tensor * to = org[i];
            const ggml_tensor * tc = cpy[i];
            if (!to || !tc || !ggml_is_contiguous(to) || !ggml_is_contiguous(tc)) continue;
            const ggml_tensor * ro = qwen_unwrap_view_root(to);
            const ggml_tensor * rc = qwen_unwrap_view_root(tc);
            if (!ro || !rc || !ro->buffer || !rc->buffer ||
                ggml_backend_buffer_get_type(ro->buffer) != vk_buft ||
                ggml_backend_buffer_get_type(rc->buffer) != vk_buft) {
                continue;
            }
            const size_t nb = ggml_nbytes(to);
            if (nb == 0u || ggml_nbytes(tc) != nb) continue;
            const vk_subbuffer sbo =
                _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(vk_ctx, to, true);
            const vk_subbuffer sbc =
                _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(vk_ctx, tc, true);
            const size_t off_o = sbo.offset + get_misalign_bytes(vk_ctx, to);
            const size_t off_c = sbc.offset + get_misalign_bytes(vk_ctx, tc);
            if (!sbo.buffer || !sbc.buffer || off_o + nb > sbo.buffer->size || off_c + nb > sbc.buffer->size) {
                continue;
            }
            fresh.push_back({ sbo.buffer.get(), sbc.buffer, off_o, off_c, nb });
        }
        std::lock_guard<std::mutex> lk(g_qwen_ext_recr_mtx);
        g_qwen_ext_recr_entries = std::move(fresh);
    } catch (...) {
        std::lock_guard<std::mutex> lk(g_qwen_ext_recr_mtx);
        g_qwen_ext_recr_entries.clear();
    }
}

extern "C" __attribute__((visibility("default"))) bool qwen_vk_mtp_snapshot_tensors(
    const ggml_tensor * const * tensors, size_t n_tensors) noexcept
{
    try {
        auto * owner = qwen_app::scheduler_slot_map_owner;
        if (!owner || !owner->backend() || !tensors || n_tensors == 0u || !g_qwen_spec_ckpt_buf) return false;
        if (g_qwen_spec_ckpt_buf->size < kQwenMtpRecrCkptOffset + kQwenMtpRecrCkptBytes) return false;
        ggml_backend_t vk_backend = owner->backend();
        auto * vk_ctx = static_cast<ggml_backend_vk_context *>(vk_backend->context);
        if (!vk_ctx) return false;
        ggml_backend_buffer_type_t vk_buft = ggml_backend_get_default_buffer_type(vk_backend);

        std::vector<QwenRawBufRange> ranges;
        ranges.reserve(n_tensors);
        for (size_t i = 0; i < n_tensors; ++i) {
            const ggml_tensor * t = tensors[i];
            const ggml_tensor * r = qwen_unwrap_view_root(t);
            if (!t || !r || !r->buffer || ggml_backend_buffer_get_type(r->buffer) != vk_buft) return false;
            const size_t nb = ggml_nbytes(t);
            if (nb == 0u) continue;
            const vk_subbuffer sb =
                _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(vk_ctx, t, true);
            if (!sb.buffer || sb.offset + nb > sb.buffer->size) return false;
            ranges.push_back({ sb.buffer.get(), sb.buffer, sb.offset, sb.offset + nb });
        }
        if (!qwen_build_merged_ckpt_spans(ranges, kQwenMtpRecrCkptOffset, kQwenMtpRecrCkptBytes, g_qwen_mtp_saved_spans)) {
            g_qwen_mtp_saved_spans.clear();
            return false;
        }
        qwen_record_ckpt_copies(vk_ctx, g_qwen_mtp_saved_spans, /*to_checkpoint=*/true);
        ggml_backend_synchronize(vk_backend);
        g_qwen_mtp_gpu_snapshots.fetch_add(1, std::memory_order_relaxed);
        return true;
    } catch (...) {
        g_qwen_mtp_saved_spans.clear();
        return false;
    }
}

extern "C" __attribute__((visibility("default"))) bool qwen_vk_mtp_restore_tensors() noexcept {
    try {
        auto * owner = qwen_app::scheduler_slot_map_owner;
        if (!owner || !owner->backend() || g_qwen_mtp_saved_spans.empty() || !g_qwen_spec_ckpt_buf) return false;
        ggml_backend_t vk_backend = owner->backend();
        auto * vk_ctx = static_cast<ggml_backend_vk_context *>(vk_backend->context);
        if (!vk_ctx) return false;
        qwen_record_ckpt_copies(vk_ctx, g_qwen_mtp_saved_spans, /*to_checkpoint=*/false);
        ggml_backend_synchronize(vk_backend);
        g_qwen_mtp_gpu_restores.fetch_add(1, std::memory_order_relaxed);
        return true;
    } catch (...) {
        return false;
    }
}

static ggml_backend_vk_context * qwen_sched_find_vk_ctx(
    ggml_backend_sched_t sched, ggml_backend_t * out_backend) noexcept
{
    if (out_backend) *out_backend = nullptr;
    if (!sched) return nullptr;
    const auto * sc = reinterpret_cast<const QwenSchedCompat *>(sched);
    for (int b = 0; b < sc->n_backends; ++b) {
        ggml_backend_t be = sc->backends[b];
        if (!be) continue;
        const char * nm = ggml_backend_name(be);
        if (nm && std::strncmp(nm, "Vulkan", 6) == 0 && be->context) {
            if (out_backend) *out_backend = be;
            return static_cast<ggml_backend_vk_context *>(be->context);
        }
    }
    return nullptr;
}

static bool qwen_sched_uses_backend(ggml_backend_sched_t sched, ggml_backend_t target) noexcept {
    if (!sched || !target) return false;
    const auto * sc = reinterpret_cast<const QwenSchedCompat *>(sched);
    for (int b = 0; b < sc->n_backends; ++b) {
        if (sc->backends[b] == target) return true;
    }
    return false;
}

static bool qwen_try_run_continuous_decode_sched(
    ggml_backend_sched_t sched,
    struct ggml_cgraph * graph,
    ggml_backend_t vk_backend,
    ggml_backend_vk_context * vk_ctx,
    enum ggml_status * out_status);

static std::array<std::atomic<uint8_t>, kQwenSpecSelMaxLayers> g_qwen_layer_miss_cooldown{};

extern "C" __attribute__((visibility("default"))) void qwen_vk_note_decode_layer_miss(
    unsigned il, unsigned n_misses) noexcept
{
    if (il >= kQwenSpecSelMaxLayers) return;
    auto & slot = g_qwen_layer_miss_cooldown[il];
    if (n_misses > 0u) {
        const uint8_t cd = (n_misses >= 2u) ? 5u : 3u;
        slot.store(cd, std::memory_order_relaxed);
    } else {
        uint8_t cur = slot.load(std::memory_order_relaxed);
        if (cur > 0u) {
            slot.store(static_cast<uint8_t>(cur - 1u), std::memory_order_relaxed);
        }
    }
}

static inline void qwen_count_clean_decode_layers(
    uint32_t * out_clean_layers, uint32_t * out_clean_pairs) noexcept
{
    uint32_t clean = 0u;
    uint32_t pairs = 0u;
    bool prev_clean = false;
    for (unsigned il = 0u; il < 40u; ++il) {
        const bool is_c = (g_qwen_layer_miss_cooldown[il].load(std::memory_order_relaxed) == 0u);
        if (is_c) {
            ++clean;
            if (prev_clean) ++pairs;
        }
        prev_clean = is_c;
    }
    if (out_clean_layers) *out_clean_layers = clean;
    if (out_clean_pairs) *out_clean_pairs = pairs;
}

static bool qwen_try_run_continuous_decode_sched(
    ggml_backend_sched_t sched,
    struct ggml_cgraph * graph,
    ggml_backend_t vk_backend,
    ggml_backend_vk_context * vk_ctx,
    enum ggml_status * out_status)
{
    if (!sched || !graph || !vk_backend || !vk_ctx || !out_status) return false;
    if (!g_qwen_spec_sel_buf || !g_qwen_spec_sel_buf->ptr || !g_qwen_spec_ckpt_buf) return false;
    if (!qwen_app_moe_slot_map_layer || !qwen_app_moe_check_all_hit_readonly ||
        !qwen_app_moe_commit_all_hit_layer || !qwen_app_moe_refill_and_publish_layer) {
        return false;
    }
    if (qwen_completed_routes_is_active && qwen_completed_routes_is_active()) return false;

    uint32_t win_w = g_qwen_cont_window_width.load(std::memory_order_relaxed);
    if (win_w < 1u) win_w = 1u;
    if (win_w > 40u) win_w = 40u;

    // Fast zero-overhead hysteresis during cold / cache-warming passes:
    // step straight to 16 on a 0-miss pass, 8 on 1..2 misses, or engage 6-layer per-layer-cooldown
    // adaptive sub-windows whenever >= 14 layers and >= 4 adjacent layer pairs have 0 miss cooldown!
    if (win_w <= 1u && qwen_app_moe_total_misses) {
        const uint64_t misses_before = qwen_app_moe_total_misses();
        const enum ggml_status st = __real_ggml_backend_sched_graph_compute_async(sched, graph);
        if (st == GGML_STATUS_SUCCESS) {
            const uint64_t misses_after = qwen_app_moe_total_misses();
            const uint64_t pass_misses = (misses_after >= misses_before) ? (misses_after - misses_before) : 0u;
            uint32_t clean_layers = 0u, clean_pairs = 0u;
            qwen_count_clean_decode_layers(&clean_layers, &clean_pairs);
            if (pass_misses == 0u) {
                g_qwen_cont_clean_pass_streak.fetch_add(1u, std::memory_order_relaxed);
                g_qwen_cont_window_width.store(16u, std::memory_order_relaxed);
            } else if (pass_misses <= 2u) {
                g_qwen_cont_clean_pass_streak.store(0u, std::memory_order_relaxed);
                g_qwen_cont_window_width.store(8u, std::memory_order_relaxed);
            } else if (pass_misses <= 28u && clean_layers >= 18u && clean_pairs >= 6u) {
                g_qwen_cont_clean_pass_streak.store(0u, std::memory_order_relaxed);
                g_qwen_cont_window_width.store(5u, std::memory_order_relaxed);
            } else {
                g_qwen_cont_clean_pass_streak.store(0u, std::memory_order_relaxed);
            }
        }
        *out_status = st;
        return true;
    }

    const uint64_t total_misses_before = qwen_app_moe_total_misses ? qwen_app_moe_total_misses() : 0ull;

    auto * sc = reinterpret_cast<QwenSchedCompat *>(sched);
    if (sc->callback_eval != nullptr || sc->n_copies != 1) return false;

    if (!sc->is_reset && !sc->is_alloc) {
        ggml_backend_sched_reset(sched);
    }
    if (!sc->is_alloc) {
        if (!ggml_backend_sched_alloc_graph(sched, graph)) {
            *out_status = GGML_STATUS_ALLOC_FAILED;
            return true;
        }
    }

    const int n_splits = sc->n_splits;
    if (n_splits < 4 || n_splits > 64) return false;

    int vk_backend_id = -1;
    for (int b = 0; b < sc->n_backends; ++b) {
        if (sc->backends[b] == vk_backend) {
            vk_backend_id = b;
            break;
        }
    }
    if (vk_backend_id < 0) return false;

    auto * owner = qwen_app::scheduler_slot_map_owner;
    if (!owner) return false;

    struct SplitMeta {
        bool eligible = false;
        int32_t il = -1;
        const ggml_tensor * slot_src = nullptr;
        ggml_tensor * slot_dst = nullptr;
        size_t n_ids = 0;
    };
    std::array<SplitMeta, 64> meta{};
    int eligible_count = 0;

    for (int s = 1; s < n_splits; ++s) {
        QwenSchedSplitCompat & sp = sc->splits[s];
        if (sp.backend_id != vk_backend_id || sp.n_inputs != 1 || sp.i_start != sc->splits[s - 1].i_end) {
            continue;
        }
        const ggml_tensor * slot_src = sp.inputs[0];
        const int32_t il = qwen_app_moe_slot_map_layer(slot_src);
        if (il < 0 || il >= int32_t(kQwenSpecSelMaxLayers) || !owner->is_layer_valid(static_cast<size_t>(il))) {
            continue;
        }
        const ggml_tensor * dev_map = owner->device_map_tensor(static_cast<size_t>(il));
        if (!dev_map || !dev_map->data) continue;

        ggml_tensor * slot_dst = nullptr;
        size_t n_ids = 0;
        for (int j = 0; j < sp.graph.n_nodes; ++j) {
            ggml_tensor * node = sp.graph.nodes[j];
            if (node && node->op == GGML_OP_GET_ROWS && node->src[0] && node->src[0]->data == dev_map->data &&
                node->src[1] && ggml_is_contiguous(node->src[1])) {
                slot_dst = node->src[0];
                n_ids = static_cast<size_t>(ggml_nelements(node->src[1]));
                break;
            }
        }
        if (!slot_dst || n_ids == 0u || n_ids * sizeof(int32_t) > kQwenSpecSelStrideBytes) {
            continue;
        }
        meta[static_cast<size_t>(s)] = { true, il, slot_src, slot_dst, n_ids };
        ++eligible_count;
    }
    if (eligible_count < 2) return false;

    size_t max_n_ids = 0u;
    for (int s_i = 1; s_i < n_splits; ++s_i) {
        if (meta[static_cast<size_t>(s_i)].eligible && meta[static_cast<size_t>(s_i)].n_ids > max_n_ids) {
            max_n_ids = meta[static_cast<size_t>(s_i)].n_ids;
        }
    }
    // Width-3 / Width-4 (24..32 routed expert lookups/layer) already amortizes 3..4 tokens per Trunk pass:
    // require genuinely high layer stability (>= 28 clean layers, >= 10 clean pairs) and cap sub-windows to 4
    // so speculative window rollbacks never erode MTP2/MTP3 Width-4 gains!
    if (max_n_ids >= 24u && win_w < 10u) {
        uint32_t cl_w = 0u, cp_w = 0u;
        qwen_count_clean_decode_layers(&cl_w, &cp_w);
        if (cl_w < 34u || cp_w < 14u) {
            *out_status = __real_ggml_backend_sched_graph_compute_async(sched, graph);
            return true;
        }
        if (win_w > 4u) win_w = 4u;
    }

    ggml_backend_buffer_type_t vk_buft = ggml_backend_get_default_buffer_type(vk_backend);
    ggml_backend_buffer_t galloc_buf = nullptr;
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * n = graph->nodes[i];
        if (n && !n->view_src && n->buffer && !qwen_is_view_like_op(n->op) && n->op != GGML_OP_NONE &&
            (n->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            ggml_backend_buffer_get_type(n->buffer) == vk_buft &&
            ggml_backend_buffer_get_usage(n->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            galloc_buf = n->buffer;
            break;
        }
    }
    if (!galloc_buf) return false;

    // Precompute galloc_buf write/read liveness intervals in O(N) for sub-50us pre-window + boundary span collection.
    struct GallocRootLiveness {
        int first_write = -1;
        int max_reader  = -1;
        std::vector<int> write_nodes;
    };
    std::unordered_map<const ggml_tensor *, GallocRootLiveness> galloc_live;
    galloc_live.reserve(static_cast<size_t>(graph->n_nodes) * 2u);
    auto note_galloc_write = [&](const ggml_tensor * t, int idx) {
        const ggml_tensor * r = qwen_unwrap_view_root(t);
        if (!r || r->buffer != galloc_buf) return;
        auto & lv = galloc_live[r];
        if (lv.first_write < 0) lv.first_write = idx;
        if (lv.write_nodes.empty() || lv.write_nodes.back() != idx) {
            lv.write_nodes.push_back(idx);
        }
    };
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * n = graph->nodes[i];
        if (!n) continue;
        if (!qwen_is_view_like_op(n->op) && n->op != GGML_OP_NONE) {
            note_galloc_write(n, i);
            if (n->op == GGML_OP_CPY && n->src[1]) {
                note_galloc_write(n->src[1], i);
            }
        }
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            const ggml_tensor * src = n->src[k];
            if (!src) continue;
            const ggml_tensor * r = qwen_unwrap_view_root(src);
            if (!r || r->buffer != galloc_buf) continue;
            auto & lv = galloc_live[r];
            if (i > lv.max_reader) lv.max_reader = i;
        }
    }

    QwenSpecTraceScope trace_scope(true);
    QwenSchedSplitsRestoreGuard splits_guard(sc);
    QwenSchedSplitCompat * const orig_splits = splits_guard.orig_splits_;

    auto run_single_split_slice = [&](int start_s, int count_s) -> enum ggml_status {
        if (start_s > 0) {
            ggml_backend_synchronize(vk_backend);
        }
        sc->splits = orig_splits + start_s;
        sc->n_splits = count_s;
        vk_ctx->last_total_flops = 0;
        return __real_ggml_backend_sched_graph_compute_async(sched, graph);
    };

    auto reset_desc_if_high = [&]() noexcept {
        if (vk_ctx->descriptor_set_idx > 2800u && vk_ctx->descriptor_set_idx < kQwenPrefillDescBase) {
            vk_ctx->descriptor_set_idx = 0u;
            vk_ctx->pipeline_descriptor_set_requirements = 0u;
        }
    };

    uint32_t misses_this_pass = 0u;

    std::vector<QwenExtRecrEntry> local_ext_entries;
    if (g_qwen_ext_recr_active.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(g_qwen_ext_recr_mtx);
        local_ext_entries = g_qwen_ext_recr_entries;
    }

    struct PriorMutatedRange {
        vk_buffer_struct * raw_ptr;
        size_t off;
        size_t end;
    };
    std::vector<PriorMutatedRange> prior_mutated;
    std::vector<QwenCkptSpan> ext_ckpt_spans;
    std::vector<QwenRawBufRange> raw_ranges;
    std::vector<QwenCkptSpan> ckpt_spans;
    prior_mutated.reserve(64);
    ext_ckpt_spans.reserve(64);
    raw_ranges.reserve(96);
    ckpt_spans.reserve(96);

    auto is_split_subwin_clean = [&](int idx) noexcept -> bool {
        if (idx < 0 || idx >= n_splits) return false;
        const auto & m = meta[static_cast<size_t>(idx)];
        if (!m.eligible || m.il < 0 || m.il >= int32_t(kQwenSpecSelMaxLayers)) return false;
        return g_qwen_layer_miss_cooldown[static_cast<size_t>(m.il)].load(std::memory_order_relaxed) == 0u;
    };
    auto has_clean_pair_at = [&](int idx) noexcept -> bool {
        return (idx + 1 < n_splits) && is_split_subwin_clean(idx) && is_split_subwin_clean(idx + 1);
    };

    int s = 0;
    uint32_t cur_win_cap = win_w;
    bool reset_cap_for_s = true;
    while (s < n_splits) {
        if (reset_cap_for_s) {
            cur_win_cap = win_w;
            reset_cap_for_s = false;
        }
        if (!has_clean_pair_at(s) || cur_win_cap <= 1u) {
            int run_end = s;
            if (win_w <= 1u) {
                run_end = n_splits - 1;
            } else if (cur_win_cap <= 1u) {
                run_end = s;
            } else {
                while (run_end + 1 < n_splits && !has_clean_pair_at(run_end + 1)) {
                    ++run_end;
                }
            }
            const int cnt = run_end - s + 1;
            const enum ggml_status st = run_single_split_slice(s, cnt);
            if (st != GGML_STATUS_SUCCESS) {
                *out_status = st;
                return true;
            }
            for (int k = s; k <= run_end; ++k) {
                if (meta[static_cast<size_t>(k)].eligible) {
                    g_qwen_cont_single_splits.fetch_add(1, std::memory_order_relaxed);
                }
            }
            s = run_end + 1;
            reset_cap_for_s = true;
            continue;
        }

        int s_end = s;
        while (s_end + 1 < n_splits &&
               is_split_subwin_clean(s_end + 1) &&
               uint32_t(s_end + 1 - s + 1) <= cur_win_cap) {
            ++s_end;
        }
        if (s_end == s) {
            const enum ggml_status st = run_single_split_slice(s, 1);
            if (st != GGML_STATUS_SUCCESS) {
                *out_status = st;
                return true;
            }
            g_qwen_cont_single_splits.fetch_add(1, std::memory_order_relaxed);
            ++s;
            reset_cap_for_s = true;
            continue;
        }

        // Collect pre-window GPU checkpoint spans into [0 .. kQwenSpecPreWinCkptBytes):
        // 1) All live-in galloc_buf tensors read in [i_win_start .. graph->n_nodes) not freshly produced before first read,
        //    tagged with state_split = -1 and max_reader_node.
        // 2) All recurrent/conv state slices mutated in-place inside [i_win_start .. i_win_end),
        //    tagged with state_split = k (the split index that mutates them).
        const int i_win_start = orig_splits[s].i_start;
        const int i_win_end   = orig_splits[s_end].i_end;
        raw_ranges.clear();
        ext_ckpt_spans.clear();
        prior_mutated.clear();
        bool spans_ok = true;
        std::unordered_map<const ggml_tensor *, int32_t> live_in_max_reader;
        live_in_max_reader.reserve(64u);

        if (!local_ext_entries.empty() && i_win_start > 0) {
            auto note_prior_mut = [&](const ggml_tensor * t) {
                if (!t || !ggml_is_contiguous(t)) return;
                const ggml_tensor * r = qwen_unwrap_view_root(t);
                if (!r || !r->buffer || ggml_backend_buffer_get_type(r->buffer) != vk_buft) return;
                const size_t nb = ggml_nbytes(t);
                if (nb == 0u) return;
                const vk_subbuffer sb =
                    _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(vk_ctx, t, true);
                const size_t exact_off = sb.offset + get_misalign_bytes(vk_ctx, t);
                if (sb.buffer && exact_off + nb <= sb.buffer->size) {
                    prior_mutated.push_back({ sb.buffer.get(), exact_off, exact_off + nb });
                }
            };
            for (int idx = 0; idx < i_win_start; ++idx) {
                const ggml_tensor * node = graph->nodes[idx];
                if (!node) continue;
                if (std::strncmp(node->name, "qwen_gdn_cs1_", 13) == 0 && node->src[3]) {
                    note_prior_mut(node->src[3]);
                } else if (std::strncmp(node->name, "qwen_gdn_ip_", 12) == 0 && node->src[6]) {
                    note_prior_mut(node->src[6]);
                } else if (node->op == GGML_OP_CPY && node->src[1]) {
                    const ggml_tensor * dst_r = qwen_unwrap_view_root(node->src[1]);
                    if (dst_r && dst_r->buffer && dst_r->buffer != galloc_buf &&
                        ggml_backend_buffer_get_type(dst_r->buffer) == vk_buft &&
                        ggml_backend_buffer_get_usage(dst_r->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                        note_prior_mut(node->src[1]);
                    }
                }
            }
        }

        auto add_tensor_span = [&](const ggml_tensor * t, int16_t state_split_tag, int32_t max_reader_tag) {
            if (!t || !spans_ok) return;
            if (!ggml_is_contiguous(t)) {
                spans_ok = false;
                return;
            }
            const ggml_tensor * r = qwen_unwrap_view_root(t);
            if (!r || !r->buffer || ggml_backend_buffer_get_type(r->buffer) != vk_buft) return;
            const size_t nb = ggml_nbytes(t);
            if (nb == 0u) return;
            const vk_subbuffer sb =
                _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(vk_ctx, t, true);
            const size_t exact_off = sb.offset + get_misalign_bytes(vk_ctx, t);
            if (!sb.buffer || exact_off + nb > sb.buffer->size) {
                spans_ok = false;
                return;
            }
            if (state_split_tag >= 0 && !local_ext_entries.empty()) {
                bool mutated_before_win = false;
                for (const auto & pm : prior_mutated) {
                    if (pm.raw_ptr == sb.buffer.get() && exact_off < pm.end && pm.off < exact_off + nb) {
                        mutated_before_win = true;
                        break;
                    }
                }
                if (!mutated_before_win) {
                    for (const auto & ext : local_ext_entries) {
                        if (ext.src_raw == sb.buffer.get() &&
                            exact_off >= ext.src_off &&
                            exact_off + nb <= ext.src_off + ext.size) {
                            ext_ckpt_spans.push_back({
                                sb.buffer,
                                ext.ckpt_buf,
                                exact_off,
                                ext.ckpt_off + (exact_off - ext.src_off),
                                nb,
                                state_split_tag,
                                -1
                            });
                            return;
                        }
                    }
                }
            }
            raw_ranges.push_back({ sb.buffer.get(), sb.buffer, exact_off, exact_off + nb, state_split_tag, max_reader_tag });
        };

        int cur_sp_scan = s;
        for (int idx = i_win_start; idx < graph->n_nodes && spans_ok; ++idx) {
            const ggml_tensor * node = graph->nodes[idx];
            if (!node) continue;
            if (idx < i_win_end) {
                while (cur_sp_scan < s_end && idx >= orig_splits[cur_sp_scan].i_end) {
                    ++cur_sp_scan;
                }
                const int16_t sp_tag = static_cast<int16_t>(cur_sp_scan);
                if (std::strncmp(node->name, "qwen_gdn_cs1_", 13) == 0 && node->src[3]) {
                    add_tensor_span(node->src[3], sp_tag, -1);
                } else if (std::strncmp(node->name, "qwen_gdn_ip_", 12) == 0 && node->src[6]) {
                    add_tensor_span(node->src[6], sp_tag, -1);
                } else if (node->op == GGML_OP_CPY && node->src[1]) {
                    const ggml_tensor * dst_r = qwen_unwrap_view_root(node->src[1]);
                    if (dst_r && dst_r->buffer && dst_r->buffer != galloc_buf &&
                        ggml_backend_buffer_get_type(dst_r->buffer) == vk_buft &&
                        ggml_backend_buffer_get_usage(dst_r->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                        add_tensor_span(node->src[1], sp_tag, -1);
                    }
                }
            }
            for (int k = 0; k < GGML_MAX_SRC; ++k) {
                const ggml_tensor * src = node->src[k];
                if (!src) continue;
                const ggml_tensor * r = qwen_unwrap_view_root(src);
                if (!r || r->buffer != galloc_buf) continue;
                const auto it_lv = galloc_live.find(r);
                const int fw = (it_lv != galloc_live.end()) ? it_lv->second.first_write : -1;
                const bool produced_in_tail = (fw >= i_win_start && fw < idx);
                if (!produced_in_tail) {
                    auto & mr = live_in_max_reader[r];
                    if (idx > mr) mr = idx;
                }
            }
        }
        for (const auto & kv : live_in_max_reader) {
            add_tensor_span(kv.first, -1, kv.second);
        }

        if (!spans_ok ||
            !qwen_build_merged_ckpt_spans(raw_ranges, 0u, kQwenSpecPreWinCkptBytes, ckpt_spans)) {
            // Shrink only cur_win_cap for this sub-window without polluting the MoE-hit-streak win_w!
            cur_win_cap = (cur_win_cap > 2u) ? (cur_win_cap / 2u) : 1u;
            if (cur_win_cap > 1u) {
                continue;
            }
            const enum ggml_status st = run_single_split_slice(s, n_splits - s);
            if (st != GGML_STATUS_SUCCESS) {
                *out_status = st;
                return true;
            }
            for (int k = s; k < n_splits; ++k) {
                if (meta[static_cast<size_t>(k)].eligible) {
                    g_qwen_cont_single_splits.fetch_add(1, std::memory_order_relaxed);
                }
            }
            s = n_splits;
            reset_cap_for_s = true;
            continue;
        }

        // Plan zero-replay boundary live-across snapshots for splits k in [s + 1 .. s_end] into [52 MiB .. 72 MiB).
        qwen_clear_bndry_captures();
        {
            size_t bndry_cursor = 0u;
            std::vector<QwenRawBufRange> bndry_raw;
            bndry_raw.reserve(16u);
            for (int k = s + 1; k <= s_end; ++k) {
                const int32_t il_k = meta[static_cast<size_t>(k)].il;
                if (il_k < 0 || il_k >= int32_t(kQwenSpecSelMaxLayers)) continue;
                const int b_idx    = orig_splits[k].i_start;
                const int prev_beg = orig_splits[k - 1].i_start;
                char expected_prob_name[32]{};
                std::snprintf(expected_prob_name, sizeof(expected_prob_name), "ffn_moe_probs-%d", int(il_k));
                int prob_idx = -1;
                for (int j = b_idx - 1; j >= prev_beg; --j) {
                    const ggml_tensor * nj = graph->nodes[j];
                    if (nj && std::strcmp(nj->name, expected_prob_name) == 0) {
                        prob_idx = j;
                        break;
                    }
                }
                if (prob_idx < 0 || b_idx <= prob_idx) continue;

                bndry_raw.clear();
                bool b_ok = true;
                for (const auto & kv : galloc_live) {
                    const ggml_tensor * r = kv.first;
                    const auto & lv = kv.second;
                    if (lv.max_reader < b_idx || lv.write_nodes.empty()) continue;
                    // Check if r had any write inside [i_win_start .. b_idx).
                    const auto it_w = std::lower_bound(lv.write_nodes.begin(), lv.write_nodes.end(), i_win_start);
                    if (it_w == lv.write_nodes.end() || *it_w >= b_idx) continue;
                    const size_t nb = ggml_nbytes(r);
                    if (nb == 0u) continue;
                    const vk_subbuffer sb =
                        _Z24ggml_vk_tensor_subbufferPK23ggml_backend_vk_contextPK11ggml_tensorb(vk_ctx, r, true);
                    const size_t exact_off = sb.offset + get_misalign_bytes(vk_ctx, r);
                    if (!sb.buffer || exact_off + nb > sb.buffer->size) {
                        b_ok = false;
                        break;
                    }
                    bndry_raw.push_back({ sb.buffer.get(), sb.buffer, exact_off, exact_off + nb, -1, lv.max_reader });
                }
                if (!b_ok || bndry_raw.empty()) continue;
                if (bndry_cursor >= kQwenSpecBndryCkptBytes) break;
                size_t used_b = 0u;
                auto & out_b = g_qwen_spec_bndry_spans[static_cast<size_t>(il_k)];
                if (qwen_build_merged_ckpt_spans(
                        bndry_raw,
                        kQwenSpecBndryCkptOffset + bndry_cursor,
                        kQwenSpecBndryCkptBytes - bndry_cursor,
                        out_b,
                        &used_b)) {
                    bndry_cursor += used_b;
                    g_qwen_spec_bndry_prob_node[static_cast<size_t>(il_k)] = graph->nodes[prob_idx];
                    g_qwen_spec_bndry_end_delta[static_cast<size_t>(il_k)] = b_idx - prob_idx;
                } else {
                    out_b.clear();
                }
            }
        }

        qwen_record_ckpt_copies(vk_ctx, ckpt_spans, /*to_checkpoint=*/true);
        if (!ext_ckpt_spans.empty()) {
            ckpt_spans.insert(ckpt_spans.end(), ext_ckpt_spans.begin(), ext_ckpt_spans.end());
            g_qwen_cont_ext_ckpt_reuses.fetch_add(1, std::memory_order_relaxed);
        }
        // Preserve meta[s].il (already traced by split s - 1!), clearing only meta[s + 1 .. s_end].il to verify fresh trace.
        for (int k = s + 1; k <= s_end; ++k) {
            if (meta[static_cast<size_t>(k)].il >= 0) {
                qwen_unmark_layer_traced(static_cast<unsigned>(meta[static_cast<size_t>(k)].il));
            }
        }

        struct ggml_cgraph merged_graph = ggml_graph_view(graph, i_win_start, i_win_end);
        vk_ctx->last_total_flops = 0;
        enum ggml_status ec = ggml_backend_graph_compute_async(vk_backend, &merged_graph);
        if (ec != GGML_STATUS_SUCCESS) {
            *out_status = ec;
            return true;
        }
        ggml_backend_synchronize(vk_backend);
        vk_ctx->last_total_flops = 0;
        reset_desc_if_high();

        const uint8_t * sel_base = static_cast<const uint8_t *>(g_qwen_spec_sel_buf->ptr);
        int s_miss = -1;
        bool trace_valid = true;
        for (int s_chk = s; s_chk <= s_end; ++s_chk) {
            const auto & m = meta[static_cast<size_t>(s_chk)];
            if (!qwen_is_layer_traced(static_cast<unsigned>(m.il))) {
                trace_valid = false;
                s_miss = s_chk;
                break;
            }
            const auto * ids_ptr = reinterpret_cast<const int32_t *>(
                sel_base + static_cast<size_t>(m.il) * kQwenSpecSelStrideBytes);
            if (!qwen_app_moe_check_all_hit_readonly(m.il, ids_ptr, m.n_ids)) {
                s_miss = s_chk;
                break;
            }
        }

        if (s_miss < 0 && trace_valid) {
            // 100% All-Hit window! Commit SLRU metadata on CPU with zero GPU syncs.
            for (int s_chk = s; s_chk <= s_end; ++s_chk) {
                const auto & m = meta[static_cast<size_t>(s_chk)];
                const auto * ids_ptr = reinterpret_cast<const int32_t *>(
                    sel_base + static_cast<size_t>(m.il) * kQwenSpecSelStrideBytes);
                (void)qwen_app_moe_commit_all_hit_layer(
                    vk_backend, m.il, m.slot_src, m.slot_dst, ids_ptr, m.n_ids);
            }
            g_qwen_cont_windows_all_hit.fetch_add(1, std::memory_order_relaxed);
            g_qwen_cont_elided_syncs.fetch_add(static_cast<uint64_t>(s_end - s), std::memory_order_relaxed);
            if (win_w >= 10u) {
                win_w = (win_w < 20u) ? 20u : 40u;
            } else if (max_n_ids <= 16u && win_w < 6u) {
                win_w = 6u;
            }
            s = s_end + 1;
            reset_cap_for_s = true;
            continue;
        }

        // Miss (or untraced fallback) at s_miss: restore pre-window GPU checkpoint cleanly and drop immediately
        // to 1 on >= 2 missed sub-windows so noisy passes never burn extra speculative window replays!
        ++misses_this_pass;
        auto step_down_win_w = [](uint32_t cur_w, uint32_t pass_m, bool traced_ok) noexcept -> uint32_t {
            if (!traced_ok || pass_m >= 2u) return 1u;
            if (cur_w >= 24u) return 10u;
            if (cur_w >= 10u) return 6u;
            return 4u;
        };
        g_qwen_cont_clean_pass_streak.store(0u, std::memory_order_relaxed);
        g_qwen_cont_window_replays.fetch_add(1, std::memory_order_relaxed);

        // Zero-Replay Rescue (Item ②): if s_miss > s and the exact boundary live-across snapshot at
        // orig_splits[s_miss].i_start was captured inside qwen_record_topk_sel_trace, selectively restore only
        // post-s_miss recurrent/conv state + live-across galloc_buf tensors, commit [s .. s_miss - 1] SLRU hits on CPU,
        // and skip GPU re-execution of [s .. s_miss - 1] completely!
        bool can_skip_replay = false;
        std::vector<QwenCkptSpan> selective_restore_spans;
        if (trace_valid && s_miss > s) {
            const int32_t il_miss = meta[static_cast<size_t>(s_miss)].il;
            if (il_miss >= 0 && il_miss < int32_t(kQwenSpecSelMaxLayers) &&
                qwen_is_layer_bndry_captured(static_cast<unsigned>(il_miss)) &&
                !g_qwen_spec_bndry_spans[static_cast<size_t>(il_miss)].empty()) {
                const int b_miss_idx = orig_splits[s_miss].i_start;
                selective_restore_spans.reserve(ckpt_spans.size());
                std::vector<const QwenCkptSpan *> kept_state_spans;
                for (const auto & sp : ckpt_spans) {
                    if ((sp.state_split < 0 && sp.max_reader_node >= b_miss_idx) ||
                        (sp.state_split >= s_miss)) {
                        selective_restore_spans.push_back(sp);
                    } else if (sp.state_split >= 0) {
                        kept_state_spans.push_back(&sp);
                    }
                }
                can_skip_replay = true;
                for (const auto * kp : kept_state_spans) {
                    for (const auto & rp : selective_restore_spans) {
                        if (kp->buf == rp.buf &&
                            kp->src_off < rp.src_off + rp.size &&
                            rp.src_off < kp->src_off + kp->size) {
                            can_skip_replay = false;
                            break;
                        }
                    }
                    if (!can_skip_replay) break;
                }
            }
        }

        if (can_skip_replay) {
            const int32_t il_miss = meta[static_cast<size_t>(s_miss)].il;
            if (!selective_restore_spans.empty()) {
                qwen_record_ckpt_copies(vk_ctx, selective_restore_spans, /*to_checkpoint=*/false);
            }
            qwen_record_ckpt_copies(
                vk_ctx,
                g_qwen_spec_bndry_spans[static_cast<size_t>(il_miss)],
                /*to_checkpoint=*/false);
            ggml_backend_synchronize(vk_backend);
            for (int s_chk = s; s_chk < s_miss; ++s_chk) {
                const auto & m = meta[static_cast<size_t>(s_chk)];
                const auto * ids_ptr = reinterpret_cast<const int32_t *>(
                    sel_base + static_cast<size_t>(m.il) * kQwenSpecSelStrideBytes);
                (void)qwen_app_moe_commit_all_hit_layer(
                    vk_backend, m.il, m.slot_src, m.slot_dst, ids_ptr, m.n_ids);
            }
            g_qwen_cont_elided_syncs.fetch_add(static_cast<uint64_t>(s_miss - s), std::memory_order_relaxed);
            g_qwen_cont_zero_replay_rescues.fetch_add(1, std::memory_order_relaxed);
        } else {
            qwen_record_ckpt_copies(vk_ctx, ckpt_spans, /*to_checkpoint=*/false);
            if (s_miss > s) {
                // Fallback replay of confirmed all-hit prefix [s .. s_miss - 1] BEFORE refilling s_miss.
                struct ggml_cgraph hit_prefix = ggml_graph_view(graph, i_win_start, orig_splits[s_miss - 1].i_end);
                vk_ctx->last_total_flops = 0;
                ec = ggml_backend_graph_compute_async(vk_backend, &hit_prefix);
                if (ec != GGML_STATUS_SUCCESS) {
                    *out_status = ec;
                    return true;
                }
                ggml_backend_synchronize(vk_backend);
                vk_ctx->last_total_flops = 0;
                reset_desc_if_high();
                for (int s_chk = s; s_chk < s_miss; ++s_chk) {
                    const auto & m = meta[static_cast<size_t>(s_chk)];
                    const auto * ids_ptr = reinterpret_cast<const int32_t *>(
                        sel_base + static_cast<size_t>(m.il) * kQwenSpecSelStrideBytes);
                    (void)qwen_app_moe_commit_all_hit_layer(
                        vk_backend, m.il, m.slot_src, m.slot_dst, ids_ptr, m.n_ids);
                }
                if (s_miss - 1 > s) {
                    g_qwen_cont_elided_syncs.fetch_add(static_cast<uint64_t>(s_miss - 1 - s), std::memory_order_relaxed);
                }
            } else {
                ggml_backend_synchronize(vk_backend);
            }
        }

        if (trace_valid && s_miss >= s) {
            const auto & m_miss = meta[static_cast<size_t>(s_miss)];
            const int32_t * miss_ids_ptr = reinterpret_cast<const int32_t *>(
                sel_base + static_cast<size_t>(m_miss.il) * kQwenSpecSelStrideBytes);
            std::array<int32_t, 32> miss_ids_copy{};
            std::memcpy(miss_ids_copy.data(), miss_ids_ptr, m_miss.n_ids * sizeof(int32_t));
            if (qwen_app_moe_refill_and_publish_layer(
                    vk_backend, m_miss.il, m_miss.slot_src, m_miss.slot_dst, miss_ids_copy.data(), m_miss.n_ids)) {
                vk_ctx->last_total_flops = 0;
                ec = ggml_backend_graph_compute_async(vk_backend, &orig_splits[s_miss].graph);
                if (ec != GGML_STATUS_SUCCESS) {
                    *out_status = ec;
                    return true;
                }
                ggml_backend_synchronize(vk_backend);
                vk_ctx->last_total_flops = 0;
                reset_desc_if_high();
                win_w = step_down_win_w(win_w, misses_this_pass, trace_valid);
                s = s_miss + 1;
                reset_cap_for_s = true;
                continue;
            }
        }

        // Fallback: execute s_miss via upstream single-split runner.
        const enum ggml_status st = run_single_split_slice(s_miss, 1);
        if (st != GGML_STATUS_SUCCESS) {
            *out_status = st;
            return true;
        }
        win_w = step_down_win_w(win_w, misses_this_pass, trace_valid);
        s = s_miss + 1;
        reset_cap_for_s = true;
    }

    if (win_w > 1u) {
        const uint64_t total_misses_after = qwen_app_moe_total_misses ? qwen_app_moe_total_misses() : total_misses_before;
        const uint64_t total_pass_misses =
            (total_misses_after >= total_misses_before) ? (total_misses_after - total_misses_before) : 0ull;
        uint32_t clean_layers = 0u, clean_pairs = 0u;
        qwen_count_clean_decode_layers(&clean_layers, &clean_pairs);
        if (clean_layers < 18u || clean_pairs < 6u || total_pass_misses > 28ull) {
            win_w = 1u;
        } else if (misses_this_pass == 0u && total_pass_misses == 0ull && clean_layers >= 38u) {
            win_w = (win_w < 16u) ? 16u : 40u;
        } else if (clean_layers < 36u && win_w > 6u) {
            win_w = 6u;
        } else if (misses_this_pass == 0u && win_w < 5u) {
            win_w = 5u;
        }
    }
    g_qwen_cont_window_width.store(win_w, std::memory_order_relaxed);
    *out_status = GGML_STATUS_SUCCESS;
    return true;
}

