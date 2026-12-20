#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct AneDsv41 AneDsv41;

AneDsv41* ane_dsv41_create(
    void* req_ev,
    void* done_ev,
    uint32_t max_layers,
    uint32_t dim,
    uint32_t inter,
    uint32_t tile_m,
    float swiglu_limit);

void ane_dsv41_destroy(AneDsv41* ctx);

void* ane_dsv41_in_ptr(const AneDsv41* ctx);
void* ane_dsv41_out_ptr(const AneDsv41* ctx);
size_t ane_dsv41_surf_bytes(const AneDsv41* ctx);

int ane_dsv41_stage_shared(
    AneDsv41* ctx,
    uint32_t li,
    const uint16_t* w1_f16,
    const uint16_t* w3_f16,
    const uint16_t* w2_f16);

int ane_dsv41_stage_sqrelu_shared(
    AneDsv41* ctx,
    uint32_t li,
    const uint16_t* w1_f16,
    const uint16_t* w2_f16,
    float clamp_scale);

uint32_t ane_dsv41_compile_all(AneDsv41* ctx);

int ane_dsv41_layer_ready(const AneDsv41* ctx, uint32_t li);

void ane_dsv41_submit(AneDsv41* ctx, uint32_t li, uint64_t seq);

uint64_t ane_dsv41_eval_count(const AneDsv41* ctx);
uint64_t ane_dsv41_eval_us_total(const AneDsv41* ctx);

/* Frankenstein Fabric 4b: Raw Apple Silicon AMX_FMA16 (op=15) 3rd-Fabric Split GEMM */
typedef struct AmxGemm AmxGemm;

AmxGemm* amx_gemm_create(
    void* req_ev,
    void* done_ev,
    uint32_t max_layers,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t max_rows);

void amx_gemm_destroy(AmxGemm* ctx);
void* amx_gemm_in_ptr(const AmxGemm* ctx);
void* amx_gemm_out_ptr(const AmxGemm* ctx);
size_t amx_gemm_in_bytes(const AmxGemm* ctx);
size_t amx_gemm_out_bytes(const AmxGemm* ctx);

/* Stage row-major [out_dim, in_dim] FP16 weights for layer `li` -> L2-blocked AMX [out_dim/64, in_dim, 64]. */
int amx_gemm_stage_weight(AmxGemm* ctx, uint32_t li, const uint16_t* w_f16);
int amx_gemm_layer_ready(const AmxGemm* ctx, uint32_t li);

/* Event-driven async AMX GEMM: wakes on req_ev == seq, computes out_bf16[rows, out_dim] = in_bf16[rows, in_dim] @ W^T, signals done_ev = seq. */
void amx_gemm_submit(AmxGemm* ctx, uint32_t li, uint32_t rows, uint64_t seq);

uint64_t amx_gemm_eval_count(const AmxGemm* ctx);
uint64_t amx_gemm_eval_us_total(const AmxGemm* ctx);

#ifdef __cplusplus
}
#endif
