// Frankenstein Fabric 4b: Raw Apple Silicon AMX_FMA16 (op=15) 3rd-Fabric Concurrent Split GEMM
// Ported from danveloper/frankenstein-engine (MIT) for Sushi Cooler multi-fabric prefill
// (GPU + ANE + CPU AMX running simultaneously behind MTLSharedEvent with zero polling).
#import "ane_dsv41.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <arm_neon.h>
#import <dispatch/dispatch.h>
#import <mach/mach_time.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#define AMX_PTR_ROW_FLAGS(ptr, row, flags) (((uint64_t)(ptr)) + (((uint64_t)((row) + (flags) * 64ULL)) << 56))
static inline void amx_hw_set(void)            { __asm__ volatile(".word 0x00201220" ::: "memory"); }
static inline void amx_hw_clr(void)            { __asm__ volatile(".word 0x00201221" ::: "memory"); }
static inline void amx_hw_ldx(uint64_t v)      { register uint64_t x0 __asm__("x0") = v; __asm__ volatile(".word 0x00201000" :: "r"(x0) : "memory"); }
static inline void amx_hw_ldy(uint64_t v)      { register uint64_t x0 __asm__("x0") = v; __asm__ volatile(".word 0x00201020" :: "r"(x0) : "memory"); }
static inline void amx_hw_stz(uint64_t v)      { register uint64_t x0 __asm__("x0") = v; __asm__ volatile(".word 0x002010a0" :: "r"(x0) : "memory"); }
static inline void amx_hw_fma16(uint64_t v)    { register uint64_t x0 __asm__("x0") = v; __asm__ volatile(".word 0x002011e0" :: "r"(x0) : "memory"); }

static uint32_t detect_perf_cores(void) {
    uint32_t n = 0;
    size_t sz = sizeof(n);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &n, &sz, NULL, 0) == 0 && n >= 2 && n <= 32) {
        return n;
    }
    return 8;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static void* alloc_page_aligned(size_t nbytes) {
    size_t sz = (nbytes + 16383u) & ~(size_t)16383u;
    void* ptr = NULL;
    if (posix_memalign(&ptr, 16384u, sz) != 0) return NULL;
    memset(ptr, 0, sz);
    return ptr;
}

typedef struct {
    int ready;
    __fp16* w_packed; // [out_dim / 64, in_dim, 64]
} AmxLayerSlot;

struct AmxGemm {
    uint32_t max_layers;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t max_rows;
    uint32_t n_workers;

    size_t in_bytes;
    size_t out_bytes;
    uint16_t* in_buf;   // zero-copy shared [max_rows, in_dim] BF16
    uint16_t* out_buf;  // zero-copy shared [max_rows, out_dim] BF16
    __fp16* xp_scratch; // [ceil(max_rows/32), in_dim, 32] FP16 packed activation scratch

    id<MTLSharedEvent> req_ev;
    id<MTLSharedEvent> done_ev;
    dispatch_queue_t ev_q;
    MTLSharedEventListener* listener;

    AmxLayerSlot* layers;

    _Atomic uint64_t eval_count;
    _Atomic uint64_t eval_us_total;
    mach_timebase_info_data_t tb;
};

// Pack row-major [N, K] FP16 -> AMX-64 panels [N/64, K, 64] FP16
static void pack_weight_f16_to_amx64(const uint16_t* src, __fp16* dst, uint32_t N, uint32_t K) {
    const uint32_t nNB = N >> 6u;
    const __fp16* s16 = (const __fp16*)src;
    dispatch_apply(nNB, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t bn) {
        __fp16* panel = dst + bn * (size_t)K * 64u;
        const uint32_t rBase = (uint32_t)bn * 64u;
        for (uint32_t k = 0; k < K; k += 8u) {
            for (uint32_t r = 0; r < 64u; r += 8u) {
                float16x8_t r0 = vld1q_f16(s16 + (size_t)(rBase + r + 0) * K + k);
                float16x8_t r1 = vld1q_f16(s16 + (size_t)(rBase + r + 1) * K + k);
                float16x8_t r2 = vld1q_f16(s16 + (size_t)(rBase + r + 2) * K + k);
                float16x8_t r3 = vld1q_f16(s16 + (size_t)(rBase + r + 3) * K + k);
                float16x8_t r4 = vld1q_f16(s16 + (size_t)(rBase + r + 4) * K + k);
                float16x8_t r5 = vld1q_f16(s16 + (size_t)(rBase + r + 5) * K + k);
                float16x8_t r6 = vld1q_f16(s16 + (size_t)(rBase + r + 6) * K + k);
                float16x8_t r7 = vld1q_f16(s16 + (size_t)(rBase + r + 7) * K + k);
                float16x8_t t0 = vtrn1q_f16(r0, r1), t1 = vtrn2q_f16(r0, r1);
                float16x8_t t2 = vtrn1q_f16(r2, r3), t3 = vtrn2q_f16(r2, r3);
                float16x8_t t4 = vtrn1q_f16(r4, r5), t5 = vtrn2q_f16(r4, r5);
                float16x8_t t6 = vtrn1q_f16(r6, r7), t7 = vtrn2q_f16(r6, r7);
                uint32x4_t u0 = vtrn1q_u32(vreinterpretq_u32_f16(t0), vreinterpretq_u32_f16(t2));
                uint32x4_t u1 = vtrn2q_u32(vreinterpretq_u32_f16(t0), vreinterpretq_u32_f16(t2));
                uint32x4_t u2 = vtrn1q_u32(vreinterpretq_u32_f16(t1), vreinterpretq_u32_f16(t3));
                uint32x4_t u3 = vtrn2q_u32(vreinterpretq_u32_f16(t1), vreinterpretq_u32_f16(t3));
                uint32x4_t u4 = vtrn1q_u32(vreinterpretq_u32_f16(t4), vreinterpretq_u32_f16(t6));
                uint32x4_t u5 = vtrn2q_u32(vreinterpretq_u32_f16(t4), vreinterpretq_u32_f16(t6));
                uint32x4_t u6 = vtrn1q_u32(vreinterpretq_u32_f16(t5), vreinterpretq_u32_f16(t7));
                uint32x4_t u7 = vtrn2q_u32(vreinterpretq_u32_f16(t5), vreinterpretq_u32_f16(t7));
                vst1q_f16(panel + (size_t)(k + 0) * 64u + r, vreinterpretq_f16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4))));
                vst1q_f16(panel + (size_t)(k + 4) * 64u + r, vreinterpretq_f16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4))));
                vst1q_f16(panel + (size_t)(k + 2) * 64u + r, vreinterpretq_f16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5))));
                vst1q_f16(panel + (size_t)(k + 6) * 64u + r, vreinterpretq_f16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5))));
                vst1q_f16(panel + (size_t)(k + 1) * 64u + r, vreinterpretq_f16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6))));
                vst1q_f16(panel + (size_t)(k + 5) * 64u + r, vreinterpretq_f16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6))));
                vst1q_f16(panel + (size_t)(k + 3) * 64u + r, vreinterpretq_f16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7))));
                vst1q_f16(panel + (size_t)(k + 7) * 64u + r, vreinterpretq_f16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7))));
            }
        }
    });
}

// Fast multi-core NEON BF16 -> FP16 AMX-32 panel pack: [B, K] BF16 -> [ceil(B/32), K, 32] FP16
static void pack_bf16_to_amx32(const uint16_t* src, __fp16* dst, uint32_t B, uint32_t K) {
    const uint32_t nMB = (B + 31u) >> 5u;
    dispatch_apply(nMB, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t bm) {
        __fp16* panel = dst + bm * (size_t)K * 32u;
        const uint32_t rBase = (uint32_t)bm * 32u;
        if (rBase + 32u <= B) {
            for (uint32_t k = 0; k < K; k += 8u) {
                for (uint32_t r = 0; r < 32u; r += 8u) {
                    float16x8_t rows[8];
                    for (uint32_t j = 0; j < 8u; ++j) {
                        uint16x8_t b = vld1q_u16(src + (size_t)(rBase + r + j) * K + k);
                        uint32x4_t lo = vshll_n_u16(vget_low_u16(b), 16);
                        uint32x4_t hi = vshll_n_u16(vget_high_u16(b), 16);
                        rows[j] = vcombine_f16(vcvt_f16_f32(vreinterpretq_f32_u32(lo)), vcvt_f16_f32(vreinterpretq_f32_u32(hi)));
                    }
                    float16x8_t t0 = vtrn1q_f16(rows[0], rows[1]), t1 = vtrn2q_f16(rows[0], rows[1]);
                    float16x8_t t2 = vtrn1q_f16(rows[2], rows[3]), t3 = vtrn2q_f16(rows[2], rows[3]);
                    float16x8_t t4 = vtrn1q_f16(rows[4], rows[5]), t5 = vtrn2q_f16(rows[4], rows[5]);
                    float16x8_t t6 = vtrn1q_f16(rows[6], rows[7]), t7 = vtrn2q_f16(rows[6], rows[7]);
                    uint32x4_t u0 = vtrn1q_u32(vreinterpretq_u32_f16(t0), vreinterpretq_u32_f16(t2));
                    uint32x4_t u1 = vtrn2q_u32(vreinterpretq_u32_f16(t0), vreinterpretq_u32_f16(t2));
                    uint32x4_t u2 = vtrn1q_u32(vreinterpretq_u32_f16(t1), vreinterpretq_u32_f16(t3));
                    uint32x4_t u3 = vtrn2q_u32(vreinterpretq_u32_f16(t1), vreinterpretq_u32_f16(t3));
                    uint32x4_t u4 = vtrn1q_u32(vreinterpretq_u32_f16(t4), vreinterpretq_u32_f16(t6));
                    uint32x4_t u5 = vtrn2q_u32(vreinterpretq_u32_f16(t4), vreinterpretq_u32_f16(t6));
                    uint32x4_t u6 = vtrn1q_u32(vreinterpretq_u32_f16(t5), vreinterpretq_u32_f16(t7));
                    uint32x4_t u7 = vtrn2q_u32(vreinterpretq_u32_f16(t5), vreinterpretq_u32_f16(t7));
                    vst1q_f16(panel + (size_t)(k + 0) * 32u + r, vreinterpretq_f16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4))));
                    vst1q_f16(panel + (size_t)(k + 4) * 32u + r, vreinterpretq_f16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4))));
                    vst1q_f16(panel + (size_t)(k + 2) * 32u + r, vreinterpretq_f16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5))));
                    vst1q_f16(panel + (size_t)(k + 6) * 32u + r, vreinterpretq_f16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5))));
                    vst1q_f16(panel + (size_t)(k + 1) * 32u + r, vreinterpretq_f16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6))));
                    vst1q_f16(panel + (size_t)(k + 5) * 32u + r, vreinterpretq_f16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6))));
                    vst1q_f16(panel + (size_t)(k + 3) * 32u + r, vreinterpretq_f16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7))));
                    vst1q_f16(panel + (size_t)(k + 7) * 32u + r, vreinterpretq_f16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7))));
                }
            }
        } else {
            uint32_t rMax = B - rBase;
            memset(panel, 0, (size_t)K * 32u * sizeof(__fp16));
            for (uint32_t r = 0; r < rMax; ++r) {
                const uint16_t* sr = src + (size_t)(rBase + r) * K;
                for (uint32_t k = 0; k < K; ++k) {
                    panel[(size_t)k * 32u + r] = (__fp16)bf16_to_f32(sr[k]);
                }
            }
        }
    });
}

static inline void amx_run_panel_32x64(const __fp16* ap, const __fp16* bp, uint32_t K, float acc[32][64]) {
    const uint64_t OP_SKIPZ = (1ULL << 27);
    __attribute__((aligned(128))) __fp16 zBuf[64][32];
    memset(acc, 0, sizeof(float) * 32u * 64u);
    for (uint32_t kb = 0; kb < K; kb += 512u) {
        uint32_t kEnd = (kb + 512u < K) ? (kb + 512u) : K;
        for (uint32_t k = kb; k < kEnd; k += 4u) {
            amx_hw_ldy(AMX_PTR_ROW_FLAGS(ap + (size_t)(k + 0) * 32u, 0, 1));
            amx_hw_ldy(AMX_PTR_ROW_FLAGS(ap + (size_t)(k + 2) * 32u, 2, 1));
            amx_hw_ldx(AMX_PTR_ROW_FLAGS(bp + (size_t)(k + 0) * 64u, 0, 1));
            amx_hw_ldx(AMX_PTR_ROW_FLAGS(bp + (size_t)(k + 1) * 64u, 2, 1));
            amx_hw_ldx(AMX_PTR_ROW_FLAGS(bp + (size_t)(k + 2) * 64u, 4, 1));
            amx_hw_ldx(AMX_PTR_ROW_FLAGS(bp + (size_t)(k + 3) * 64u, 6, 1));
            uint64_t f0 = (k == kb) ? OP_SKIPZ : 0ULL;
            amx_hw_fma16(f0 | (0ULL << 20) | (  0ULL << 10) | (  0ULL << 0));
            amx_hw_fma16(f0 | (1ULL << 20) | ( 64ULL << 10) | (  0ULL << 0));
            amx_hw_fma16(     (0ULL << 20) | (128ULL << 10) | ( 64ULL << 0));
            amx_hw_fma16(     (1ULL << 20) | (192ULL << 10) | ( 64ULL << 0));
            amx_hw_fma16(     (0ULL << 20) | (256ULL << 10) | (128ULL << 0));
            amx_hw_fma16(     (1ULL << 20) | (320ULL << 10) | (128ULL << 0));
            amx_hw_fma16(     (0ULL << 20) | (384ULL << 10) | (192ULL << 0));
            amx_hw_fma16(     (1ULL << 20) | (448ULL << 10) | (192ULL << 0));
        }
        for (int r = 0; r < 64; ++r) amx_hw_stz(AMX_PTR_ROW_FLAGS(zBuf[r], r, 0));
        for (int r = 0; r < 32; ++r) {
            const __fp16* eRow = zBuf[r * 2 + 0];
            const __fp16* oRow = zBuf[r * 2 + 1];
            float* dst = acc[r];
            for (int c = 0; c < 32; c += 8) {
                vst1q_f32(dst + c + 0,      vaddq_f32(vld1q_f32(dst + c + 0),      vcvt_f32_f16(vld1_f16(eRow + c + 0))));
                vst1q_f32(dst + c + 4,      vaddq_f32(vld1q_f32(dst + c + 4),      vcvt_f32_f16(vld1_f16(eRow + c + 4))));
                vst1q_f32(dst + 32 + c + 0, vaddq_f32(vld1q_f32(dst + 32 + c + 0), vcvt_f32_f16(vld1_f16(oRow + c + 0))));
                vst1q_f32(dst + 32 + c + 4, vaddq_f32(vld1q_f32(dst + 32 + c + 4), vcvt_f32_f16(vld1_f16(oRow + c + 4))));
            }
        }
    }
}

AmxGemm* amx_gemm_create(
    void* req_ev,
    void* done_ev,
    uint32_t max_layers,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t max_rows) {
    @autoreleasepool {
        if (!req_ev || !done_ev || max_layers == 0 || in_dim == 0 || out_dim == 0 || max_rows == 0) return NULL;
        if ((in_dim & 7u) != 0 || (out_dim & 63u) != 0) return NULL;

        AmxGemm* ctx = (AmxGemm*)calloc(1, sizeof(AmxGemm));
        if (!ctx) return NULL;
        ctx->max_layers = max_layers;
        ctx->in_dim = in_dim;
        ctx->out_dim = out_dim;
        ctx->max_rows = max_rows;
        ctx->n_workers = detect_perf_cores();
        mach_timebase_info(&ctx->tb);

        size_t raw_in = (size_t)max_rows * (size_t)in_dim * 2u;
        size_t raw_out = (size_t)max_rows * (size_t)out_dim * 2u;
        ctx->in_bytes = (raw_in + 16383u) & ~(size_t)16383u;
        ctx->out_bytes = (raw_out + 16383u) & ~(size_t)16383u;
        ctx->in_buf = (uint16_t*)alloc_page_aligned(ctx->in_bytes);
        ctx->out_buf = (uint16_t*)alloc_page_aligned(ctx->out_bytes);
        uint32_t max_r32 = (max_rows + 31u) & ~31u;
        ctx->xp_scratch = (__fp16*)alloc_page_aligned((size_t)max_r32 * (size_t)in_dim * 2u);
        ctx->layers = (AmxLayerSlot*)calloc(max_layers, sizeof(AmxLayerSlot));
        ctx->req_ev = (__bridge id<MTLSharedEvent>)req_ev;
        ctx->done_ev = (__bridge id<MTLSharedEvent>)done_ev;
        ctx->ev_q = dispatch_queue_create("sushi.amx.dsv41", DISPATCH_QUEUE_SERIAL);
        ctx->listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:ctx->ev_q];

        if (!ctx->in_buf || !ctx->out_buf || !ctx->xp_scratch || !ctx->layers || !ctx->listener) {
            amx_gemm_destroy(ctx);
            return NULL;
        }
        return ctx;
    }
}

void amx_gemm_destroy(AmxGemm* ctx) {
    if (!ctx) return;
    @autoreleasepool {
        if (ctx->ev_q) dispatch_sync(ctx->ev_q, ^{});
        if (ctx->layers) {
            for (uint32_t i = 0; i < ctx->max_layers; i++) {
                if (ctx->layers[i].w_packed) free(ctx->layers[i].w_packed);
            }
            free(ctx->layers);
        }
        if (ctx->in_buf) free(ctx->in_buf);
        if (ctx->out_buf) free(ctx->out_buf);
        if (ctx->xp_scratch) free(ctx->xp_scratch);
        ctx->listener = nil;
        ctx->req_ev = nil;
        ctx->done_ev = nil;
        ctx->ev_q = nil;
        free(ctx);
    }
}

void* amx_gemm_in_ptr(const AmxGemm* ctx) { return ctx ? ctx->in_buf : NULL; }
void* amx_gemm_out_ptr(const AmxGemm* ctx) { return ctx ? ctx->out_buf : NULL; }
size_t amx_gemm_in_bytes(const AmxGemm* ctx) { return ctx ? ctx->in_bytes : 0; }
size_t amx_gemm_out_bytes(const AmxGemm* ctx) { return ctx ? ctx->out_bytes : 0; }

int amx_gemm_stage_weight(AmxGemm* ctx, uint32_t li, const uint16_t* w_f16) {
    if (!ctx || li >= ctx->max_layers || !w_f16) return 0;
    size_t bytes = (size_t)ctx->out_dim * (size_t)ctx->in_dim * sizeof(__fp16);
    __fp16* packed = (__fp16*)alloc_page_aligned(bytes);
    if (!packed) return 0;
    pack_weight_f16_to_amx64(w_f16, packed, ctx->out_dim, ctx->in_dim);
    if (ctx->layers[li].w_packed) free(ctx->layers[li].w_packed);
    ctx->layers[li].w_packed = packed;
    ctx->layers[li].ready = 1;
    return 1;
}

int amx_gemm_layer_ready(const AmxGemm* ctx, uint32_t li) {
    if (!ctx || li >= ctx->max_layers) return 0;
    return ctx->layers[li].ready;
}

void amx_gemm_submit(AmxGemm* ctx, uint32_t li, uint32_t rows, uint64_t seq) {
    if (!ctx || li >= ctx->max_layers || !ctx->layers[li].ready || rows == 0 || rows > ctx->max_rows) {
        if (ctx && ctx->done_ev) ctx->done_ev.signaledValue = seq;
        return;
    }
    const __fp16* wp = ctx->layers[li].w_packed;
    const uint32_t K = ctx->in_dim;
    const uint32_t N = ctx->out_dim;
    const uint32_t nW = ctx->n_workers;
    const uint16_t* in_bf16 = ctx->in_buf;
    uint16_t* out_bf16 = ctx->out_buf;
    __fp16* xp = ctx->xp_scratch;
    id<MTLSharedEvent> done_ev = ctx->done_ev;

    [ctx->req_ev notifyListener:ctx->listener atValue:seq block:^(id<MTLSharedEvent> ev, uint64_t val) {
        (void)ev;
        (void)val;
        uint64_t t0 = mach_absolute_time();
        pack_bf16_to_amx32(in_bf16, xp, rows, K);
        const uint32_t nMB = (rows + 31u) >> 5u;
        const uint32_t nNB = N >> 6u;
        const uint32_t workers = (nW < nNB) ? nW : nNB;
        dispatch_apply(workers, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t wid) {
            uint32_t bn0 = (uint32_t)((wid * nNB) / workers);
            uint32_t bn1 = (uint32_t)(((wid + 1u) * nNB) / workers);
            __attribute__((aligned(128))) float acc[32][64];
            amx_hw_set();
            for (uint32_t bn = bn0; bn < bn1; ++bn) {
                const __fp16* bp = wp + (size_t)bn * (size_t)K * 64u;
                for (uint32_t bm = 0; bm < nMB; ++bm) {
                    const __fp16* ap = xp + (size_t)bm * (size_t)K * 32u;
                    amx_run_panel_32x64(ap, bp, K, acc);
                    uint32_t rMax = (bm * 32u + 32u <= rows) ? 32u : (rows - bm * 32u);
                    for (uint32_t r = 0; r < rMax; ++r) {
                        uint16_t* dst = out_bf16 + (size_t)(bm * 32u + r) * (size_t)N + (size_t)bn * 64u;
                        const float* sr = acc[r];
                        for (uint32_t c = 0; c < 64u; ++c) {
                            dst[c] = f32_to_bf16(sr[c]);
                        }
                    }
                }
            }
            amx_hw_clr();
        });
        uint64_t dt_ns = (mach_absolute_time() - t0) * ctx->tb.numer / ctx->tb.denom;
        atomic_fetch_add_explicit(&ctx->eval_count, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&ctx->eval_us_total, dt_ns / 1000u, memory_order_relaxed);
        done_ev.signaledValue = seq;
    }];
}

uint64_t amx_gemm_eval_count(const AmxGemm* ctx) {
    return ctx ? atomic_load_explicit(&ctx->eval_count, memory_order_relaxed) : 0;
}

uint64_t amx_gemm_eval_us_total(const AmxGemm* ctx) {
    return ctx ? atomic_load_explicit(&ctx->eval_us_total, memory_order_relaxed) : 0;
}
