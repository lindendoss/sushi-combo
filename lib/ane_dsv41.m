// Cleanroom Apple Neural Engine (h16g/h17g) parallel shared-expert offload shim for DeepSeek-V4.1 in Sushi Cooler.
// Uses macOS private AppleNeuralEngine.framework directly via Objective-C runtime introspection,
// zero-copy 16KB-aligned IOSurface <-> Cooler wrapOwned buffers, and event-driven MTLSharedEventListener wakeup.
#import "ane_dsv41.h"

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#import <dlfcn.h>
#import <mach/mach_time.h>
#import <objc/message.h>
#import <objc/runtime.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int staged;
    int ready;
    NSData* mil_data;
    NSData* blob_data;
    id mdl;
    id req;
    NSString* local_dir;
} AneLayerSlot;

struct AneDsv41 {
    uint32_t max_layers;
    uint32_t dim;
    uint32_t inter;
    uint32_t tile_m;
    float swiglu_limit;
    size_t surf_bytes;

    IOSurfaceRef in_surf;
    IOSurfaceRef out_surf;
    id in_io_obj;
    id out_io_obj;

    id<MTLSharedEvent> req_ev;
    id<MTLSharedEvent> done_ev;
    dispatch_queue_t ev_q;
    MTLSharedEventListener* listener;

    AneLayerSlot* layers;

    _Atomic uint64_t eval_count;
    _Atomic uint64_t eval_us_total;
    mach_timebase_info_data_t tb;
};

static IOSurfaceRef make_aligned_surface(size_t nbytes) {
    NSDictionary* props = @{
        (id)kIOSurfaceWidth : @(nbytes),
        (id)kIOSurfaceHeight : @(1),
        (id)kIOSurfaceBytesPerElement : @(1),
        (id)kIOSurfaceBytesPerRow : @(nbytes),
        (id)kIOSurfaceAllocSize : @(nbytes),
        (id)kIOSurfacePixelFormat : @(0),
    };
    return IOSurfaceCreate((__bridge CFDictionaryRef)props);
}

static NSData* make_milblob_v2_3(
    const uint16_t* p0, size_t n0,
    const uint16_t* p1, size_t n1,
    const uint16_t* p2, size_t n2,
    uint64_t offs[3]) {
    const uint16_t* ptrs[3] = {p0, p1, p2};
    const size_t elems[3] = {n0, n1, n2};
    size_t total = 64;
    for (int i = 0; i < 3; i++) {
        offs[i] = (uint64_t)total;
        total += 64 + ((elems[i] * 2 + 63) & ~(size_t)63);
    }
    NSMutableData* out = [NSMutableData dataWithLength:total];
    if (!out) return nil;
    uint8_t* base = (uint8_t*)out.mutableBytes;
    uint32_t cnt = 3, ver = 2;
    memcpy(base + 0, &cnt, 4);
    memcpy(base + 4, &ver, 4);
    for (int i = 0; i < 3; i++) {
        uint64_t hdr = offs[i];
        uint32_t sent = 0xDEADBEEFu, dtype_fp16 = 1;
        uint64_t sz = (uint64_t)elems[i] * 2, data_off = hdr + 64;
        memcpy(base + hdr + 0, &sent, 4);
        memcpy(base + hdr + 4, &dtype_fp16, 4);
        memcpy(base + hdr + 8, &sz, 8);
        memcpy(base + hdr + 16, &data_off, 8);
        memcpy(base + data_off, ptrs[i], (size_t)sz);
    }
    return out;
}

static NSData* make_shared_mil(uint32_t M, uint32_t D, uint32_t I, float limit, const uint64_t offs[3]) {
    char buf[4096];
    int n = 0;
    if (limit > 0.0f) {
        n = snprintf(
            buf, sizeof(buf),
            "program(1.3)\n"
            "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
            "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
            "{\"coremltools-version\", \"9.0\"}})]\n{\n"
            "    func main<ios18>(tensor<fp16, [1, %u, 1, %u]> x) {\n"
            "        string pt = const()[name = string(\"pt\"), val = string(\"valid\")];\n"
            "        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"
            "        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
            "        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"
            "        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n"
            "        fp16 lim_hi = const()[name = string(\"lim_hi\"), val = fp16(%.6f)];\n"
            "        fp16 lim_lo = const()[name = string(\"lim_lo\"), val = fp16(%.6f)];\n"
            "        tensor<fp16, [%u, %u, 1, 1]> W1 = const()[name = string(\"W1\"), val = tensor<fp16, [%u, %u, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/w.bin\"), offset = uint64(%llu)))];\n"
            "        tensor<fp16, [%u, %u, 1, 1]> W3 = const()[name = string(\"W3\"), val = tensor<fp16, [%u, %u, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/w.bin\"), offset = uint64(%llu)))];\n"
            "        tensor<fp16, [%u, %u, 1, 1]> W2 = const()[name = string(\"W2\"), val = tensor<fp16, [%u, %u, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/w.bin\"), offset = uint64(%llu)))];\n"
            "        tensor<fp16, [1, %u, 1, %u]> g0 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W1, x = x)[name = string(\"c1\")];\n"
            "        tensor<fp16, [1, %u, 1, %u]> u0 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W3, x = x)[name = string(\"c3\")];\n"
            "        tensor<fp16, [1, %u, 1, %u]> gc = minimum(x = g0, y = lim_hi)[name = string(\"gmin\")];\n"
            "        tensor<fp16, [1, %u, 1, %u]> gs = sigmoid(x = gc)[name = string(\"gsig\")];\n"
            "        tensor<fp16, [1, %u, 1, %u]> silu = mul(x = gc, y = gs)[name = string(\"silu\")];\n"
            "        tensor<fp16, [1, %u, 1, %u]> uc = clip(alpha = lim_lo, beta = lim_hi, x = u0)[name = string(\"uclip\")];\n"
            "        tensor<fp16, [1, %u, 1, %u]> act = mul(x = silu, y = uc)[name = string(\"act\")];\n"
            "        tensor<fp16, [1, %u, 1, %u]> y = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W2, x = act)[name = string(\"c2\")];\n"
            "    } -> (y);\n}\n",
            D, M, limit, -limit,
            I, D, I, D, (unsigned long long)offs[0],
            I, D, I, D, (unsigned long long)offs[1],
            D, I, D, I, (unsigned long long)offs[2],
            I, M, I, M, I, M, I, M, I, M, I, M, I, M, D, M);
    } else {
        n = snprintf(
            buf, sizeof(buf),
            "program(1.3)\n"
            "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
            "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
            "{\"coremltools-version\", \"9.0\"}})]\n{\n"
            "    func main<ios18>(tensor<fp16, [1, %u, 1, %u]> x) {\n"
            "        string pt = const()[name = string(\"pt\"), val = string(\"valid\")];\n"
            "        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"
            "        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
            "        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"
            "        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n"
            "        tensor<fp16, [%u, %u, 1, 1]> W1 = const()[name = string(\"W1\"), val = tensor<fp16, [%u, %u, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/w.bin\"), offset = uint64(%llu)))];\n"
            "        tensor<fp16, [%u, %u, 1, 1]> W3 = const()[name = string(\"W3\"), val = tensor<fp16, [%u, %u, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/w.bin\"), offset = uint64(%llu)))];\n"
            "        tensor<fp16, [%u, %u, 1, 1]> W2 = const()[name = string(\"W2\"), val = tensor<fp16, [%u, %u, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/w.bin\"), offset = uint64(%llu)))];\n"
            "        tensor<fp16, [1, %u, 1, %u]> g0 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W1, x = x)[name = string(\"c1\")];\n"
            "        tensor<fp16, [1, %u, 1, %u]> u0 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W3, x = x)[name = string(\"c3\")];\n"
            "        tensor<fp16, [1, %u, 1, %u]> gs = sigmoid(x = g0)[name = string(\"gsig\")];\n"
            "        tensor<fp16, [1, %u, 1, %u]> silu = mul(x = g0, y = gs)[name = string(\"silu\")];\n"
            "        tensor<fp16, [1, %u, 1, %u]> act = mul(x = silu, y = u0)[name = string(\"act\")];\n"
            "        tensor<fp16, [1, %u, 1, %u]> y = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W2, x = act)[name = string(\"c2\")];\n"
            "    } -> (y);\n}\n",
            D, M,
            I, D, I, D, (unsigned long long)offs[0],
            I, D, I, D, (unsigned long long)offs[1],
            D, I, D, I, (unsigned long long)offs[2],
            I, M, I, M, I, M, I, M, I, M, D, M);
    }
    if (n <= 0 || (size_t)n >= sizeof(buf)) return nil;
    return [NSData dataWithBytes:buf length:(size_t)n];
}

AneDsv41* ane_dsv41_create(
    void* req_ev,
    void* done_ev,
    uint32_t max_layers,
    uint32_t dim,
    uint32_t inter,
    uint32_t tile_m,
    float swiglu_limit) {
    @autoreleasepool {
        if (!req_ev || !done_ev || max_layers == 0 || dim == 0 || inter == 0 || tile_m == 0) return NULL;
        dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
        Class CDesc = NSClassFromString(@"_ANEInMemoryModelDescriptor");
        Class CMod = NSClassFromString(@"_ANEInMemoryModel");
        Class CReq = NSClassFromString(@"_ANERequest");
        Class CIO = NSClassFromString(@"_ANEIOSurfaceObject");
        if (!CDesc || !CMod || !CReq || !CIO) return NULL;

        AneDsv41* ctx = (AneDsv41*)calloc(1, sizeof(AneDsv41));
        if (!ctx) return NULL;
        ctx->max_layers = max_layers;
        ctx->dim = dim;
        ctx->inter = inter;
        ctx->tile_m = tile_m;
        ctx->swiglu_limit = swiglu_limit;
        size_t raw_bytes = (size_t)dim * (size_t)tile_m * 2;
        ctx->surf_bytes = (raw_bytes + 16383) & ~(size_t)16383;
        mach_timebase_info(&ctx->tb);

        ctx->in_surf = make_aligned_surface(ctx->surf_bytes);
        ctx->out_surf = make_aligned_surface(ctx->surf_bytes);
        if (!ctx->in_surf || !ctx->out_surf) {
            ane_dsv41_destroy(ctx);
            return NULL;
        }
        ctx->in_io_obj = ((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(CIO, @selector(objectWithIOSurface:), ctx->in_surf);
        ctx->out_io_obj = ((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(CIO, @selector(objectWithIOSurface:), ctx->out_surf);
        ctx->req_ev = (__bridge id<MTLSharedEvent>)req_ev;
        ctx->done_ev = (__bridge id<MTLSharedEvent>)done_ev;
        ctx->ev_q = dispatch_queue_create("sushi.ane.dsv41", DISPATCH_QUEUE_SERIAL);
        ctx->listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:ctx->ev_q];
        ctx->layers = (AneLayerSlot*)calloc(max_layers, sizeof(AneLayerSlot));
        if (!ctx->layers || !ctx->in_io_obj || !ctx->out_io_obj || !ctx->listener) {
            ane_dsv41_destroy(ctx);
            return NULL;
        }
        return ctx;
    }
}

void ane_dsv41_destroy(AneDsv41* ctx) {
    if (!ctx) return;
    @autoreleasepool {
        if (ctx->ev_q) {
            dispatch_sync(ctx->ev_q, ^{});
        }
        if (ctx->layers) {
            for (uint32_t i = 0; i < ctx->max_layers; i++) {
                AneLayerSlot* sl = &ctx->layers[i];
                if (sl->ready && sl->mdl) {
                    NSError* err = nil;
                    ((BOOL(*)(id, SEL, unsigned int, NSError**))objc_msgSend)(
                        sl->mdl, @selector(unloadWithQoS:error:), 21u, &err);
                }
                /* Frankenstein persistent ANE cache: keep compiled model dirs intact for instant warm reloads! */
                sl->mil_data = nil;
                sl->blob_data = nil;
                sl->mdl = nil;
                sl->req = nil;
                sl->local_dir = nil;
            }
            free(ctx->layers);
        }
        ctx->in_io_obj = nil;
        ctx->out_io_obj = nil;
        ctx->listener = nil;
        ctx->req_ev = nil;
        ctx->done_ev = nil;
        ctx->ev_q = nil;
        if (ctx->in_surf) CFRelease(ctx->in_surf);
        if (ctx->out_surf) CFRelease(ctx->out_surf);
        free(ctx);
    }
}

void* ane_dsv41_in_ptr(const AneDsv41* ctx) {
    return (ctx && ctx->in_surf) ? IOSurfaceGetBaseAddress(ctx->in_surf) : NULL;
}

void* ane_dsv41_out_ptr(const AneDsv41* ctx) {
    return (ctx && ctx->out_surf) ? IOSurfaceGetBaseAddress(ctx->out_surf) : NULL;
}

size_t ane_dsv41_surf_bytes(const AneDsv41* ctx) {
    return ctx ? ctx->surf_bytes : 0;
}

static NSData* make_milblob_v2_2(
    const uint16_t* p0, size_t n0,
    const uint16_t* p1, size_t n1,
    uint64_t offs[2]) {
    const uint16_t* ptrs[2] = {p0, p1};
    const size_t elems[2] = {n0, n1};
    size_t total = 64;
    for (int i = 0; i < 2; i++) {
        offs[i] = (uint64_t)total;
        total += 64 + ((elems[i] * 2 + 63) & ~(size_t)63);
    }
    NSMutableData* out = [NSMutableData dataWithLength:total];
    if (!out) return nil;
    uint8_t* base = (uint8_t*)out.mutableBytes;
    uint32_t cnt = 2, ver = 2;
    memcpy(base + 0, &cnt, 4);
    memcpy(base + 4, &ver, 4);
    for (int i = 0; i < 2; i++) {
        uint64_t hdr = offs[i];
        uint32_t sent = 0xDEADBEEFu, dtype_fp16 = 1;
        uint64_t sz = (uint64_t)elems[i] * 2, data_off = hdr + 64;
        memcpy(base + hdr + 0, &sent, 4);
        memcpy(base + hdr + 4, &dtype_fp16, 4);
        memcpy(base + hdr + 8, &sz, 8);
        memcpy(base + hdr + 16, &data_off, 8);
        memcpy(base + data_off, ptrs[i], (size_t)sz);
    }
    return out;
}

static NSData* make_sqrelu_mil(uint32_t M, uint32_t D, uint32_t I, float clamp_scale, const uint64_t offs[2]) {
    char buf[4096];
    const float inv_sc = (clamp_scale > 0.0f) ? (1.0f / clamp_scale) : 1.0f;
    const float sc2 = (clamp_scale > 0.0f) ? (clamp_scale * clamp_scale) : 1.0f;
    int n = snprintf(
        buf, sizeof(buf),
        "program(1.3)\n"
        "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
        "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
        "{\"coremltools-version\", \"9.0\"}})]\n{\n"
        "    func main<ios18>(tensor<fp16, [1, %u, 1, %u]> x) {\n"
        "        string pt = const()[name = string(\"pt\"), val = string(\"valid\")];\n"
        "        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"
        "        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
        "        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"
        "        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n"
        "        fp16 inv_sc = const()[name = string(\"inv_sc\"), val = fp16(%.6f)];\n"
        "        fp16 sc2 = const()[name = string(\"sc2\"), val = fp16(%.6f)];\n"
        "        tensor<fp16, [%u, %u, 1, 1]> W1 = const()[name = string(\"W1\"), val = tensor<fp16, [%u, %u, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/w.bin\"), offset = uint64(%llu)))];\n"
        "        tensor<fp16, [%u, %u, 1, 1]> W2 = const()[name = string(\"W2\"), val = tensor<fp16, [%u, %u, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/w.bin\"), offset = uint64(%llu)))];\n"
        "        tensor<fp16, [1, %u, 1, %u]> u0 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W1, x = x)[name = string(\"c1\")];\n"
        "        tensor<fp16, [1, %u, 1, %u]> us = mul(x = u0, y = inv_sc)[name = string(\"usc\")];\n"
        "        tensor<fp16, [1, %u, 1, %u]> ut = tanh(x = us)[name = string(\"uth\")];\n"
        "        tensor<fp16, [1, %u, 1, %u]> ur = relu(x = ut)[name = string(\"url\")];\n"
        "        tensor<fp16, [1, %u, 1, %u]> u2 = mul(x = ur, y = ur)[name = string(\"usq\")];\n"
        "        tensor<fp16, [1, %u, 1, %u]> act = mul(x = u2, y = sc2)[name = string(\"act\")];\n"
        "        tensor<fp16, [1, %u, 1, %u]> y = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W2, x = act)[name = string(\"c2\")];\n"
        "    } -> (y);\n}\n",
        D, M, inv_sc, sc2,
        I, D, I, D, (unsigned long long)offs[0],
        D, I, D, I, (unsigned long long)offs[1],
        I, M, I, M, I, M, I, M, I, M, I, M, D, M);
    if (n <= 0 || (size_t)n >= sizeof(buf)) return nil;
    return [NSData dataWithBytes:buf length:(size_t)n];
}

int ane_dsv41_stage_sqrelu_shared(
    AneDsv41* ctx,
    uint32_t li,
    const uint16_t* w1_f16,
    const uint16_t* w2_f16,
    float clamp_scale) {
    @autoreleasepool {
        if (!ctx || li >= ctx->max_layers || !w1_f16 || !w2_f16) return 0;
        size_t n1 = (size_t)ctx->inter * (size_t)ctx->dim;
        size_t n2 = (size_t)ctx->dim * (size_t)ctx->inter;
        uint64_t offs[2] = {0, 0};
        NSData* blob = make_milblob_v2_2(w1_f16, n1, w2_f16, n2, offs);
        NSData* mil = make_sqrelu_mil(ctx->tile_m, ctx->dim, ctx->inter, clamp_scale, offs);
        if (!blob || !mil) return 0;
        ctx->layers[li].blob_data = blob;
        ctx->layers[li].mil_data = mil;
        ctx->layers[li].staged = 1;
        return 1;
    }
}

int ane_dsv41_stage_shared(
    AneDsv41* ctx,
    uint32_t li,
    const uint16_t* w1_f16,
    const uint16_t* w3_f16,
    const uint16_t* w2_f16) {
    @autoreleasepool {
        if (!ctx || li >= ctx->max_layers || !w1_f16 || !w3_f16 || !w2_f16) return 0;
        size_t n13 = (size_t)ctx->inter * (size_t)ctx->dim;
        size_t n2 = (size_t)ctx->dim * (size_t)ctx->inter;
        uint64_t offs[3] = {0, 0, 0};
        NSData* blob = make_milblob_v2_3(w1_f16, n13, w3_f16, n13, w2_f16, n2, offs);
        NSData* mil = make_shared_mil(ctx->tile_m, ctx->dim, ctx->inter, ctx->swiglu_limit, offs);
        if (!blob || !mil) return 0;
        ctx->layers[li].blob_data = blob;
        ctx->layers[li].mil_data = mil;
        ctx->layers[li].staged = 1;
        return 1;
    }
}

static uint64_t fnv1a_bytes(uint64_t h, const void* ptr, size_t len) {
    const uint8_t* p = (const uint8_t*)ptr;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static NSString* persistent_ane_cache_root(void) {
    NSString* base = [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Caches/sushi-ane"];
    [[NSFileManager defaultManager] createDirectoryAtPath:base withIntermediateDirectories:YES attributes:nil error:nil];
    return base;
}

uint32_t ane_dsv41_compile_all(AneDsv41* ctx) {
    if (!ctx) return 0;
    @autoreleasepool {
        Class CDesc = NSClassFromString(@"_ANEInMemoryModelDescriptor");
        Class CMod = NSClassFromString(@"_ANEInMemoryModel");
        Class CReq = NSClassFromString(@"_ANERequest");
        dispatch_semaphore_t sem = dispatch_semaphore_create(4);
        dispatch_group_t grp = dispatch_group_create();
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        _Atomic uint32_t ok_count = 0;
        _Atomic uint32_t* ok_ptr = &ok_count;

        for (uint32_t li = 0; li < ctx->max_layers; li++) {
            if (!ctx->layers[li].staged) continue;
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            dispatch_group_async(grp, q, ^{
                @autoreleasepool {
                    AneLayerSlot* sl = &ctx->layers[li];
                    NSDictionary* wdict = @{@"@model_path/weights/w.bin" : @{@"offset" : @0, @"data" : sl->blob_data}};
                    id desc = ((id(*)(Class, SEL, id, id, id))objc_msgSend)(
                        CDesc, @selector(modelWithMILText:weights:optionsPlist:), sl->mil_data, wdict, nil);
                    id mdl = desc ? ((id(*)(Class, SEL, id))objc_msgSend)(
                        CMod, @selector(inMemoryModelWithDescriptor:), desc) : nil;
                    BOOL ok = NO;
                    NSError* err = nil;
                    NSString* dir = nil;
                    if (mdl) {
                        uint64_t h = 14695981039346656037ULL;
                        h = fnv1a_bytes(h, sl->mil_data.bytes, sl->mil_data.length);
                        const size_t sample_len = sl->blob_data.length < 4096 ? sl->blob_data.length : 4096;
                        h = fnv1a_bytes(h, sl->blob_data.bytes, sample_len);
                        h ^= (uint64_t)sl->blob_data.length;
                        NSString* hex = ((id(*)(id, SEL))objc_msgSend)(mdl, @selector(hexStringIdentifier));
                        NSString* cache_dir = [persistent_ane_cache_root() stringByAppendingPathComponent:
                            [NSString stringWithFormat:@"%016llx", (unsigned long long)h]];
                        dir = [NSTemporaryDirectory() stringByAppendingPathComponent:hex];
                        NSFileManager* fm = [NSFileManager defaultManager];
                        NSString* mil_path = [dir stringByAppendingPathComponent:@"model.mil"];
                        NSString* w_path = [dir stringByAppendingPathComponent:@"weights/w.bin"];
                        [fm createDirectoryAtPath:[dir stringByAppendingPathComponent:@"weights"]
                      withIntermediateDirectories:YES
                                       attributes:nil
                                            error:nil];
                        if (![fm fileExistsAtPath:mil_path]) {
                            [sl->mil_data writeToFile:mil_path atomically:YES];
                        }
                        if (![fm fileExistsAtPath:w_path]) {
                            [sl->blob_data writeToFile:w_path atomically:YES];
                        }
                        /* Also keep a symlink/marker in persistent cache for telemetry */
                        if (![fm fileExistsAtPath:cache_dir]) {
                            [fm createSymbolicLinkAtPath:cache_dir withDestinationPath:dir error:nil];
                        }
                        ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError**))objc_msgSend)(
                            mdl, @selector(compileWithQoS:options:error:), 21u, @{}, &err);
                        if (ok) {
                            ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError**))objc_msgSend)(
                                mdl, @selector(loadWithQoS:options:error:), 21u, @{}, &err);
                        }
                    }
                    if (ok) {
                        id req = ((id(*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(
                            CReq,
                            @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
                            @[ctx->in_io_obj], @[@0], @[ctx->out_io_obj], @[@0], nil, nil, @0);
                        sl->mdl = mdl;
                        sl->req = req;
                        sl->local_dir = dir;
                        sl->ready = (req != nil) ? 1 : 0;
                        if (sl->ready) atomic_fetch_add_explicit(ok_ptr, 1, memory_order_relaxed);
                    } else {
                        fprintf(stderr, "[dsv41-ane] layer %u compile/load failed: %s\n",
                                li, err ? err.localizedDescription.UTF8String : "unknown");
                        if (dir) [[NSFileManager defaultManager] removeItemAtPath:dir error:nil];
                    }
                    // Free staged CPU blobs once compiled into aned!
                    sl->mil_data = nil;
                    sl->blob_data = nil;
                    dispatch_semaphore_signal(sem);
                }
            });
        }
        dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
        return atomic_load_explicit(&ok_count, memory_order_relaxed);
    }
}

int ane_dsv41_layer_ready(const AneDsv41* ctx, uint32_t li) {
    if (!ctx || li >= ctx->max_layers) return 0;
    return ctx->layers[li].ready;
}

void ane_dsv41_submit(AneDsv41* ctx, uint32_t li, uint64_t seq) {
    if (!ctx || li >= ctx->max_layers || !ctx->layers[li].ready) {
        if (ctx && ctx->done_ev) ctx->done_ev.signaledValue = seq;
        return;
    }
    AneLayerSlot* sl = &ctx->layers[li];
    id mdl = sl->mdl;
    id req = sl->req;
    id<MTLSharedEvent> done_ev = ctx->done_ev;
    [ctx->req_ev notifyListener:ctx->listener atValue:seq block:^(id<MTLSharedEvent> ev, uint64_t val) {
        (void)ev;
        (void)val;
        @autoreleasepool {
            uint64_t t0 = mach_absolute_time();
            NSError* err = nil;
            ((BOOL(*)(id, SEL, unsigned int, id, id, NSError**))objc_msgSend)(
                mdl, @selector(evaluateWithQoS:options:request:error:), 21u, @{}, req, &err);
            uint64_t dt_ns = (mach_absolute_time() - t0) * ctx->tb.numer / ctx->tb.denom;
            atomic_fetch_add_explicit(&ctx->eval_count, 1, memory_order_relaxed);
            atomic_fetch_add_explicit(&ctx->eval_us_total, dt_ns / 1000, memory_order_relaxed);
            done_ev.signaledValue = seq;
        }
    }];
}

uint64_t ane_dsv41_eval_count(const AneDsv41* ctx) {
    return ctx ? atomic_load_explicit(&ctx->eval_count, memory_order_relaxed) : 0;
}

uint64_t ane_dsv41_eval_us_total(const AneDsv41* ctx) {
    return ctx ? atomic_load_explicit(&ctx->eval_us_total, memory_order_relaxed) : 0;
}
