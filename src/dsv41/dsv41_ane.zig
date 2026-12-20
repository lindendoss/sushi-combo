//! Cleanroom Apple Neural Engine (h16g/h17g) parallel shared-expert offload for DeepSeek-V4.1 prefill.
//! Enabled per-rank via `SUSHI_DSV41_ANE=1` (e.g. on Mac 1 M4 Pro in a heterogeneous 3-Mac cluster).
//! Overlaps encoder layers `0..enc_layers` shared expert SwiGLU on ANE 100% behind GPU routed MoE
//! using zero-copy IOSurface <-> Cooler `wrapOwned` tensors and hardware `MTLSharedEvent` sync.
const std = @import("std");
const mlx = @import("../mlx.zig");
const exl3 = @import("sushi_exl3");
const log = @import("../log.zig");
const metal_def = @import("../metal_def.zig");
const sc_mod = @import("dsv41_scope.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const w_mod = @import("dsv41_weights.zig");
const cfg_mod = @import("dsv41_config.zig");
const ane_k = @import("dsv41_ane_kernels.zig");

const A = mlx.mlx_array;
const Scope = sc_mod.Scope;
const Layer = w_mod.Layer;
const Config = cfg_mod.Config;

const c = @import("ane_dsv41");

fn ci(n: usize) c_int {
    return @intCast(n);
}

fn dim(a: A, axis: usize) usize {
    return @intCast(mlx.getShape(a)[axis]);
}

/// Returns true when `SUSHI_DSV41_ANE` is explicitly enabled (`1`, `on`, `true`, `shared`).
pub fn enabledByEnv() bool {
    const raw = std.c.getenv("SUSHI_DSV41_ANE") orelse return false;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (s.len == 0 or std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false")) return false;
    return true;
}

/// Minimum prefill row count to trigger ANE shared-expert offload (default 512; override via `SUSHI_DSV41_ANE_MIN_ROWS`).
fn minRows() usize {
    if (std.c.getenv("SUSHI_DSV41_ANE_MIN_ROWS")) |raw| {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.fmt.parseInt(usize, s, 10)) |v| return @max(@as(usize, 64), v) else |_| {}
    }
    return 512;
}

fn noopRelease(_: ?*anyopaque) callconv(.c) void {}

var ane_pack_in_def = metal_def.Def{
    .name = "dsv41_ane_pack_in",
    .ins = &.{"x"},
    .outs = &.{"dst"},
    .source = ane_k.ANE_PACK_IN_SOURCE,
};

var ane_add_out_def = metal_def.Def{
    .name = "dsv41_ane_add_out",
    .ins = &.{ "routed", "ane_out" },
    .outs = &.{"out"},
    .source = ane_k.ANE_ADD_OUT_SOURCE,
};

pub const Engine = struct {
    c_ctx: *c.AneDsv41,
    s: mlx.mlx_stream,
    req_ev: mlx.engine.SharedEvent,
    done_ev: mlx.engine.SharedEvent,
    in_arr: A,
    out_arr: A,
    dim: usize,
    inter: usize,
    tile_m: usize,
    min_rows: usize,
    n_layers: usize,
    seq: u64 = 0,

    pub fn deinit(self: *Engine) void {
        const cnt = c.ane_dsv41_eval_count(self.c_ctx);
        const us = c.ane_dsv41_eval_us_total(self.c_ctx);
        if (cnt > 0) {
            log.info("[dsv41-ane] shutdown: evals={d} avg_ms={d:.3} total_ms={d:.1}\n", .{
                cnt,
                @as(f64, @floatFromInt(us)) / @as(f64, @floatFromInt(cnt)) / 1000.0,
                @as(f64, @floatFromInt(us)) / 1000.0,
            });
        }
        _ = mlx.mlx_synchronize(self.s);
        _ = mlx.mlx_array_free(self.in_arr);
        _ = mlx.mlx_array_free(self.out_arr);
        c.ane_dsv41_destroy(self.c_ctx);
        self.req_ev.release();
        self.done_ev.release();
    }
};

var active_engine: ?*Engine = null;

fn decodeProjToF16Transposed(alloc: std.mem.Allocator, q: w_mod.Stq) ![]u16 {
    if (q.p.columns != null) return error.UnsupportedAneProj;
    const tsh = mlx.getShape(q.p.trellis);
    if (tsh.len != 4 or tsh[0] != 1) return error.UnsupportedAneProj;
    const in_dim: usize = @as(usize, @intCast(tsh[1])) * 16;
    const out_dim: usize = @as(usize, @intCast(tsh[2])) * 16;
    const n: u32 = @intCast(tsh[3]);
    try mlx.check(mlx.mlx_array_eval(q.p.trellis));
    try mlx.check(mlx.mlx_array_eval(q.p.suh));
    try mlx.check(mlx.mlx_array_eval(q.p.svh));
    const words_ptr = mlx.mlx_array_data_uint16(q.p.trellis) orelse return error.UnsupportedAneProj;
    const suh_ptr: [*]const u16 = @ptrCast(mlx.mlx_array_data_float16(q.p.suh) orelse return error.UnsupportedAneProj);
    const svh_ptr: [*]const u16 = @ptrCast(mlx.mlx_array_data_float16(q.p.svh) orelse return error.UnsupportedAneProj);
    const words_len = (in_dim / 16) * (out_dim / 16) * n;
    const dense_f32 = try alloc.alloc(f32, in_dim * out_dim);
    defer alloc.free(dense_f32);
    try exl3.linear.decodeDense(alloc, words_ptr[0..words_len], suh_ptr[0..in_dim], svh_ptr[0..out_dim], in_dim, out_dim, n, q.dec, dense_f32);
    // decodeDense writes [in_dim, out_dim]; ANE conv1x1 weight expects [out_dim, in_dim] FP16.
    const out_f16 = try alloc.alloc(u16, out_dim * in_dim);
    for (0..in_dim) |k| {
        const src_row = dense_f32[k * out_dim ..][0..out_dim];
        for (0..out_dim) |o| {
            out_f16[o * in_dim + k] = @bitCast(@as(f16, @floatCast(src_row[o])));
        }
    }
    return out_f16;
}

/// Initializes the cleanroom ANE shared-expert offload engine for encoder layers `0..enc_end`
/// when `SUSHI_DSV41_ANE=1` and Cooler Metal stream is active.
pub fn initForModel(gpa: std.mem.Allocator, cfg: *const Config, layers: []const Layer, ced_split: ?usize, s: mlx.mlx_stream) void {
    if (!enabledByEnv()) return;
    if (!mlx.engine.isStream(s)) return;
    if (active_engine != null) return;

    const enc_end: usize = @min(layers.len, ced_split orelse @min(layers.len, 20));
    if (enc_end == 0) return;
    const q0 = layers[0].shared[0].stq orelse return;
    const q2 = layers[0].shared[2].stq orelse return;
    const tsh0 = mlx.getShape(q0.p.trellis);
    const tsh2 = mlx.getShape(q2.p.trellis);
    if (tsh0.len != 4 or tsh2.len != 4 or tsh0[0] != 1 or tsh2[0] != 1) return;
    const d_in: usize = @as(usize, @intCast(tsh0[1])) * 16;
    const d_inter: usize = @as(usize, @intCast(tsh0[2])) * 16;
    const d_out: usize = @as(usize, @intCast(tsh2[2])) * 16;
    if (d_in != cfg.dim or d_out != cfg.dim or d_inter == 0) return;

    const tile_m: usize = 1024;
    const io = std.Io.Threaded.global_single_threaded.io();
    const t0 = std.Io.Timestamp.now(io, .boot);

    var req_ev = mlx.engine.newSharedEvent() catch |err| {
        log.info("[dsv41-ane] newSharedEvent failed: {s}\n", .{@errorName(err)});
        return;
    };
    errdefer req_ev.release();
    var done_ev = mlx.engine.newSharedEvent() catch |err| {
        log.info("[dsv41-ane] newSharedEvent failed: {s}\n", .{@errorName(err)});
        return;
    };
    errdefer done_ev.release();

    const c_ctx = c.ane_dsv41_create(req_ev.raw, done_ev.raw, @intCast(enc_end), @intCast(d_in), @intCast(d_inter), @intCast(tile_m), cfg.swiglu_limit) orelse {
        log.info("[dsv41-ane] AppleNeuralEngine unavailable on this device\n", .{});
        done_ev.release();
        req_ev.release();
        return;
    };

    const in_ptr: [*]u8 = @ptrCast(c.ane_dsv41_in_ptr(c_ctx) orelse {
        c.ane_dsv41_destroy(c_ctx);
        done_ev.release();
        req_ev.release();
        return;
    });
    const out_ptr: [*]u8 = @ptrCast(c.ane_dsv41_out_ptr(c_ctx) orelse {
        c.ane_dsv41_destroy(c_ctx);
        done_ev.release();
        req_ev.release();
        return;
    });

    const in_arr = mlx.engine.wrapOwned(in_ptr, &.{ ci(d_in), ci(tile_m) }, .float16, null, noopRelease);
    if (in_arr.ctx == null) {
        log.info("[dsv41-ane] wrapOwned(in) failed\n", .{});
        c.ane_dsv41_destroy(c_ctx);
        done_ev.release();
        req_ev.release();
        return;
    }
    const out_arr = mlx.engine.wrapOwned(out_ptr, &.{ ci(d_in), ci(tile_m) }, .float16, null, noopRelease);
    if (out_arr.ctx == null) {
        log.info("[dsv41-ane] wrapOwned(out) failed\n", .{});
        _ = mlx.mlx_array_free(in_arr);
        c.ane_dsv41_destroy(c_ctx);
        done_ev.release();
        req_ev.release();
        return;
    }

    var staged: usize = 0;
    for (0..enc_end) |li| {
        const s0 = layers[li].shared[0].stq orelse continue;
        const s1 = layers[li].shared[1].stq orelse continue;
        const s2 = layers[li].shared[2].stq orelse continue;
        const w1 = decodeProjToF16Transposed(gpa, s0) catch continue;
        defer gpa.free(w1);
        const w3 = decodeProjToF16Transposed(gpa, s1) catch continue;
        defer gpa.free(w3);
        const w2 = decodeProjToF16Transposed(gpa, s2) catch continue;
        defer gpa.free(w2);
        if (c.ane_dsv41_stage_shared(c_ctx, @intCast(li), w1.ptr, w3.ptr, w2.ptr) != 0) staged += 1;
    }

    const ready = c.ane_dsv41_compile_all(c_ctx);
    const dt_ms = @as(f64, @floatFromInt(@max(@as(i96, 0), t0.untilNow(io, .boot).nanoseconds))) / 1e6;
    if (ready == 0) {
        log.info("[dsv41-ane] 0/{d} layers compiled in {d:.0} ms; ANE offload disabled\n", .{ staged, dt_ms });
        _ = mlx.mlx_array_free(in_arr);
        _ = mlx.mlx_array_free(out_arr);
        c.ane_dsv41_destroy(c_ctx);
        done_ev.release();
        req_ev.release();
        return;
    }

    const eng = gpa.create(Engine) catch {
        _ = mlx.mlx_array_free(in_arr);
        _ = mlx.mlx_array_free(out_arr);
        c.ane_dsv41_destroy(c_ctx);
        done_ev.release();
        req_ev.release();
        return;
    };
    eng.* = .{
        .c_ctx = c_ctx,
        .s = s,
        .req_ev = req_ev,
        .done_ev = done_ev,
        .in_arr = in_arr,
        .out_arr = out_arr,
        .dim = d_in,
        .inter = d_inter,
        .tile_m = tile_m,
        .min_rows = minRows(),
        .n_layers = enc_end,
    };
    active_engine = eng;
    log.info("[dsv41-ane] READY: {d}/{d} encoder shared-expert layers compiled in {d:.0} ms (dim={d} inter={d} tile_m={d} min_rows={d} surf={d} MB)\n", .{
        ready, enc_end, dt_ms, d_in, d_inter, tile_m, eng.min_rows, c.ane_dsv41_surf_bytes(c_ctx) * 2 / (1024 * 1024),
    });
}

pub fn deinitGlobal(gpa: std.mem.Allocator) void {
    if (active_engine) |eng| {
        active_engine = null;
        eng.deinit();
        gpa.destroy(eng);
    }
}

/// Runs layer `li`'s shared expert on ANE overlapped 100% behind GPU routed-only `moePrefillEarly`.
/// Returns null if ANE offload is inactive or not applicable for this layer/width.
pub fn trySharedOverlap(
    sc: *Scope,
    sl: w_mod.SharedLayer,
    limit: c_int,
    rb: *const exl3.Ragged,
    x: A,
    flat: A,
    scores: A,
    k: c_int,
    early: ?*exl3.rate_groups.EarlyPlanes,
) !?A {
    const eng = active_engine orelse return null;
    if (plan_api.session.mode == .dry) return null;
    if (!mlx.engine.isStream(sc.s)) return null;
    if (sl.tap != null or w_mod.sharedLora(sl.ly)) return null;
    if (sl.li >= eng.n_layers or c.ane_dsv41_layer_ready(eng.c_ctx, @intCast(sl.li)) == 0) return null;
    const L = dim(x, 0);
    const D = dim(x, 1);
    if (D != eng.dim or L < eng.min_rows or L > eng.tile_m) return null;
    if (mlx.mlx_array_dtype(x) != .bfloat16) return null;

    // 1. Pack BF16 [L, D] -> FP16 [D, tile_m] directly into ANE's zero-copy IOSurface.
    const gx_pack = ((D + 15) / 16) * 16;
    const gy_pack = ((eng.tile_m + 15) / 16) * 16;
    var pack_out: [1]A = undefined;
    try metal_def.launch(
        sc.s,
        &ane_pack_in_def,
        &.{x},
        &.{.{ .shape = &.{ ci(D), ci(eng.tile_m) }, .dt = .float16, .into = eng.in_arr }},
        .{ gx_pack, gy_pack, 1 },
        .{ 16, 16, 1 },
        &.{},
        &.{},
        &pack_out,
    );
    _ = mlx.mlx_array_free(pack_out[0]);

    // 2. Register ANE event listener for req_ev == seq, then commit pack CB with hardware GPU->ANE signal.
    eng.seq += 1;
    const seq = eng.seq;
    c.ane_dsv41_submit(eng.c_ctx, @intCast(sl.li), seq);
    try mlx.engine.encodeExternalSignal(eng.req_ev, seq);

    // 3. Run routed-only MoE on GPU while ANE computes shared expert in parallel!
    const routed = try sc.keep(try exl3.rate_groups.moePrefillEarly(sc.s, x, rb, flat, scores, k, limit, early));

    // 4. Hardware GPU wait on ANE completion event (already finished while routed MoE ran!) and add!
    try mlx.engine.flushEncoderAndWaitEvent(eng.done_ev, seq);
    const out_dt: mlx.mlx_dtype = if (sl.act == .bfloat16) .bfloat16 else .float32;
    const gx_add = ((D + 15) / 16) * 16;
    const gy_add = ((L + 15) / 16) * 16;
    var add_out: [1]A = undefined;
    try metal_def.launch(
        sc.s,
        &ane_add_out_def,
        &.{ routed, eng.out_arr },
        &.{.{ .shape = &.{ ci(L), ci(D) }, .dt = out_dt }},
        .{ gx_add, gy_add, 1 },
        .{ 16, 16, 1 },
        &.{},
        &.{ .{ .name = "IT", .dt = mlx.mlx_array_dtype(routed) }, .{ .name = "OT", .dt = out_dt } },
        &add_out,
    );
    return try sc.keep(add_out[0]);
}
