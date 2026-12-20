//! Cleanroom Splash-style Apple Neural Engine (h17g/h16g) parallel shared-expert offload
//! for Mistral 5 (NemoChonk Nano 95B & Flash 422B) prefill.
//! Enabled via `SUSHI_M5_ANE=1` (`SUSHI_M5_ANE_MIN_ROWS`, default 256).
//! Overlaps `shared_experts` (w1 -> squared_relu_clamp -> w2) 100% on ANE behind GPU's
//! 512-expert routed MoE using zero-copy IOSurface <-> Cooler `wrapOwned` + `MTLSharedEvent`.
const std = @import("std");
const api = @import("../tensor/api.zig");
const mlx = @import("../mlx.zig");
const log = @import("../log.zig");
const metal_def = @import("../metal_def.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const cfg_mod = @import("mistral5_config.zig");
const w_mod = @import("mistral5_weights.zig");
const ane_k = @import("../dsv41/dsv41_ane_kernels.zig");
const fast6 = @import("../fast6_dense.zig");
const fast8 = @import("../fast8_dense.zig");

const Arr = api.Arr;
const c = @import("ane_dsv41");

fn ci(n: usize) c_int {
    return @intCast(n);
}

pub fn enabledByEnv() bool {
    const raw = std.c.getenv("SUSHI_M5_ANE") orelse return false;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (s.len == 0 or std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false")) return false;
    return true;
}

fn minRows() usize {
    if (std.c.getenv("SUSHI_M5_ANE_MIN_ROWS")) |raw| {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.fmt.parseInt(usize, s, 10)) |v| return @max(@as(usize, 64), v) else |_| {}
    }
    return 256;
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
    in_arr: Arr,
    out_arr: Arr,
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
            log.info("[m5-ane] shutdown: evals={d} avg_ms={d:.3} total_ms={d:.1}\n", .{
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

fn makeIdentityBf16(alloc: std.mem.Allocator, n: usize) !Arr {
    const buf = try alloc.alloc(u16, n * n);
    defer alloc.free(buf);
    @memset(buf, 0);
    const one_bf16: u16 = 0x3f80;
    for (0..n) |i| buf[i * n + i] = one_bf16;
    return api.newData(buf.ptr, &.{ ci(n), ci(n) }, .bfloat16);
}

/// Extract exact unrotated `[out_dim, in_dim]` FP16 weight matrix from any `DenseLin` mode.
fn extractWeightF16(alloc: std.mem.Allocator, s: mlx.mlx_stream, w: w_mod.DenseLin, eye_in: Arr, in_dim: usize, out_dim: usize) ![]u16 {
    if (w.mode == .bf16) {
        const f16_arr = try api.astype(w.weight, .float16);
        defer api.free(f16_arr);
        try mlx.check(mlx.mlx_array_eval(f16_arr));
        const raw = mlx.mlx_array_data_float16(f16_arr) orelse return error.UnsupportedAneProj;
        const src: [*]const u16 = @ptrCast(raw);
        const out = try alloc.alloc(u16, out_dim * in_dim);
        @memcpy(out, src[0 .. out_dim * in_dim]);
        return out;
    }
    const y = switch (w.mode) {
        .fast6_g1 => try fast6.linear(s, eye_in, w.weight, w.scales),
        .fast8 => try fast8.linear(s, eye_in, w.weight, w.scales),
        else => return error.UnsupportedAneProj,
    };
    defer api.free(y);
    // y is [in_dim, out_dim] BF16 where y[k, o] = W[o, k]; transpose to [out_dim, in_dim] FP16.
    const y_f16 = try api.astype(y, .float16);
    defer api.free(y_f16);
    var y_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y_t);
    const perm = [_]c_int{ 1, 0 };
    try mlx.check(mlx.mlx_transpose_axes(&y_t, y_f16, &perm, 2, s));
    var y_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y_c);
    try mlx.check(mlx.mlx_contiguous(&y_c, y_t, false, s));
    try mlx.check(mlx.mlx_array_eval(y_c));
    const raw = mlx.mlx_array_data_float16(y_c) orelse return error.UnsupportedAneProj;
    const src: [*]const u16 = @ptrCast(raw);
    const out = try alloc.alloc(u16, out_dim * in_dim);
    @memcpy(out, src[0 .. out_dim * in_dim]);
    return out;
}

pub fn initForModel(gpa: std.mem.Allocator, cfg: *const cfg_mod.Config, blocks: []const w_mod.BlockW, s: mlx.mlx_stream) void {
    if (!enabledByEnv()) return;
    if (!mlx.engine.isStream(s)) return;
    if (active_engine != null) return;
    if (blocks.len == 0) return;

    const d_in: usize = cfg.dim;
    const d_inter: usize = cfg.moe.expert_hidden_dim;
    if (d_in == 0 or d_inter == 0) return;

    const tile_m: usize = 2048;
    const io = std.Io.Threaded.global_single_threaded.io();
    const t0 = std.Io.Timestamp.now(io, .boot);

    var req_ev = mlx.engine.newSharedEvent() catch |err| {
        log.info("[m5-ane] newSharedEvent failed: {s}\n", .{@errorName(err)});
        return;
    };
    errdefer req_ev.release();
    var done_ev = mlx.engine.newSharedEvent() catch |err| {
        log.info("[m5-ane] newSharedEvent failed: {s}\n", .{@errorName(err)});
        return;
    };
    errdefer done_ev.release();

    const c_ctx = c.ane_dsv41_create(req_ev.raw, done_ev.raw, @intCast(blocks.len), @intCast(d_in), @intCast(d_inter), @intCast(tile_m), 0.0) orelse {
        log.info("[m5-ane] AppleNeuralEngine unavailable on this device\n", .{});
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
    const out_arr = mlx.engine.wrapOwned(out_ptr, &.{ ci(d_in), ci(tile_m) }, .float16, null, noopRelease);
    if (in_arr.ctx == null or out_arr.ctx == null) {
        if (in_arr.ctx != null) _ = mlx.mlx_array_free(in_arr);
        if (out_arr.ctx != null) _ = mlx.mlx_array_free(out_arr);
        c.ane_dsv41_destroy(c_ctx);
        done_ev.release();
        req_ev.release();
        return;
    }

    const scope = api.enter(s);
    defer scope.end();

    const eye_d = makeIdentityBf16(gpa, d_in) catch {
        _ = mlx.mlx_array_free(in_arr);
        _ = mlx.mlx_array_free(out_arr);
        c.ane_dsv41_destroy(c_ctx);
        done_ev.release();
        req_ev.release();
        return;
    };
    defer api.free(eye_d);
    const eye_i = makeIdentityBf16(gpa, d_inter) catch {
        _ = mlx.mlx_array_free(in_arr);
        _ = mlx.mlx_array_free(out_arr);
        c.ane_dsv41_destroy(c_ctx);
        done_ev.release();
        req_ev.release();
        return;
    };
    defer api.free(eye_i);

    var staged: usize = 0;
    for (blocks, 0..) |*blk, li| {
        if (blk.ffn != .moe) continue;
        const sh = blk.ffn.moe.shared_experts;
        const w1 = extractWeightF16(gpa, s, sh.w1, eye_d, d_in, d_inter) catch continue;
        defer gpa.free(w1);
        const w2 = extractWeightF16(gpa, s, sh.w2, eye_i, d_inter, d_in) catch continue;
        defer gpa.free(w2);
        if (c.ane_dsv41_stage_sqrelu_shared(c_ctx, @intCast(li), w1.ptr, w2.ptr, cfg.clamp_scale) != 0) staged += 1;
    }

    const ready = c.ane_dsv41_compile_all(c_ctx);
    const dt_ms = @as(f64, @floatFromInt(@max(@as(i96, 0), t0.untilNow(io, .boot).nanoseconds))) / 1e6;
    if (ready == 0) {
        log.info("[m5-ane] 0/{d} layers compiled in {d:.0} ms; ANE offload disabled\n", .{ staged, dt_ms });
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
        .n_layers = blocks.len,
    };
    active_engine = eng;
    log.info("[m5-ane] READY: {d}/{d} MoE shared-expert layers compiled in {d:.0} ms (dim={d} inter={d} tile_m={d} min_rows={d} surf={d} MB)\n", .{
        ready, staged, dt_ms, d_in, d_inter, tile_m, eng.min_rows, c.ane_dsv41_surf_bytes(c_ctx) * 2 / (1024 * 1024),
    });
}

pub fn deinitGlobal(gpa: std.mem.Allocator) void {
    if (active_engine) |eng| {
        active_engine = null;
        eng.deinit();
        gpa.destroy(eng);
    }
}

pub fn canOffload(s: mlx.mlx_stream, layer_i: usize, rows: c_int, dim_val: usize) bool {
    const eng = active_engine orelse return false;
    if (plan_api.session.mode == .dry) return false;
    if (!mlx.engine.isStream(s)) return false;
    if (layer_i >= eng.n_layers or c.ane_dsv41_layer_ready(eng.c_ctx, @intCast(layer_i)) == 0) return false;
    if (dim_val != eng.dim or rows < @as(c_int, @intCast(eng.min_rows)) or rows > @as(c_int, @intCast(eng.tile_m))) return false;
    return true;
}

/// Pack `shared_in [L, D]` BF16 into ANE IOSurface and fire asynchronous `h17g`/`h16g` ANE evaluation.
pub fn beginShared(s: mlx.mlx_stream, layer_i: usize, shared_in: Arr) !u64 {
    const eng = active_engine orelse return error.UnsupportedAneProj;
    const D = eng.dim;
    const gx_pack = ((D + 15) / 16) * 16;
    const gy_pack = ((eng.tile_m + 15) / 16) * 16;
    var pack_out: [1]Arr = undefined;
    try metal_def.launch(
        s,
        &ane_pack_in_def,
        &.{shared_in},
        &.{.{ .shape = &.{ ci(D), ci(eng.tile_m) }, .dt = .float16, .into = eng.in_arr }},
        .{ gx_pack, gy_pack, 1 },
        .{ 16, 16, 1 },
        &.{},
        &.{},
        &pack_out,
    );
    _ = mlx.mlx_array_free(pack_out[0]);

    eng.seq += 1;
    const seq = eng.seq;
    c.ane_dsv41_submit(eng.c_ctx, @intCast(layer_i), seq);
    try mlx.engine.encodeExternalSignal(eng.req_ev, seq);
    return seq;
}

/// Hardware-wait on ANE completion event and fuse `routed + ane_out` into BF16 `[L, D]`.
pub fn finishAddShared(s: mlx.mlx_stream, routed: Arr, seq: u64) !Arr {
    const eng = active_engine orelse return error.UnsupportedAneProj;
    const sh = api.getShape(routed);
    const L: usize = @intCast(sh[0]);
    const D: usize = @intCast(sh[1]);
    try mlx.engine.flushEncoderAndWaitEvent(eng.done_ev, seq);
    const gx_add = ((D + 15) / 16) * 16;
    const gy_add = ((L + 15) / 16) * 16;
    var add_out: [1]Arr = undefined;
    try metal_def.launch(
        s,
        &ane_add_out_def,
        &.{ routed, eng.out_arr },
        &.{.{ .shape = &.{ ci(L), ci(D) }, .dt = .bfloat16 }},
        .{ gx_add, gy_add, 1 },
        .{ 16, 16, 1 },
        &.{},
        &.{ .{ .name = "IT", .dt = mlx.mlx_array_dtype(routed) }, .{ .name = "OT", .dt = .bfloat16 } },
        &add_out,
    );
    return add_out[0];
}
