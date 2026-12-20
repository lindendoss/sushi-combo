//! Frankenstein Fabric 4b: Raw Apple Silicon AMX_FMA16 (op=15) 3rd-Fabric Split `wo_b` Prefill Engine.
//! Enabled per-rank via `SUSHI_DSV41_AMX_COLS=<N>` (multiple of 128, e.g. 1024, 1536, 2048).
//! Splits DeepSeek-V4.1's `wo_b` (`O_proj`, out_dim=5120) across:
//!   - GPU EXL3 native TileView `[0 .. 5120 - amx_cols]`
//!   - CPU P-core raw `AMX_FMA16` `[5120 - amx_cols .. 5120]`
//! running concurrently behind zero-copy `wrapOwned` buffers and hardware `MTLSharedEvent` sync.
const std = @import("std");
const mlx = @import("../mlx.zig");
const api = @import("../tensor/api.zig");
const exl3 = @import("sushi_exl3");
const log = @import("../log.zig");
const sc_mod = @import("dsv41_scope.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const w_mod = @import("dsv41_weights.zig");
const cfg_mod = @import("dsv41_config.zig");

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

/// Number of output columns offloaded to CPU AMX (`SUSHI_DSV41_AMX_COLS`, default 0 = off).
/// Must be a multiple of 128 and strictly less than `out_dim`.
pub fn amxColsFromEnv() usize {
    const raw = std.c.getenv("SUSHI_DSV41_AMX_COLS") orelse return 0;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (s.len == 0) return 0;
    const v = std.fmt.parseInt(usize, s, 10) catch return 0;
    return v;
}

/// Minimum prefill row count to trigger AMX split `wo_b` (default 256; override via `SUSHI_DSV41_AMX_MIN_ROWS`).
fn minRows() usize {
    if (std.c.getenv("SUSHI_DSV41_AMX_MIN_ROWS")) |raw| {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.fmt.parseInt(usize, s, 10)) |v| return @max(@as(usize, 64), v) else |_| {}
    }
    return 256;
}

fn noopRelease(_: ?*anyopaque) callconv(.c) void {}

pub const Engine = struct {
    c_ctx: *c.AmxGemm,
    s: mlx.mlx_stream,
    req_ev: mlx.engine.SharedEvent,
    done_ev: mlx.engine.SharedEvent,
    in_arr: A,
    out_arr: A,
    gpu_svh: []A,
    in_dim: usize,
    out_dim: usize,
    gpu_cols: usize,
    amx_cols: usize,
    max_rows: usize,
    min_rows: usize,
    n_layers: usize,
    seq: u64 = 0,

    pub fn deinit(self: *Engine, gpa: std.mem.Allocator) void {
        const cnt = c.amx_gemm_eval_count(self.c_ctx);
        const us = c.amx_gemm_eval_us_total(self.c_ctx);
        if (cnt > 0) {
            log.info("[dsv41-amx] shutdown: evals={d} avg_ms={d:.3} total_ms={d:.1}\n", .{
                cnt,
                @as(f64, @floatFromInt(us)) / @as(f64, @floatFromInt(cnt)) / 1000.0,
                @as(f64, @floatFromInt(us)) / 1000.0,
            });
        }
        _ = mlx.mlx_synchronize(self.s);
        for (self.gpu_svh) |sv| {
            if (sv.ctx != null) _ = mlx.mlx_array_free(sv);
        }
        gpa.free(self.gpu_svh);
        _ = mlx.mlx_array_free(self.in_arr);
        _ = mlx.mlx_array_free(self.out_arr);
        c.amx_gemm_destroy(self.c_ctx);
        self.req_ev.release();
        self.done_ev.release();
    }
};

var active_engine: ?*Engine = null;

fn decodeTrailingColsToF16Transposed(alloc: std.mem.Allocator, q: w_mod.Stq, gpu_cols: usize, amx_cols: usize) ![]u16 {
    if (q.p.columns != null) return error.UnsupportedAmxProj;
    const tsh = mlx.getShape(q.p.trellis);
    if (tsh.len != 4 or tsh[0] != 1) return error.UnsupportedAmxProj;
    const in_dim: usize = @as(usize, @intCast(tsh[1])) * 16;
    const out_dim: usize = @as(usize, @intCast(tsh[2])) * 16;
    if (gpu_cols + amx_cols != out_dim) return error.UnsupportedAmxProj;
    const n: u32 = @intCast(tsh[3]);
    try mlx.check(mlx.mlx_array_eval(q.p.trellis));
    try mlx.check(mlx.mlx_array_eval(q.p.suh));
    try mlx.check(mlx.mlx_array_eval(q.p.svh));
    const words_ptr = mlx.mlx_array_data_uint16(q.p.trellis) orelse return error.UnsupportedAmxProj;
    const suh_ptr: [*]const u16 = @ptrCast(mlx.mlx_array_data_float16(q.p.suh) orelse return error.UnsupportedAmxProj);
    const svh_ptr: [*]const u16 = @ptrCast(mlx.mlx_array_data_float16(q.p.svh) orelse return error.UnsupportedAmxProj);
    const words_len = (in_dim / 16) * (out_dim / 16) * n;
    const dense_f32 = try alloc.alloc(f32, in_dim * out_dim);
    defer alloc.free(dense_f32);
    try exl3.linear.decodeDense(alloc, words_ptr[0..words_len], suh_ptr[0..in_dim], svh_ptr[0..out_dim], in_dim, out_dim, n, q.dec, dense_f32);
    // decodeDense writes [in_dim, out_dim]; AMX expects [amx_cols, in_dim] FP16 for trailing columns [gpu_cols .. out_dim].
    const out_f16 = try alloc.alloc(u16, amx_cols * in_dim);
    for (0..in_dim) |k| {
        const src_row = dense_f32[k * out_dim + gpu_cols ..][0..amx_cols];
        for (0..amx_cols) |o| {
            out_f16[o * in_dim + k] = @bitCast(@as(f16, @floatCast(src_row[o])));
        }
    }
    return out_f16;
}

fn sliceSvhGpu(s: mlx.mlx_stream, svh: A, gpu_cols: usize) !A {
    const sh = mlx.getShape(svh);
    var view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(view);
    if (sh.len == 2) {
        const start = [_]c_int{ 0, 0 };
        const stop = [_]c_int{ sh[0], ci(gpu_cols) };
        const step = [_]c_int{ 1, 1 };
        try mlx.check(mlx.mlx_slice(&view, svh, &start, 2, &stop, 2, &step, 2, s));
    } else if (sh.len == 1) {
        const start = [_]c_int{0};
        const stop = [_]c_int{ci(gpu_cols)};
        const step = [_]c_int{1};
        try mlx.check(mlx.mlx_slice(&view, svh, &start, 1, &stop, 1, &step, 1, s));
    } else {
        return error.UnsupportedAmxProj;
    }
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_contiguous(&out, view, false, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

/// Initializes the Frankenstein Fabric 4b AMX_FMA16 split `wo_b` engine for encoder layers `0..enc_end`.
pub fn initForModel(gpa: std.mem.Allocator, cfg: *const Config, layers: []const Layer, ced_split: ?usize, s: mlx.mlx_stream) void {
    _ = cfg;
    const amx_cols = amxColsFromEnv();
    if (amx_cols == 0) return;
    if (!mlx.engine.isStream(s)) return;
    if (active_engine != null) return;

    const enc_end: usize = @min(layers.len, ced_split orelse @min(layers.len, 20));
    if (enc_end == 0) return;
    const q0 = layers[0].wo_b.stq orelse return;
    if (q0.p.columns != null) return;
    const tsh0 = mlx.getShape(q0.p.trellis);
    if (tsh0.len != 4 or tsh0[0] != 1) return;
    const in_dim: usize = @as(usize, @intCast(tsh0[1])) * 16;
    const out_dim: usize = @as(usize, @intCast(tsh0[2])) * 16;
    if (amx_cols >= out_dim or (amx_cols % 128) != 0 or ((out_dim - amx_cols) % 128) != 0 or (in_dim % 128) != 0) {
        log.info("[dsv41-amx] invalid SUSHI_DSV41_AMX_COLS={d} for wo_b [{d}x{d}] (must be multiple of 128 < out_dim)\n", .{ amx_cols, in_dim, out_dim });
        return;
    }
    const gpu_cols = out_dim - amx_cols;
    const max_rows: usize = 1024;

    const io = std.Io.Threaded.global_single_threaded.io();
    const t0 = std.Io.Timestamp.now(io, .boot);

    var req_ev = mlx.engine.newSharedEvent() catch |err| {
        log.info("[dsv41-amx] newSharedEvent failed: {s}\n", .{@errorName(err)});
        return;
    };
    errdefer req_ev.release();
    var done_ev = mlx.engine.newSharedEvent() catch |err| {
        log.info("[dsv41-amx] newSharedEvent failed: {s}\n", .{@errorName(err)});
        return;
    };
    errdefer done_ev.release();

    const c_ctx = c.amx_gemm_create(req_ev.raw, done_ev.raw, @intCast(enc_end), @intCast(in_dim), @intCast(amx_cols), @intCast(max_rows)) orelse {
        log.info("[dsv41-amx] amx_gemm_create failed\n", .{});
        done_ev.release();
        req_ev.release();
        return;
    };

    const in_ptr: [*]u8 = @ptrCast(c.amx_gemm_in_ptr(c_ctx) orelse {
        c.amx_gemm_destroy(c_ctx);
        done_ev.release();
        req_ev.release();
        return;
    });
    const out_ptr: [*]u8 = @ptrCast(c.amx_gemm_out_ptr(c_ctx) orelse {
        c.amx_gemm_destroy(c_ctx);
        done_ev.release();
        req_ev.release();
        return;
    });

    const in_arr = mlx.engine.wrapOwned(in_ptr, &.{ ci(max_rows), ci(in_dim) }, .bfloat16, null, noopRelease);
    if (in_arr.ctx == null) {
        log.info("[dsv41-amx] wrapOwned(in) failed\n", .{});
        c.amx_gemm_destroy(c_ctx);
        done_ev.release();
        req_ev.release();
        return;
    }
    const out_arr = mlx.engine.wrapOwned(out_ptr, &.{ ci(max_rows), ci(amx_cols) }, .bfloat16, null, noopRelease);
    if (out_arr.ctx == null) {
        log.info("[dsv41-amx] wrapOwned(out) failed\n", .{});
        _ = mlx.mlx_array_free(in_arr);
        c.amx_gemm_destroy(c_ctx);
        done_ev.release();
        req_ev.release();
        return;
    }

    const gpu_svh = gpa.alloc(A, enc_end) catch {
        _ = mlx.mlx_array_free(in_arr);
        _ = mlx.mlx_array_free(out_arr);
        c.amx_gemm_destroy(c_ctx);
        done_ev.release();
        req_ev.release();
        return;
    };
    @memset(gpu_svh, mlx.mlx_array_new());

    var staged: usize = 0;
    for (0..enc_end) |li| {
        const qb = layers[li].wo_b.stq orelse continue;
        if (qb.p.columns != null) continue;
        const w_f16 = decodeTrailingColsToF16Transposed(gpa, qb, gpu_cols, amx_cols) catch continue;
        defer gpa.free(w_f16);
        const sv = sliceSvhGpu(s, qb.p.svh, gpu_cols) catch continue;
        if (c.amx_gemm_stage_weight(c_ctx, @intCast(li), w_f16.ptr) != 0) {
            gpu_svh[li] = sv;
            staged += 1;
        } else {
            _ = mlx.mlx_array_free(sv);
        }
    }

    const dt_ms = @as(f64, @floatFromInt(@max(@as(i96, 0), t0.untilNow(io, .boot).nanoseconds))) / 1e6;
    if (staged == 0) {
        for (gpu_svh) |sv| if (sv.ctx != null) {
            _ = mlx.mlx_array_free(sv);
        };
        gpa.free(gpu_svh);
        _ = mlx.mlx_array_free(in_arr);
        _ = mlx.mlx_array_free(out_arr);
        c.amx_gemm_destroy(c_ctx);
        done_ev.release();
        req_ev.release();
        return;
    }

    const eng = gpa.create(Engine) catch {
        for (gpu_svh) |sv| if (sv.ctx != null) {
            _ = mlx.mlx_array_free(sv);
        };
        gpa.free(gpu_svh);
        _ = mlx.mlx_array_free(in_arr);
        _ = mlx.mlx_array_free(out_arr);
        c.amx_gemm_destroy(c_ctx);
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
        .gpu_svh = gpu_svh,
        .in_dim = in_dim,
        .out_dim = out_dim,
        .gpu_cols = gpu_cols,
        .amx_cols = amx_cols,
        .max_rows = max_rows,
        .min_rows = minRows(),
        .n_layers = enc_end,
    };
    active_engine = eng;
    const w_mb = (@as(usize, staged) * amx_cols * in_dim * 2) / (1024 * 1024);
    log.info("[dsv41-amx] READY: {d}/{d} encoder wo_b layers staged in {d:.0} ms (in={d} gpu_cols={d} amx_cols={d} min_rows={d} weights={d} MB)\n", .{
        staged, enc_end, dt_ms, in_dim, gpu_cols, amx_cols, eng.min_rows, w_mb,
    });
}

pub fn deinitGlobal(gpa: std.mem.Allocator) void {
    if (active_engine) |eng| {
        active_engine = null;
        eng.deinit(gpa);
        gpa.destroy(eng);
    }
}

/// Runs layer `li`'s `wo_b` (`O_proj`) split across GPU `[0..gpu_cols]` and CPU AMX_FMA16 `[gpu_cols..out_dim]`.
/// Returns null if AMX offload is inactive or not applicable for this layer/width.
pub fn trySplitWoB(sc: *Scope, li: usize, wo_b: w_mod.Lin, mid: A) !?A {
    const eng = active_engine orelse return null;
    if (plan_api.session.mode == .dry) return null;
    if (!mlx.engine.isStream(sc.s)) return null;
    if (li >= eng.n_layers or c.amx_gemm_layer_ready(eng.c_ctx, @intCast(li)) == 0) return null;
    if (eng.gpu_svh[li].ctx == null) return null;
    const qb = wo_b.stq orelse return null;
    if (qb.p.columns != null) return null;
    const sh = mlx.getShape(mid);
    if (sh.len != 2 or mlx.mlx_array_dtype(mid) != .bfloat16) return null;
    const L: usize = @intCast(sh[0]);
    const K: usize = @intCast(sh[1]);
    if (K != eng.in_dim or L < eng.min_rows or L > eng.max_rows) return null;

    // 1. Copy GPU activations `mid` [L, K] BF16 into AMX's zero-copy shared buffer.
    const in_dst = try sc.slice(eng.in_arr, 0, 0, L);
    try api.copyInto(in_dst, mid);

    // 2. Arm AMX listener on req_ev == seq, then signal GPU->CPU immediately.
    eng.seq += 1;
    const seq = eng.seq;
    c.amx_gemm_submit(eng.c_ctx, @intCast(li), @intCast(L), seq);
    try mlx.engine.encodeExternalSignal(eng.req_ev, seq);

    // 3. Run GPU EXL3 slice [0 .. gpu_cols] concurrently while CPU P-cores run AMX_FMA16!
    var p_gpu = qb.p;
    p_gpu.svh = eng.gpu_svh[li];
    p_gpu.columns = .{
        .it_lo = 0,
        .ot_lo = 0,
        .it = ci(eng.in_dim / 16),
        .ot = ci(eng.gpu_cols / 16),
    };
    const gpu_out = try sc.keep(try exl3.linear.linearWith(sc.s, mid, p_gpu, qb.dec, .{
        .rows = sc.rows,
        .decoded_billed = true,
        .decoded_max_weights = 1 << 26,
    }));

    // 4. Hardware GPU wait on AMX completion event, then concat [L, gpu_cols] + [L, amx_cols] -> [L, out_dim].
    try mlx.engine.flushEncoderAndWaitEvent(eng.done_ev, seq);
    const amx_out = try sc.slice(eng.out_arr, 0, 0, L);
    return try sc.concat(&.{ gpu_out, amx_out }, 1);
}
