//! Mistral 5 DFlash2 block-diffusion drafter + E.T. Jaynes Bayesian speculative controller.
//! Merges Sushi v1.11.1 Cooler execution, TensorFold's 5L DFlash2 (DynConv + CandidateSelector + NoPE),
//! and Jaynes Ch. 2 & Ch. 6 forgetting Beta-Binomial adaptive depth k* with zero-loss target verification.
const std = @import("std");
const api = @import("../tensor/api.zig");
const mlx = @import("../mlx.zig");
const log = @import("../log.zig");
const dflash_mod = @import("../dflash.zig");
const sampler = @import("../sampler.zig");
const spec = @import("../spec_commit.zig");
const fwd = @import("mistral5_forward.zig");
const mtp = @import("mistral5_mtp.zig");
const model_mod = @import("mistral5_model.zig");
const shortlist = @import("mistral5_shortlist.zig");

const Arr = api.Arr;
const Model = model_mod.Model;
const Request = model_mod.Request;

pub const max_taps: usize = 8;

/// E.T. Jaynes (Ch. 2 & Ch. 6) forgetting Beta-Binomial speculative depth controller.
/// Tracks non-stationary token acceptance theta_hat = alpha / (alpha + beta), calibrates
/// per-slot drafter probabilities p_cal_j = 0.85 * p_j + 0.15 * theta_hat, and selects
/// k* = argmax_{k in 0..K} E[tokens(k)] / T_verify(k), triggering fast B=1 verify bypass when k* == 0.
pub const BayesianSpecController = struct {
    alpha: f32 = 2.8,
    beta: f32 = 1.2,
    gamma: f32 = 0.88,
    plain_ms: f32 = 18.2,
    draft_ms: f32 = 2.2,
    step_ms: f32 = 2.6,
    rounds: u64 = 0,
    bypasses: u64 = 0,
    total_drafted: u64 = 0,
    total_accepted: u64 = 0,
    last_k_star: usize = 0,

    pub fn thetaHat(self: *const BayesianSpecController) f32 {
        return self.alpha / (self.alpha + self.beta);
    }

    pub fn calibrate(self: *const BayesianSpecController, raw_p: f32) f32 {
        const p = std.math.clamp(raw_p, 1e-4, 1.0 - 1e-4);
        return std.math.clamp(0.85 * p + 0.15 * self.thetaHat(), 1e-4, 1.0 - 1e-4);
    }

    pub fn chooseK(self: *BayesianSpecController, raw_probs: []const f32) usize {
        var best_k: usize = 0;
        var best_rate: f32 = 1.0 / @max(self.plain_ms, 0.5);
        var surv: f32 = 1.0;
        var expected_tokens: f32 = 1.0;
        for (raw_probs, 0..) |rp, i| {
            surv *= self.calibrate(rp);
            expected_tokens += surv;
            const k = i + 1;
            const t_k = self.draft_ms + self.plain_ms + @as(f32, @floatFromInt(k)) * self.step_ms;
            const rate = expected_tokens / @max(t_k, 0.5);
            if (rate > best_rate) {
                best_rate = rate;
                best_k = k;
            }
        }
        if (best_k == 0) self.bypasses += 1;
        self.last_k_star = best_k;
        return best_k;
    }

    pub fn observe(self: *BayesianSpecController, drafted: usize, accepted: usize) void {
        if (drafted == 0) return;
        const acc_f: f32 = @floatFromInt(accepted);
        // Chain-rule Bernoulli likelihood: `accepted` successes + 1 failure iff mismatch occurred.
        const rej_f: f32 = if (accepted < drafted) 1.0 else 0.0;
        self.alpha = @max(self.gamma * self.alpha + acc_f, 0.5);
        self.beta = @max(self.gamma * self.beta + rej_f, 0.5);
        self.rounds += 1;
        self.total_drafted += drafted;
        self.total_accepted += accepted;
        if (statsEnvOn() and (self.rounds == 1 or self.rounds % 25 == 0)) {
            const avg_acc = @as(f64, @floatFromInt(self.total_accepted)) / @as(f64, @floatFromInt(self.rounds));
            log.info("[m5-dflash-jaynes] rounds={d} theta_hat={d:.3} last_k*={d} bypasses={d} avg_accept={d:.2} tok/rd (mean_commit={d:.2})\n", .{
                self.rounds,
                self.thetaHat(),
                self.last_k_star,
                self.bypasses,
                avg_acc,
                1.0 + avg_acc,
            });
        }
    }
};

fn statsEnvOn() bool {
    const v = std.c.getenv("SUSHI_M5_DFLASH_STATS") orelse return true;
    return v[0] != 0 and v[0] != '0';
}

pub fn tapModeFromEnv() fwd.TapMode {
    const raw = std.c.getenv("SUSHI_M5_DFLASH_TAP") orelse return .next_attn_read;
    const s = std.mem.span(raw);
    if (std.mem.eql(u8, s, "readout_norm") or std.mem.eql(u8, s, "norm")) return .readout_norm;
    if (std.mem.eql(u8, s, "readout_unnorm") or std.mem.eql(u8, s, "unnorm")) return .readout_unnorm;
    if (std.mem.eql(u8, s, "next_attn") or std.mem.eql(u8, s, "next_attn_read")) return .next_attn_read;
    if (std.mem.eql(u8, s, "stream0")) return .stream0;
    return .next_attn_read;
}

const HeadMode = enum { shortlist, pick, full };

fn headModeFromEnv() HeadMode {
    const raw = std.c.getenv("SUSHI_M5_DFLASH_HEAD") orelse return .shortlist;
    const s = std.mem.span(raw);
    if (std.mem.eql(u8, s, "pick") or std.mem.eql(u8, s, "argmax")) return .pick;
    if (std.mem.eql(u8, s, "full")) return .full;
    return .shortlist;
}

pub fn jaynesTruncEnabled() bool {
    const raw = std.c.getenv("SUSHI_M5_DFLASH_JAYNES_TRUNC") orelse return false;
    return raw[0] != 0 and raw[0] != '0';
}

/// Per-request DFlash2 state owned by `mistral5_model.Request`.
pub const ReqState = struct {
    ctx: ?dflash_mod.DflashCtx = null,
    tap_out: [max_taps]Arr = @splat(api.none),
    verify_taps: [max_taps]Arr = @splat(api.none),
    tap_hook: fwd.DflashTap = .{ .ids = &.{}, .out = &.{} },
    n_taps: usize = 0,
    jaynes: BayesianSpecController = .{},
    last_drafted: usize = 0,

    pub fn isReady(self: *const ReqState, cache_pos: usize) bool {
        if (self.ctx) |*c| {
            return cache_pos > 0 and c.absLen() == cache_pos;
        }
        return false;
    }

    pub fn clearTapOut(self: *ReqState) void {
        for (&self.tap_out) |*a| {
            api.free(a.*);
            a.* = api.none;
        }
    }

    pub fn clearVerifyTaps(self: *ReqState) void {
        for (&self.verify_taps) |*a| {
            api.free(a.*);
            a.* = api.none;
        }
    }

    pub fn reset(self: *ReqState) void {
        self.clearTapOut();
        self.clearVerifyTaps();
        if (self.ctx) |*c| {
            c.deinit();
            self.ctx = null;
        }
        self.n_taps = 0;
        self.last_drafted = 0;
        self.jaynes = .{};
    }

    pub fn deinit(self: *ReqState) void {
        self.reset();
    }
};

/// Attach the tap hook before `fwd.forward` whenever a DFlash2 model is active on `m`.
pub fn prepareForward(m: *Model, r: *Request) void {
    const df = m.dflash orelse {
        r.dflash_tap = null;
        return;
    };
    const n_taps = df.config.target_layer_ids.len;
    if (n_taps == 0 or n_taps > max_taps) {
        r.dflash_tap = null;
        return;
    }
    r.dflash.clearTapOut();
    r.dflash.n_taps = n_taps;
    r.dflash.tap_hook = .{
        .ids = df.config.target_layer_ids,
        .out = r.dflash.tap_out[0..n_taps],
        .mode = tapModeFromEnv(),
    };
    r.dflash_tap = &r.dflash.tap_hook;
}

/// Commit taps from a prefill/plain forward, or park them in `verify_taps` until `finishVerify`.
/// `first_pos` is `r.cache.pos` BEFORE `r.cache.advance(n)`.
pub fn afterForward(m: *Model, r: *Request, n: usize, first_pos: usize, is_verify: bool) !void {
    r.dflash_tap = null;
    const df = m.dflash orelse return;
    const n_taps = r.dflash.n_taps;
    if (n_taps == 0 or n_taps != df.config.target_layer_ids.len) return;
    if (is_verify) {
        r.dflash.clearVerifyTaps();
        for (0..n_taps) |i| {
            r.dflash.verify_taps[i] = r.dflash.tap_out[i];
            r.dflash.tap_out[i] = api.none;
        }
        return;
    }
    defer r.dflash.clearTapOut();
    try commitTaps(m, df, r, &r.dflash.tap_out, n_taps, n, first_pos);
}

/// Called from `finishRecorded` to commit ONLY the accepted prefix `[0 .. accepted + 1]`
/// into the assistant's KV cache and update the Jaynes Beta-Binomial controller.
pub fn finishVerify(m: *Model, r: *Request, accepted: usize, mark_pos: usize) !void {
    const df = m.dflash orelse return;
    const n_taps = df.config.target_layer_ids.len;
    defer r.dflash.clearVerifyTaps();
    if (r.dflash.verify_taps[0].ctx == null) return;
    try commitTaps(m, df, r, &r.dflash.verify_taps, n_taps, accepted + 1, mark_pos);
    r.dflash.jaynes.observe(r.dflash.last_drafted, accepted);
    r.dflash.last_drafted = 0;
}

fn commitTaps(
    m: *Model,
    df: *const dflash_mod.DflashModel,
    r: *Request,
    taps: *[max_taps]Arr,
    n_taps: usize,
    n_rows: usize,
    first_pos: usize,
) !void {
    if (n_rows == 0) return;
    if (r.dflash.ctx) |*c| {
        if (c.absLen() != first_pos) {
            c.deinit();
            r.dflash.ctx = null;
        }
    }
    if (r.dflash.ctx == null) {
        var c = try dflash_mod.DflashCtx.init(m.allocator, df, first_pos);
        const init_bound = @min(r.limit, @max(n_rows + df.config.block_size + 512, 8192));
        c.cache.bound(init_bound);
        r.dflash.ctx = c;
    }
    const ctx = &r.dflash.ctx.?;
    const need_rows = ctx.cache.step + n_rows + df.config.block_size + 64;
    if (ctx.cache.end_tokens < need_rows) {
        ctx.cache.bound(@min(r.limit, @max(need_rows * 2, need_rows + 2048)));
    }
    var captures: [max_taps]mlx.mlx_array = @splat(api.none);
    defer for (captures[0..n_taps]) |c| api.free(c);
    const dim_c: c_int = @intCast(m.config.dim);
    const rows_c: c_int = @intCast(n_rows);
    for (0..n_taps) |i| {
        if (taps[i].ctx == null) return error.Mistral5MissingHistory;
        const sl = try model_mod.rows(taps[i], 0, n_rows);
        defer api.free(sl);
        captures[i] = try api.reshape(sl, &.{ 1, rows_c, dim_c });
    }
    try dflash_mod.appendContext(df, &r.dflash.ctx.?, captures[0..n_taps], first_pos);
    const eval_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(eval_vec);
    r.dflash.ctx.?.appendEvalArrays(eval_vec);
    try mlx.check(mlx.mlx_async_eval(eval_vec));
}

fn probToLogit(p_in: f32) f32 {
    const p = std.math.clamp(p_in, 1e-5, 1.0 - 1e-5);
    return std.math.clamp(@log(p / (1.0 - p)), -12.0, 12.0);
}

pub fn draft(m: *Model, r: *Request, pending: u32, limit: usize) !mtp.Draft {
    return draftImpl(m, r, pending, limit, null, 0, 0);
}

pub fn draftSampled(
    m: *Model,
    r: *Request,
    pending: u32,
    limit: usize,
    sampling: sampler.SamplingParams,
    round_root: u64,
    draw_base: u64,
) !mtp.Draft {
    if (!spec.stochasticSpecEligible(sampling)) return draft(m, r, pending, limit);
    return draftImpl(m, r, pending, limit, sampling, round_root, draw_base);
}

fn draftImpl(
    m: *Model,
    r: *Request,
    pending: u32,
    limit: usize,
    sampling_opt: ?sampler.SamplingParams,
    round_root: u64,
    draw_base: u64,
) !mtp.Draft {
    const df = m.dflash orelse return error.Mistral5MissingHistory;
    const ctx = if (r.dflash.ctx) |*c| c else return error.Mistral5MissingHistory;
    if (ctx.absLen() != r.cache.pos) return error.Mistral5CachePositionMismatch;

    const bs: usize = df.config.block_size;
    if (bs < 2 or bs > 32) return error.InvalidDflashBlockSize;
    const need_rows = ctx.cache.step + bs + 16;
    if (ctx.cache.end_tokens < need_rows) {
        ctx.cache.bound(@min(r.limit, need_rows + 2048));
    }
    const want_drafts: usize = @max(@as(usize, 1), @min(limit, @min(mtp.depth, bs - 1)));
    const want_rows: u32 = @intCast(1 + want_drafts);
    const dim_c: c_int = @intCast(m.config.dim);
    const vocab: usize = m.config.vocab_size;

    // 1. Build full-width noise block [anchor, mask × (block_size - 1)] matching DFlash2 training geometry.
    var noise_ids: [32]u32 = undefined;
    noise_ids[0] = pending;
    for (1..bs) |i| noise_ids[i] = df.config.mask_token_id;
    const emb_2d = try m.embed(noise_ids[0..bs]);
    defer api.free(emb_2d);
    const emb_3d = try api.reshape(emb_2d, &.{ 1, @intCast(bs), dim_c });
    defer api.free(emb_3d);

    // 2. Single 5-layer DFlash2 forward (layers 0..3 attend over full block; layer 4 computes only want_rows!).
    const blk_hidden = try dflash_mod.forwardBlockPrefix(df, ctx, emb_3d, r.cache.pos, want_rows);
    defer _ = mlx.mlx_array_free(blk_hidden);

    // 3. Extract draft hidden rows [1..want_rows] -> [want_drafts, dim].
    const draft_h_3d = try api.slice(blk_hidden, &.{ 0, 1, 0 }, &.{ 1, @intCast(want_rows), dim_c }, &.{ 1, 1, 1 });
    defer api.free(draft_h_3d);
    const draft_h_2d = try api.reshape(draft_h_3d, &.{ @intCast(want_drafts), dim_c });
    defer api.free(draft_h_2d);
    const has_xform = df.config.output_multiplier != 1.0 or df.config.logit_softcap > 0;

    // 4a. Fast greedy draft paths (T = 0): avoid full 262K lm_head + argpartition via coarse2 shortlist!
    if (sampling_opt == null) {
        const hmode = headModeFromEnv();
        if (hmode == .pick and want_drafts <= shortlist.max_slots) {
            var picks: [shortlist.max_slots]shortlist.Pick = undefined;
            try shortlist.pickDraftBatch(m, draft_h_2d, picks[0..want_drafts]);
            var raw_probs: [mtp.depth]f32 = undefined;
            for (0..want_drafts) |i| raw_probs[i] = 1.0 / (1.0 + @exp(-picks[i].conf));
            const k_star = r.dflash.jaynes.chooseK(raw_probs[0..want_drafts]);
            const k_use: usize = if (jaynesTruncEnabled()) (if (k_star == 0) 1 else @min(want_drafts, @max(k_star, 4))) else want_drafts;
            r.dflash.last_drafted = k_use;
            const out_ids = try m.allocator.alloc(u32, k_use + 1);
            errdefer m.allocator.free(out_ids);
            out_ids[0] = pending;
            const out_conf = try m.allocator.alloc(f32, k_use);
            errdefer m.allocator.free(out_conf);
            for (0..k_use) |i| {
                out_ids[i + 1] = picks[i].id;
                out_conf[i] = picks[i].conf;
            }
            if (jaynesTruncEnabled() and k_star == 0) out_conf[0] = @min(out_conf[0], -2.5);
            return .{ .allocator = m.allocator, .ids = out_ids, .conf = out_conf };
        }
        if (hmode == .shortlist and df.selector != null) {
            if (try shortlist.shortlistCandidates(m, draft_h_2d)) |*cands_val| {
                var cands = cands_val.*;
                defer cands.deinit();
                const ids_3d = try api.reshape(cands.ids, &.{ 1, @intCast(want_drafts), cands.groups });
                defer api.free(ids_3d);
                const raw_sc_3d = try api.reshape(cands.scores, &.{ 1, @intCast(want_drafts), cands.groups });
                defer api.free(raw_sc_3d);
                const sc_3d = if (has_xform)
                    try dflash_mod.applyLogitTransforms(raw_sc_3d, df.config.output_multiplier, df.config.logit_softcap, m.s)
                else
                    try api.retain(raw_sc_3d);
                defer api.free(sc_3d);

                var prng = std.Random.DefaultPrng.init(0);
                var path = try dflash_mod.selectPathFromCandidates(
                    m.allocator,
                    &df.selector.?,
                    df.config.selector_top_k,
                    blk_hidden,
                    ids_3d,
                    sc_3d,
                    pending,
                    0.0,
                    prng.random(),
                    m.s,
                );
                defer path.deinit(m.allocator);

                const k_star = r.dflash.jaynes.chooseK(path.conf[0..want_drafts]);
                const k_use: usize = if (jaynesTruncEnabled()) (if (k_star == 0) 1 else @min(want_drafts, @max(k_star, 4))) else want_drafts;
                r.dflash.last_drafted = k_use;

                const out_ids = try m.allocator.alloc(u32, k_use + 1);
                errdefer m.allocator.free(out_ids);
                out_ids[0] = pending;
                @memcpy(out_ids[1 .. k_use + 1], path.ids[0..k_use]);

                const out_conf = try m.allocator.alloc(f32, k_use);
                errdefer m.allocator.free(out_conf);
                for (0..k_use) |i| {
                    out_conf[i] = probToLogit(path.conf[i]);
                }
                if (jaynesTruncEnabled() and k_star == 0) out_conf[0] = @min(out_conf[0], -2.5);
                return .{ .allocator = m.allocator, .ids = out_ids, .conf = out_conf };
            }
        }
    }

    // Full vocab lm_head path (used for stochastic T > 0 exact rejection sampling or SUSHI_M5_DFLASH_HEAD=full).
    const raw_logits_2d = try m.lmHead(draft_h_2d);
    defer api.free(raw_logits_2d);
    const raw_logits_3d = try api.reshape(raw_logits_2d, &.{ 1, @intCast(want_drafts), @intCast(vocab) });
    defer api.free(raw_logits_3d);

    const draft_logits_3d = if (has_xform)
        try dflash_mod.applyLogitTransforms(raw_logits_3d, df.config.output_multiplier, df.config.logit_softcap, m.s)
    else
        try api.retain(raw_logits_3d);
    defer api.free(draft_logits_3d);

    // 4b. Stochastic path (T > 0, e.g. Mistral 5's recommended T=1.0, min_p=0.005):
    // Returns exact `Draft.logits` for 100% mathematically lossless Leviathan rejection sampling.
    if (sampling_opt) |sampling| {
        const suppress: ?[]const bool = if (sampling.suppress_mask) |mask| try api.hostResult(bool, mask, null) else null;
        const host_logits = try api.hostResult(f32, draft_logits_3d, null);
        if (host_logits.len < want_drafts * vocab) return error.SpecDecodeUnsupported;

        var chosen_ids: [mtp.max_rows]u32 = undefined;
        var raw_probs: [mtp.depth]f32 = undefined;
        chosen_ids[0] = pending;
        for (0..want_drafts) |i| {
            const row = host_logits[i * vocab ..][0..vocab];
            var q = try spec.FilteredRow.init(m.allocator, row, suppress, sampling);
            defer q.deinit(m.allocator);
            const u = spec.drawUniform(round_root, draw_base +% i, spec.DRAFT_DRAW_SALT);
            const id = q.sample(row, suppress, u);
            chosen_ids[i + 1] = id;
            raw_probs[i] = @floatCast(std.math.clamp(q.probOf(row, suppress, id), 1e-6, 1.0 - 1e-6));
        }

        const k_star = r.dflash.jaynes.chooseK(raw_probs[0..want_drafts]);
        const k_use: usize = if (jaynesTruncEnabled()) (if (k_star == 0) 1 else @min(want_drafts, @max(k_star, 4))) else want_drafts;
        r.dflash.last_drafted = k_use;

        const out_ids = try m.allocator.dupe(u32, chosen_ids[0 .. k_use + 1]);
        errdefer m.allocator.free(out_ids);
        const out_conf = try m.allocator.alloc(f32, k_use);
        errdefer m.allocator.free(out_conf);
        for (0..k_use) |i| {
            out_conf[i] = probToLogit(raw_probs[i]);
        }
        if (jaynesTruncEnabled() and k_star == 0) out_conf[0] = @min(out_conf[0], -2.5);
        const out_logits = try m.allocator.dupe(f32, host_logits[0 .. k_use * vocab]);
        return .{
            .allocator = m.allocator,
            .ids = out_ids,
            .conf = out_conf,
            .logits = out_logits,
        };
    }

    // 4c. Full-vocab greedy path (`SUSHI_M5_DFLASH_HEAD=full`): CandidateSelector pairwise path scoring.
    if (df.selector) |*sel| {
        var prng = std.Random.DefaultPrng.init(0);
        var path = try dflash_mod.selectPath(
            m.allocator,
            sel,
            df.config.selector_top_k,
            blk_hidden,
            draft_logits_3d,
            pending,
            0.0,
            prng.random(),
            m.s,
        );
        defer path.deinit(m.allocator);

        const k_star = r.dflash.jaynes.chooseK(path.conf[0..want_drafts]);
        const k_use: usize = if (jaynesTruncEnabled()) (if (k_star == 0) 1 else @min(want_drafts, @max(k_star, 4))) else want_drafts;
        r.dflash.last_drafted = k_use;

        const out_ids = try m.allocator.alloc(u32, k_use + 1);
        errdefer m.allocator.free(out_ids);
        out_ids[0] = pending;
        @memcpy(out_ids[1 .. k_use + 1], path.ids[0..k_use]);

        const out_conf = try m.allocator.alloc(f32, k_use);
        errdefer m.allocator.free(out_conf);
        for (0..k_use) |i| {
            out_conf[i] = probToLogit(path.conf[i]);
        }
        if (jaynesTruncEnabled() and k_star == 0) out_conf[0] = @min(out_conf[0], -2.5);
        return .{
            .allocator = m.allocator,
            .ids = out_ids,
            .conf = out_conf,
        };
    }

    // Fallback when a v1 DFlash assistant has no CandidateSelector.
    const argmax_ids = try api.argmaxAxis(draft_logits_3d, 2, false);
    defer api.free(argmax_ids);
    const argmax_u32 = try api.astype(argmax_ids, .uint32);
    defer api.free(argmax_u32);
    const picked = try api.hostResult(u32, argmax_u32, @intCast(vocab));

    r.dflash.last_drafted = want_drafts;
    const out_ids = try m.allocator.alloc(u32, want_drafts + 1);
    errdefer m.allocator.free(out_ids);
    out_ids[0] = pending;
    @memcpy(out_ids[1 .. want_drafts + 1], picked[0..want_drafts]);
    const out_conf = try m.allocator.alloc(f32, want_drafts);
    for (out_conf) |*c| c.* = 0.8;
    return .{
        .allocator = m.allocator,
        .ids = out_ids,
        .conf = out_conf,
    };
}
