//! Per-request directional ablation for DeepSeek-V4.1 (Arditi et al. 2024), the `mlx-serve` contract: the profiles
//! `--ablation-profiles` loads, the key `--ablation-key-file` names, a request's `"ablation": {"profile", "strength"}`
//! resolved against them, and the host reference of the projection every residual-stream write goes through.
//! A profile is a directory: `manifest.json` plus `direction.safetensors` (tensor `direction`), normalized here.
//! MLX-free and Metal-free: the forward, the server and the TP ranks consume `Active`.

const std = @import("std");
const builtin = @import("builtin");
const rpc = @import("tp/rpc.zig");

pub const manifest_format = "mlx-serve-ablation";
pub const manifest_version = 1;
pub const min_key_len = 32;
pub const max_glp_layers: usize = 64;
pub const max_glp_alpha: f32 = 8.0;
const max_key_file = 4096;
const max_manifest = 1 << 16;
const max_tensor = 64 << 20;
const max_glp_file = 256 << 20;
const max_hidden = 1 << 16;

/// Where a GLP steering vector projects the residual state:
/// - `residual_stream_post_layer`: post-layer residual write (default for legacy & GLP v1/v2).
/// - `hc_fold_pre_engram`: hyper-connection fold / residual writes before Engram (GLP v3).
pub const HookPoint = enum(u8) {
    residual_stream_post_layer = 0,
    hc_fold_pre_engram = 1,
};

pub const Profile = struct {
    name: []const u8,
    /// Unit direction `[hidden]`; for per-layer GLP profiles this holds the first valid layer's unit direction
    /// (so `direction.len` always carries the model's `hidden_size`); empty when the profile was refused.
    direction: []const f32 = &.{},
    /// Optional per-layer unit directions indexed by layer `li`; null entries skip that layer with 0-ULP overhead.
    /// Null for legacy single-vector `"mlx-serve-ablation"` profiles (where `direction` applies uniformly).
    layer_directions: ?[]const ?[]const f32 = null,
    /// Steering hook point (`.residual_stream_post_layer` for legacy & v1/v2; `.hc_fold_pre_engram` for v3).
    hook_point: HookPoint = .residual_stream_post_layer,
    /// True when loaded from a Weightless GLP v1/v2/v3 `.gguf` file (per-layer steering, alpha in [0, 8]).
    is_glp: bool = false,
    /// Default alpha from GGUF metadata (`glp.alpha_default` / `glp.alpha`); 1.0 for legacy profiles.
    alpha_default: f32 = 1.0,
    /// GLP spec version (`1`, `2`, or `3`); 0 for legacy profiles.
    glp_spec_version: u32 = 0,
    /// Number of steered layers (`0` for legacy global profiles).
    layer_count: u32 = 0,
    /// Lowercase hex sha256 of the exact `config.json` bytes of the pack the profile was computed on.
    config_sha256: [64]u8 = @splat('0'),
    /// Wyhash of the manifest + tensor bytes (or raw GGUF bytes): the `hash=` of `X-Ablation`.
    hash: u64 = 0,
    /// Why the profile was refused at load; null = usable.
    refused: ?[]const u8 = null,
};

/// One request's ablation/GLP steering as the forward and the TP ranks run it.
/// Strength is in `(0, 1]` for legacy single-vector profiles and `(0, 8]` for GLP GGUF profiles;
/// strength `0` is a byte-identical plain run (`Selected.active` is null).
pub const Active = struct {
    direction: []const f32,
    strength: f32,
    profile_idx: u32,
    hash: u64,
    layer_directions: ?[]const ?[]const f32 = null,
    hook_point: HookPoint = .residual_stream_post_layer,

    /// Resolves the layer-specific `Active` handle for backbone layer `li`.
    /// - Legacy profiles (`layer_directions == null`): returns `self` unchanged.
    /// - Per-layer GLP profiles: returns `null` when `li` is unsteered (0-ULP no-op, keeps fusions & DSpark taps intact),
    ///   else a layer-bound `Active` with a layer-mixed `hash` so GPU `dir_cache` holds each layer independently.
    pub fn forLayer(self: Active, li: usize) ?Active {
        const dirs = self.layer_directions orelse return self;
        if (li >= dirs.len) return null;
        const d = dirs[li] orelse return null;
        const layer_mix = @as(u64, @intCast(li + 1)) *% 0x9e3779b97f4a7c15;
        return .{
            .direction = d,
            .strength = self.strength,
            .profile_idx = self.profile_idx,
            .hash = if (self.hash == 0) 0 else (self.hash ^ layer_mix),
            .layer_directions = null,
            .hook_point = self.hook_point,
        };
    }

    /// Per-layer GLP vectors never perturb token embeddings or DSpark draft stages.
    pub fn appliesToEmbedding(self: Active) bool {
        return self.layer_directions == null;
    }
};

pub const KeyError = error{ NotRegular, NotOwner, GroupOrOtherAccess, TooLong, TooShort, Unreadable, Unsupported };

pub fn keyErrorReason(e: KeyError) []const u8 {
    return switch (e) {
        error.NotRegular => "not a regular file (a symlink is not followed)",
        error.NotOwner => "not owned by the server's user",
        error.GroupOrOtherAccess => "mode must be 0600 (no group or other access)",
        error.TooLong => "the file is larger than 4095 bytes",
        error.TooShort => "the key must be at least 32 bytes",
        error.Unreadable => "unreadable",
        error.Unsupported => "directional ablation needs a POSIX host",
    };
}

/// The sha256 of the key file's trimmed bytes. One open without following symlinks and every check on that
/// descriptor, so the file checked is the file read: a regular file the server's user owns, no group or other bits,
/// under 4096 bytes and at least 32 after trimming. The caller logs the reason and serves unablated on any error.
pub fn loadKeyFile(path: []const u8) KeyError![32]u8 {
    if (builtin.os.tag == .windows) return error.Unsupported;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (path.len >= path_buf.len) return error.Unreadable;
    @memcpy(path_buf[0..path.len], path);
    path_buf[path.len] = 0;
    const path_z: [*:0]const u8 = @ptrCast(&path_buf);
    const fd = std.c.open(path_z, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true }, @as(std.c.mode_t, 0));
    if (fd < 0) return if (std.c._errno().* == @backingInt(std.c.E.LOOP)) error.NotRegular else error.Unreadable;
    defer _ = std.c.close(fd);
    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0) return error.Unreadable;
    const mode: u32 = @intCast(st.mode);
    if (mode & std.posix.S.IFMT != std.posix.S.IFREG) return error.NotRegular;
    if (@as(u32, @intCast(st.uid)) != std.c.getuid()) return error.NotOwner;
    if (mode & 0o7777 != 0o600) return error.GroupOrOtherAccess;
    var buf: [max_key_file]u8 = undefined;
    defer std.crypto.secureZero(u8, &buf);
    if (st.size >= buf.len) return error.TooLong;
    var len: usize = 0;
    while (len < buf.len) {
        const n = std.c.read(fd, buf[len..].ptr, buf.len - len);
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.Unreadable;
        }
        if (n == 0) break;
        len += @intCast(n);
    }
    if (len == buf.len) return error.TooLong;
    const key = trim(buf[0..len]);
    if (key.len < min_key_len) return error.TooShort;
    var d: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(key, &d, .{});
    return d;
}

/// Header values and key files exclude surrounding ASCII whitespace alike (RFC 9110 section 5.5).
fn trim(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, " \t\r\n");
}

/// The profiles and the key digest, read once at launch and never written after. Profiles stay in name order and a
/// refused one keeps its slot, so a profile's index is the same on every rank that loaded the same directory.
pub const Registry = struct {
    arena: std.heap.ArenaAllocator,
    profiles: []Profile,
    key_digest: [32]u8,

    pub const LoadError = error{ ProfilesUnreadable, OutOfMemory };

    pub fn load(gpa: std.mem.Allocator, io: std.Io, profiles_dir: []const u8, key_digest: [32]u8) LoadError!Registry {
        var reg: Registry = .{ .arena = .init(gpa), .profiles = &.{}, .key_digest = key_digest };
        errdefer reg.deinit();
        reg.profiles = loadProfiles(gpa, reg.arena.allocator(), io, profiles_dir) catch |e| return switch (e) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.ProfilesUnreadable,
        };
        return reg;
    }

    pub fn deinit(self: *Registry) void {
        self.arena.deinit();
    }

    pub fn indexOf(self: *const Registry, name: []const u8) ?u32 {
        for (self.profiles, 0..) |p, i| if (std.mem.eql(u8, p.name, name)) return @intCast(i);
        return null;
    }

    /// Whether `presented` is the key: sha256 digests compared in constant time, so neither length nor content leaks.
    pub fn keyMatches(self: *const Registry, presented: []const u8) bool {
        var d: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(trim(presented), &d, .{});
        return std.crypto.timing_safe.eql([32]u8, d, self.key_digest);
    }

    /// Names, hashes and refusals of every slot, for ranks to compare before a profile index crosses the wire.
    pub fn fingerprint(self: *const Registry) [32]u8 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        for (self.profiles) |p| {
            h.update(std.mem.asBytes(&@as(u32, @intCast(p.name.len))));
            h.update(p.name);
            h.update(std.mem.asBytes(&p.hash));
            h.update(&.{@intFromBool(p.refused != null)});
        }
        return h.finalResult();
    }
};

fn loadProfiles(gpa: std.mem.Allocator, a: std.mem.Allocator, io: std.Io, dir_path: []const u8) ![]Profile {
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
    defer dir.close(io);
    var out: std.ArrayList(Profile) = .empty;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind == .directory) {
            var scratch = std.heap.ArenaAllocator.init(gpa);
            defer scratch.deinit();
            if (try loadProfile(a, scratch.allocator(), io, dir, entry.name)) |p| try out.append(a, p);
        } else if (entry.kind == .file and std.mem.endsWith(u8, entry.name, ".gguf")) {
            var scratch = std.heap.ArenaAllocator.init(gpa);
            defer scratch.deinit();
            const stem = entry.name[0 .. entry.name.len - ".gguf".len];
            const name = try a.dupe(u8, stem);
            const raw = dir.readFileAlloc(io, entry.name, scratch.allocator(), .limited(max_glp_file)) catch |e| switch (e) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {
                    try out.append(a, .{ .name = name, .is_glp = true, .refused = "GLP gguf file is unreadable" });
                    continue;
                },
            };
            try out.append(a, try parseGlpGguf(a, scratch.allocator(), name, raw));
        }
    }
    std.mem.sortUnstable(Profile, out.items, {}, struct {
        fn lt(_: void, x: Profile, y: Profile) bool {
            return std.mem.lessThan(u8, x.name, y.name);
        }
    }.lt);
    return out.items;
}

/// Fail-closed load of a standalone Weightless GLP v1/v2/v3 `.gguf` steering vector file.
/// Opens with `O_RDONLY | O_NOFOLLOW | O_NONBLOCK`, requires a regular file <= 256 MiB, and validates every invariant.
pub fn loadGlpFile(a: std.mem.Allocator, scratch: std.mem.Allocator, path: []const u8) error{OutOfMemory}!Profile {
    const base = std.fs.path.basename(path);
    const stem = if (std.mem.endsWith(u8, base, ".gguf")) base[0 .. base.len - ".gguf".len] else base;
    const name = try a.dupe(u8, stem);
    if (builtin.os.tag == .windows) return .{ .name = name, .is_glp = true, .refused = "GLP loading needs a POSIX host" };
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (path.len >= path_buf.len) return .{ .name = name, .is_glp = true, .refused = "GLP path too long" };
    @memcpy(path_buf[0..path.len], path);
    path_buf[path.len] = 0;
    const path_z: [*:0]const u8 = @ptrCast(&path_buf);
    const fd = std.c.open(path_z, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true }, @as(std.c.mode_t, 0));
    if (fd < 0) return .{ .name = name, .is_glp = true, .refused = "GLP file unreadable or symlink" };
    defer _ = std.c.close(fd);
    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0) return .{ .name = name, .is_glp = true, .refused = "GLP fstat failed" };
    const mode: u32 = @intCast(st.mode);
    if (mode & std.posix.S.IFMT != std.posix.S.IFREG) return .{ .name = name, .is_glp = true, .refused = "GLP file is not a regular file" };
    if (st.size <= 0 or st.size > max_glp_file) return .{ .name = name, .is_glp = true, .refused = "GLP file size out of bounds" };
    const raw = try scratch.alloc(u8, @intCast(st.size));
    var got: usize = 0;
    while (got < raw.len) {
        const n = std.c.read(fd, raw[got..].ptr, raw.len - got);
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return .{ .name = name, .is_glp = true, .refused = "GLP read error" };
        }
        if (n == 0) return .{ .name = name, .is_glp = true, .refused = "GLP truncated read" };
        got += @intCast(n);
    }
    return parseGlpGguf(a, scratch, name, raw);
}

const GgufCursor = struct {
    bytes: []const u8,
    pos: usize = 0,

    fn readBytes(self: *GgufCursor, n: usize) error{Malformed}![]const u8 {
        if (n > self.bytes.len - self.pos) return error.Malformed;
        const s = self.bytes[self.pos..][0..n];
        self.pos += n;
        return s;
    }

    fn readInt(self: *GgufCursor, comptime T: type) error{Malformed}!T {
        const raw = try self.readBytes(@sizeOf(T));
        return std.mem.readInt(T, raw[0..@sizeOf(T)], .little);
    }

    fn readF32(self: *GgufCursor) error{Malformed}!f32 {
        return @bitCast(try self.readInt(u32));
    }

    fn readF64(self: *GgufCursor) error{Malformed}!f64 {
        return @bitCast(try self.readInt(u64));
    }

    fn readString(self: *GgufCursor) error{Malformed}![]const u8 {
        const len_u64 = try self.readInt(u64);
        if (len_u64 > 1 << 20) return error.Malformed;
        return self.readBytes(@intCast(len_u64));
    }

    fn skipValue(self: *GgufCursor, vtype: u32, depth: usize) error{Malformed}!void {
        if (depth > 8) return error.Malformed;
        switch (vtype) {
            0, 1, 7 => _ = try self.readBytes(1),
            2, 3 => _ = try self.readBytes(2),
            4, 5, 6 => _ = try self.readBytes(4),
            8 => _ = try self.readString(),
            9 => {
                const elem_type = try self.readInt(u32);
                const count = try self.readInt(u64);
                if (count > 1 << 20) return error.Malformed;
                for (0..@intCast(count)) |_| try self.skipValue(elem_type, depth + 1);
            },
            10, 11, 12 => _ = try self.readBytes(8),
            else => return error.Malformed,
        }
    }
};

fn readGgufU64(cur: *GgufCursor, vtype: u32) error{Malformed}!?u64 {
    return switch (vtype) {
        0 => @as(u64, try cur.readInt(u8)),
        1 => blk: {
            const v = try cur.readInt(i8);
            break :blk if (v >= 0) @intCast(v) else null;
        },
        2 => @as(u64, try cur.readInt(u16)),
        3 => blk: {
            const v = try cur.readInt(i16);
            break :blk if (v >= 0) @intCast(v) else null;
        },
        4 => @as(u64, try cur.readInt(u32)),
        5 => blk: {
            const v = try cur.readInt(i32);
            break :blk if (v >= 0) @intCast(v) else null;
        },
        10 => try cur.readInt(u64),
        11 => blk: {
            const v = try cur.readInt(i64);
            break :blk if (v >= 0) @intCast(v) else null;
        },
        else => {
            try cur.skipValue(vtype, 0);
            return null;
        },
    };
}

fn readGgufF64(cur: *GgufCursor, vtype: u32) error{Malformed}!?f64 {
    return switch (vtype) {
        6 => @as(f64, try cur.readF32()),
        12 => try cur.readF64(),
        4 => @floatFromInt(try cur.readInt(u32)),
        5 => @floatFromInt(try cur.readInt(i32)),
        else => {
            try cur.skipValue(vtype, 0);
            return null;
        },
    };
}

/// Parses a GLP layer index from supported tensor names:
/// `direction.<L>`, `glp.layer.<L>.direction`, `glp.layers.<L>.direction`, `blk.<L>.glp.direction`, `layer.<L>.direction`.
fn parseGlpLayerName(tname: []const u8) ?usize {
    const num_slice: []const u8 = if (std.mem.startsWith(u8, tname, "direction."))
        tname["direction.".len..]
    else if (std.mem.startsWith(u8, tname, "glp.layer.") and std.mem.endsWith(u8, tname, ".direction"))
        tname["glp.layer.".len .. tname.len - ".direction".len]
    else if (std.mem.startsWith(u8, tname, "glp.layers.") and std.mem.endsWith(u8, tname, ".direction"))
        tname["glp.layers.".len .. tname.len - ".direction".len]
    else if (std.mem.startsWith(u8, tname, "blk.") and std.mem.endsWith(u8, tname, ".glp.direction"))
        tname["blk.".len .. tname.len - ".glp.direction".len]
    else if (std.mem.startsWith(u8, tname, "layer.") and std.mem.endsWith(u8, tname, ".direction"))
        tname["layer.".len .. tname.len - ".direction".len]
    else
        return null;
    if (num_slice.len == 0) return null;
    const idx = std.fmt.parseInt(usize, num_slice, 10) catch return null;
    return if (idx < max_glp_layers) idx else null;
}

/// Fail-closed GGUF v3 Weightless GLP steering vector parser (`ds41-fast` / `@msuiche` spec v1/v2/v3).
/// Refuses the entire file on any malformed header, metadata, alignment, norm, overlap, layer-set, or SHA-256 mismatch.
pub fn parseGlpGguf(a: std.mem.Allocator, scratch: std.mem.Allocator, name: []const u8, bytes: []const u8) error{OutOfMemory}!Profile {
    const refuse = struct {
        fn r(n: []const u8, why: []const u8) Profile {
            return .{ .name = n, .is_glp = true, .refused = why };
        }
    }.r;

    if (bytes.len < 24 or !std.mem.eql(u8, bytes[0..4], "GGUF")) return refuse(name, "not a GGUF file");
    var cur: GgufCursor = .{ .bytes = bytes, .pos = 4 };
    const version = cur.readInt(u32) catch return refuse(name, "truncated GGUF header");
    if (version != 3) return refuse(name, "GLP requires GGUF version 3");
    const n_tensors_u64 = cur.readInt(u64) catch return refuse(name, "truncated GGUF tensor count");
    const n_kv_u64 = cur.readInt(u64) catch return refuse(name, "truncated GGUF kv count");
    if (n_tensors_u64 == 0 or n_tensors_u64 > max_glp_layers) return refuse(name, "GLP tensor count must be in 1..64");
    if (n_kv_u64 > 4096) return refuse(name, "GLP metadata kv count out of range");

    var alignment: usize = 32;
    var spec_version: ?u32 = null;
    var mode_ok = false;
    var rank_val: u64 = 1;
    var hook_str: ?[]const u8 = null;
    var alpha_default: f32 = 1.0;
    var content_sha256: ?[]const u8 = null;
    var layer_ids_str: ?[]const u8 = null;

    for (0..@intCast(n_kv_u64)) |_| {
        const key = cur.readString() catch return refuse(name, "malformed GGUF metadata key");
        const vtype = cur.readInt(u32) catch return refuse(name, "malformed GGUF metadata type");
        if (std.mem.eql(u8, key, "general.alignment")) {
            const al = (readGgufU64(&cur, vtype) catch return refuse(name, "malformed general.alignment")) orelse return refuse(name, "general.alignment must be integer");
            if (al == 0 or al > 65536 or (al & (al - 1)) != 0) return refuse(name, "general.alignment must be power of 2 in 1..65536");
            alignment = @intCast(al);
        } else if (std.mem.eql(u8, key, "glp.spec_version") or std.mem.eql(u8, key, "glp.version")) {
            const sv = (readGgufU64(&cur, vtype) catch return refuse(name, "malformed glp.spec_version")) orelse return refuse(name, "glp.spec_version must be integer");
            if (sv < 1 or sv > 3) return refuse(name, "glp.spec_version must be 1, 2, or 3");
            spec_version = @intCast(sv);
        } else if (std.mem.eql(u8, key, "glp.mode")) {
            if (vtype != 8) return refuse(name, "glp.mode must be string");
            const ms = cur.readString() catch return refuse(name, "malformed glp.mode");
            mode_ok = std.mem.eql(u8, ms, "project");
            if (!mode_ok) return refuse(name, "glp.mode must be 'project'");
        } else if (std.mem.eql(u8, key, "glp.rank")) {
            const rv = (readGgufU64(&cur, vtype) catch return refuse(name, "malformed glp.rank")) orelse return refuse(name, "glp.rank must be integer");
            rank_val = rv;
        } else if (std.mem.eql(u8, key, "glp.hook_point")) {
            if (vtype != 8) return refuse(name, "glp.hook_point must be string");
            hook_str = cur.readString() catch return refuse(name, "malformed glp.hook_point");
        } else if (std.mem.eql(u8, key, "glp.alpha_default") or std.mem.eql(u8, key, "glp.alpha")) {
            const av = (readGgufF64(&cur, vtype) catch return refuse(name, "malformed glp.alpha")) orelse return refuse(name, "glp.alpha must be numeric");
            if (!std.math.isFinite(av) or av < 0.0 or av > max_glp_alpha) return refuse(name, "glp.alpha must be finite in [0.0, 8.0]");
            alpha_default = if (av == 0.0) 0.0 else @floatCast(av);
        } else if (std.mem.eql(u8, key, "glp.content_sha256")) {
            if (vtype != 8) return refuse(name, "glp.content_sha256 must be string");
            content_sha256 = cur.readString() catch return refuse(name, "malformed glp.content_sha256");
        } else if (std.mem.eql(u8, key, "glp.layer_ids_zero_based")) {
            if (vtype != 8) return refuse(name, "glp.layer_ids_zero_based must be string");
            layer_ids_str = cur.readString() catch return refuse(name, "malformed glp.layer_ids_zero_based");
        } else {
            cur.skipValue(vtype, 0) catch return refuse(name, "malformed GGUF metadata value");
        }
    }

    const sv = spec_version orelse return refuse(name, "glp.spec_version is required");
    if (!mode_ok) return refuse(name, "glp.mode='project' is required");
    if (rank_val != 1) return refuse(name, "glp.rank must be 1");
    const hook: HookPoint = if (hook_str) |hs| blk: {
        if (std.mem.eql(u8, hs, "residual_stream_post_layer")) break :blk .residual_stream_post_layer;
        if (std.mem.eql(u8, hs, "hc_fold_pre_engram")) {
            if (sv < 3) return refuse(name, "hc_fold_pre_engram requires glp.spec_version=3");
            break :blk .hc_fold_pre_engram;
        }
        return refuse(name, "unsupported glp.hook_point");
    } else blk: {
        if (sv >= 3) return refuse(name, "glp.spec_version=3 requires explicit glp.hook_point");
        break :blk .residual_stream_post_layer;
    };

    const TensorMeta = struct { layer: usize, dim: usize, off: u64, byte_len: u64 };
    const n_tensors: usize = @intCast(n_tensors_u64);
    const metas = try scratch.alloc(TensorMeta, n_tensors);
    var seen: [max_glp_layers]bool = @splat(false);
    var hidden_dim: usize = 0;
    var max_layer: usize = 0;

    for (metas) |*tm| {
        const tname = cur.readString() catch return refuse(name, "malformed GGUF tensor name");
        const layer_idx = parseGlpLayerName(tname) orelse return refuse(name, "unsupported GLP tensor name");
        if (seen[layer_idx]) return refuse(name, "duplicate GLP layer index");
        seen[layer_idx] = true;
        if (layer_idx > max_layer) max_layer = layer_idx;

        const nd = cur.readInt(u32) catch return refuse(name, "malformed GGUF tensor ndims");
        if (nd != 1 and nd != 2) return refuse(name, "GLP tensor must be 1-D or [D,1]/[1,D]");
        var d0: u64 = 0;
        var d1: u64 = 1;
        d0 = cur.readInt(u64) catch return refuse(name, "malformed GGUF tensor dim0");
        if (nd == 2) d1 = cur.readInt(u64) catch return refuse(name, "malformed GGUF tensor dim1");
        const vec_len: u64 = if (nd == 1) d0 else if (d0 == 1) d1 else if (d1 == 1) d0 else return refuse(name, "GLP 2-D tensor must have one unit axis");
        if (vec_len == 0 or vec_len > max_hidden) return refuse(name, "GLP vector width out of range");
        if (hidden_dim == 0) hidden_dim = @intCast(vec_len) else if (hidden_dim != @as(usize, @intCast(vec_len))) return refuse(name, "GLP tensor widths disagree");

        const ggml_type = cur.readInt(u32) catch return refuse(name, "malformed GGUF tensor dtype");
        if (ggml_type != 0) return refuse(name, "GLP tensors must be GGML_TYPE_F32");
        const rel_off = cur.readInt(u64) catch return refuse(name, "malformed GGUF tensor offset");
        tm.* = .{ .layer = layer_idx, .dim = @intCast(vec_len), .off = rel_off, .byte_len = vec_len * 4 };
    }

    const data_start = std.mem.alignForward(usize, cur.pos, alignment);
    if (data_start > bytes.len) return refuse(name, "GLP tensor data offset past EOF");
    const data_region = bytes[data_start..];

    // Check bounds and non-overlapping payloads sorted by offset.
    const by_off = try scratch.alloc(TensorMeta, n_tensors);
    @memcpy(by_off, metas);
    std.mem.sortUnstable(TensorMeta, by_off, {}, struct {
        fn lt(_: void, x: TensorMeta, y: TensorMeta) bool {
            return x.off < y.off;
        }
    }.lt);
    var prev_end: u64 = 0;
    for (by_off) |tm| {
        const end = std.math.add(u64, tm.off, tm.byte_len) catch return refuse(name, "GLP tensor offset overflow");
        if (end > data_region.len) return refuse(name, "GLP tensor payload past EOF");
        if (tm.off < prev_end) return refuse(name, "overlapping GLP tensor payloads");
        prev_end = end;
    }

    // Sort by ascending layer index for canonical SHA-256 and layer-id verification.
    std.mem.sortUnstable(TensorMeta, metas, {}, struct {
        fn lt(_: void, x: TensorMeta, y: TensorMeta) bool {
            return x.layer < y.layer;
        }
    }.lt);

    if (layer_ids_str) |lstr| {
        var expected_seen: [max_glp_layers]bool = @splat(false);
        var count: usize = 0;
        var tok_it = std.mem.splitScalar(u8, lstr, ',');
        while (tok_it.next()) |raw_tok| {
            const tok = trim(raw_tok);
            if (tok.len == 0) return refuse(name, "malformed glp.layer_ids_zero_based");
            const li = std.fmt.parseInt(usize, tok, 10) catch return refuse(name, "malformed glp.layer_ids_zero_based");
            if (li >= max_glp_layers or expected_seen[li]) return refuse(name, "invalid glp.layer_ids_zero_based");
            expected_seen[li] = true;
            count += 1;
        }
        if (count != n_tensors or !std.mem.eql(bool, &expected_seen, &seen))
            return refuse(name, "glp.layer_ids_zero_based does not match tensors");
    }

    if (content_sha256) |hex_sha| {
        if (hex_sha.len != 64 or !isHex(hex_sha)) return refuse(name, "glp.content_sha256 is not 64 hex digits");
        var sha = std.crypto.hash.sha2.Sha256.init(.{});
        for (metas) |tm| sha.update(data_region[@intCast(tm.off)..][0..@intCast(tm.byte_len)]);
        const digest = sha.finalResult();
        var hex_actual: [64]u8 = undefined;
        const hex_chars = "0123456789abcdef";
        for (digest, 0..) |b, i| {
            hex_actual[i * 2] = hex_chars[b >> 4];
            hex_actual[i * 2 + 1] = hex_chars[b & 0xf];
        }
        var hex_want: [64]u8 = undefined;
        for (&hex_want, hex_sha) |*o, c| o.* = std.ascii.toLower(c);
        if (!std.mem.eql(u8, &hex_actual, &hex_want)) return refuse(name, "glp.content_sha256 mismatch");
    }

    const layer_slots = try a.alloc(?[]const f32, max_layer + 1);
    @memset(layer_slots, null);
    var first_dir: []const f32 = &.{};

    for (metas) |tm| {
        const raw = data_region[@intCast(tm.off)..][0..@intCast(tm.byte_len)];
        var norm_sq: f64 = 0.0;
        for (0..tm.dim) |i| {
            const v: f32 = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
            if (!std.math.isFinite(v)) return refuse(name, "non-finite value in GLP direction tensor");
            norm_sq += @as(f64, v) * @as(f64, v);
        }
        const norm = @sqrt(norm_sq);
        if (@abs(norm - 1.0) > 1e-3) return refuse(name, "GLP direction vector is not unit norm");
        const inv = 1.0 / norm;
        const vec = try a.alloc(f32, tm.dim);
        for (vec, 0..) |*dst, i| {
            const v: f32 = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
            dst.* = @floatCast(@as(f64, v) * inv);
        }
        layer_slots[tm.layer] = vec;
        if (first_dir.len == 0) first_dir = vec;
    }

    var h = std.hash.Wyhash.init(0);
    h.update("sushi-glp-gguf-v3");
    h.update(bytes);
    return .{
        .name = name,
        .direction = first_dir,
        .layer_directions = layer_slots,
        .hook_point = hook,
        .is_glp = true,
        .alpha_default = alpha_default,
        .glp_spec_version = sv,
        .layer_count = @intCast(n_tensors),
        .hash = h.final(),
    };
}

/// One profile directory: file bytes and JSON trees live in `scratch`, only the name and the direction in `a`. Null
/// for a directory without `manifest.json` (not a profile); an unreadable file refuses the profile; only an
/// allocation failure fails the load.
fn loadProfile(a: std.mem.Allocator, scratch: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, entry_name: []const u8) !?Profile {
    const name = try a.dupe(u8, entry_name);
    var sub = dir.openDir(io, entry_name, .{}) catch return .{ .name = name, .refused = "profile directory is unreadable" };
    defer sub.close(io);
    const manifest = sub.readFileAlloc(io, "manifest.json", scratch, .limited(max_manifest)) catch |e| return switch (e) {
        error.FileNotFound => null,
        error.OutOfMemory => error.OutOfMemory,
        else => .{ .name = name, .refused = "manifest.json is unreadable" },
    };
    const tensor: ?[]const u8 = sub.readFileAlloc(io, "direction.safetensors", scratch, .limited(max_tensor)) catch |e| switch (e) {
        error.FileNotFound => null,
        error.OutOfMemory => return error.OutOfMemory,
        else => return .{ .name = name, .refused = "direction.safetensors is unreadable" },
    };
    return try parseProfile(a, scratch, name, manifest, tensor);
}

/// A profile from its manifest and tensor bytes; refused (with the reason) rather than failed. Only the direction is
/// allocated in `a`; parse trees go to `scratch`. Fails only with `error.OutOfMemory`.
pub fn parseProfile(a: std.mem.Allocator, scratch: std.mem.Allocator, name: []const u8, manifest: []const u8, tensor: ?[]const u8) error{OutOfMemory}!Profile {
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, scratch, manifest, .{}) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => .{ .name = name, .refused = "manifest.json is not JSON" },
    };
    if (parsed != .object) return .{ .name = name, .refused = "manifest.json is not an object" };
    const root = parsed.object;
    const format = root.get("format") orelse .null;
    if (format != .string or !std.mem.eql(u8, format.string, manifest_format))
        return .{ .name = name, .refused = "manifest format is not " ++ manifest_format };
    const version = root.get("version") orelse .null;
    if (version != .integer or version.integer != manifest_version) return .{ .name = name, .refused = "unknown manifest version" };
    const hidden = root.get("hidden_size") orelse .null;
    if (hidden != .integer or hidden.integer <= 0 or hidden.integer > max_hidden)
        return .{ .name = name, .refused = "hidden_size is missing or out of range" };
    const sha = root.get("base_config_sha256") orelse .null;
    if (sha != .string or sha.string.len != 64 or !isHex(sha.string))
        return .{ .name = name, .refused = "base_config_sha256 is missing or not 64 hex digits" };
    const bytes = tensor orelse return .{ .name = name, .refused = "direction.safetensors is missing" };
    var p: Profile = .{ .name = name };
    for (&p.config_sha256, sha.string) |*o, c| o.* = std.ascii.toLower(c);
    p.direction = readDirection(a, scratch, bytes, @intCast(hidden.integer)) catch |e| return .{ .name = name, .refused = switch (e) {
        error.ZeroDirection => "the direction is zero",
        error.ShapeMismatch => "the direction's shape is not [hidden_size]",
        error.UnsupportedDtype => "the direction's dtype is not F32, F16 or BF16",
        error.OutOfMemory => return error.OutOfMemory,
        error.Malformed => "direction.safetensors is malformed",
    } };
    var h = std.hash.Wyhash.init(0);
    h.update(manifest);
    h.update(bytes);
    p.hash = h.final();
    return p;
}

fn isHex(s: []const u8) bool {
    for (s) |c| if (!std.ascii.isHex(c)) return false;
    return true;
}

fn element(raw: []const u8, i: usize, f32_dtype: bool, bf16: bool) f32 {
    if (f32_dtype) return @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
    const w = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
    return if (bf16) @bitCast(@as(u32, w) << 16) else @floatCast(@as(f16, @bitCast(w)));
}

const TensorError = error{ Malformed, ShapeMismatch, UnsupportedDtype, ZeroDirection, OutOfMemory };

/// The tensor `direction` of a safetensors file as a unit f32 vector of `hidden` values (`[hidden]` or `[1, hidden]`).
fn readDirection(a: std.mem.Allocator, scratch: std.mem.Allocator, bytes: []const u8, hidden: u32) TensorError![]f32 {
    if (bytes.len < 8) return error.Malformed;
    const hlen = std.mem.readInt(u64, bytes[0..8], .little);
    if (hlen > bytes.len - 8) return error.Malformed;
    const header = bytes[8..][0..@intCast(hlen)];
    const data = bytes[8 + @as(usize, @intCast(hlen)) ..];
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, scratch, header, .{}) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.Malformed,
    };
    if (parsed != .object) return error.Malformed;
    const t = parsed.object.get("direction") orelse return error.Malformed;
    if (t != .object) return error.Malformed;
    const dtype = t.object.get("dtype") orelse return error.Malformed;
    const shape = t.object.get("shape") orelse return error.Malformed;
    const offs = t.object.get("data_offsets") orelse return error.Malformed;
    if (dtype != .string or shape != .array or offs != .array or offs.array.items.len != 2) return error.Malformed;
    var n: u64 = 1;
    for (shape.array.items) |d| {
        if (d != .integer or d.integer < 0) return error.Malformed;
        n = std.math.mul(u64, n, @intCast(d.integer)) catch return error.Malformed;
    }
    const dims = shape.array.items;
    const shaped = (dims.len == 1 or (dims.len == 2 and dims[0].integer == 1)) and n == hidden;
    if (!shaped) return error.ShapeMismatch;
    const f32_dtype = std.mem.eql(u8, dtype.string, "F32");
    const bf16 = std.mem.eql(u8, dtype.string, "BF16");
    if (!f32_dtype and !bf16 and !std.mem.eql(u8, dtype.string, "F16")) return error.UnsupportedDtype;
    const width: usize = if (f32_dtype) 4 else 2;
    const lo = offs.array.items[0];
    const hi = offs.array.items[1];
    if (lo != .integer or hi != .integer or lo.integer < 0 or hi.integer < lo.integer or hi.integer > data.len) return error.Malformed;
    const raw = data[@intCast(lo.integer)..@intCast(hi.integer)];
    if (raw.len != hidden * width) return error.ShapeMismatch;
    var norm: f64 = 0;
    for (0..hidden) |i| {
        const v = element(raw, i, f32_dtype, bf16);
        if (!std.math.isFinite(v)) return error.Malformed;
        norm += @as(f64, v) * v;
    }
    if (norm < 1e-12) return error.ZeroDirection;
    const inv: f64 = 1.0 / @sqrt(norm);
    const out = try a.alloc(f32, hidden);
    for (out, 0..) |*o, i| o.* = @floatCast(@as(f64, element(raw, i, f32_dtype, bf16)) * inv);
    return out;
}

/// The model a request runs on, as far as a profile cares.
pub const Served = struct {
    hidden: u32,
    /// Lowercase hex sha256 of the pack's `config.json`; null when it could not be read.
    config_sha256: ?[64]u8,
};

/// A refusal: the HTTP status and a message that never holds the key.
pub const Refusal = struct { code: u16, msg: []const u8 };

pub const Selected = struct {
    profile: *const Profile,
    profile_idx: u32,
    strength: f32,

    /// Null at strength 0: that request runs plain and shares the plain caches.
    pub fn active(self: Selected) ?Active {
        if (self.strength == 0) return null;
        return .{
            .direction = self.profile.direction,
            .strength = self.strength,
            .profile_idx = self.profile_idx,
            .hash = self.profile.hash,
            .layer_directions = self.profile.layer_directions,
            .hook_point = self.profile.hook_point,
        };
    }
};

pub const Outcome = union(enum) {
    /// No `ablation` field: the byte-identical plain path, no header.
    plain,
    /// Strength 0 included: the header still reports the profile.
    selected: Selected,
    refused: Refusal,
};

const strength_msg = "ablation.strength must be a number in [0, 1]";
const glp_strength_msg = "ablation.strength for GLP profiles must be a number in [0, 8]";

fn bad(msg: []const u8) Outcome {
    return .{ .refused = .{ .code = 400, .msg = msg } };
}

fn unauthorized(msg: []const u8) Outcome {
    return .{ .refused = .{ .code = 401, .msg = msg } };
}

/// Resolves a request body's `ablation` field (null: absent). Checked in order: enabled, key, shape, profile, model.
/// `msg_buf` holds a refusal message naming the profile and outlives the returned outcome.
pub fn resolve(reg: ?*const Registry, field: ?std.json.Value, presented_key: ?[]const u8, served: Served, msg_buf: []u8) Outcome {
    const v = field orelse return .plain;
    const r = reg orelse return bad("ablation is not enabled on this server");
    const presented = presented_key orelse return unauthorized("ablation key missing (X-Ablation-Key header)");
    if (!r.keyMatches(presented)) return unauthorized("ablation key rejected");
    if (v != .object) return bad("ablation must be an object {\"profile\": string, \"strength\": number}");
    var it = v.object.iterator();
    while (it.next()) |kv| {
        if (!std.mem.eql(u8, kv.key_ptr.*, "profile") and !std.mem.eql(u8, kv.key_ptr.*, "strength"))
            return bad(std.fmt.bufPrint(msg_buf, "unknown field 'ablation.{s}'", .{clip(kv.key_ptr.*)}) catch "unknown field in ablation");
    }
    const name_v = v.object.get("profile") orelse return bad("ablation.profile is required");
    if (name_v != .string) return bad("ablation.profile must be a string");
    const name = name_v.string;
    const idx = r.indexOf(name) orelse return bad(std.fmt.bufPrint(msg_buf, "unknown ablation profile '{s}'", .{clip(name)}) catch "unknown ablation profile");
    const p = &r.profiles[idx];
    const max_s: f64 = if (p.is_glp) max_glp_alpha else 1.0;
    const smsg = if (p.is_glp) glp_strength_msg else strength_msg;
    const raw_strength: f32 = if (v.object.get("strength")) |sv| switch (sv) {
        .float => |f| if (std.math.isFinite(f) and f >= 0 and f <= max_s) @as(f32, @floatCast(f)) else return bad(smsg),
        .number_string => |n| blk: {
            const f = std.fmt.parseFloat(f64, n) catch return bad(smsg);
            if (!(std.math.isFinite(f) and f >= 0 and f <= max_s)) return bad(smsg);
            break :blk @floatCast(f);
        },
        .integer => |i| if (i >= 0 and @as(f64, @floatFromInt(i)) <= max_s) @as(f32, @floatFromInt(i)) else return bad(smsg),
        else => return bad(smsg),
    } else if (p.is_glp) p.alpha_default else 1.0;
    const strength: f32 = if (raw_strength == 0) 0 else raw_strength;
    if (p.refused) |why| return bad(std.fmt.bufPrint(msg_buf, "ablation profile '{s}' was refused at load: {s}", .{ p.name, why }) catch "ablation profile was refused at load");
    if (p.direction.len != served.hidden) return bad(std.fmt.bufPrint(msg_buf, "ablation profile '{s}' is for another model (hidden size {d}, the model's is {d})", .{ p.name, p.direction.len, served.hidden }) catch "ablation profile is for another model");
    if (!p.is_glp) {
        const sha = served.config_sha256 orelse return bad("ablation: the model's config.json could not be read to check the profile");
        if (!std.mem.eql(u8, &sha, &p.config_sha256)) return bad(std.fmt.bufPrint(msg_buf, "ablation profile '{s}' is for another model (config.json digest differs)", .{p.name}) catch "ablation profile is for another model");
    }
    return .{ .selected = .{ .profile = p, .profile_idx = idx, .strength = strength } };
}

fn clip(s: []const u8) []const u8 {
    return s[0..@min(s.len, 64)];
}

/// The `X-Ablation` response header line (CRLF-terminated) for `sel`; the profile name is a directory name the
/// operator chose, kept to header-safe bytes.
pub fn headerLine(buf: []u8, sel: Selected) []const u8 {
    var name_buf: [64]u8 = undefined;
    const name = clip(sel.profile.name);
    for (name, 0..) |c, i| name_buf[i] = if (c > 0x20 and c < 0x7f and c != ';') c else '_';
    return std.fmt.bufPrint(buf, "X-Ablation: profile={s}; strength={d:.3}; hash={x:0>16}\r\n", .{ name_buf[0..name.len], sel.strength, sel.profile.hash }) catch "";
}

/// The cache-key word of a session: zero for plain, else sha256 over the profile hash and the exact strength bits,
/// so `HotPrefixCache` and `cache_transfer` never mix plain and ablated rows or two directions or two strengths.
pub fn ablationCacheKey(active: ?Active) [32]u8 {
    var out: [32]u8 = @splat(0);
    const a = active orelse return out;
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("sushi-ablation-v1");
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, a.hash)));
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(u32, @as(u32, @bitCast(a.strength)))));
    h.final(&out);
    return out;
}

/// What a TP step carries for an ablation: `flags` and `strength_bits` for the `rpc.Header` (its `arg` already holds
/// request-id bits), `profile_idx` as one body word.
pub const TpStep = struct { flags: u32 = 0, strength_bits: u32 = 0, profile_idx: u32 = 0 };

pub fn tpStepPayload(active: ?Active) TpStep {
    const a = active orelse return .{};
    return .{ .flags = rpc.Header.flag_ablate, .strength_bits = @bitCast(a.strength), .profile_idx = a.profile_idx };
}

pub const TpStepError = error{ AblationProfileUnknown, AblationStrength };

/// The ablation a rank rebuilds from a step's words against its own registry (checked equal by `fingerprint` at
/// startup); every rank then applies the same projection to the replicated residual stream.
pub fn tpStepActive(reg: *const Registry, flags: u32, strength_bits: u32, profile_idx: u32) TpStepError!?Active {
    if (flags & rpc.Header.flag_ablate == 0) return null;
    if (profile_idx >= reg.profiles.len) return error.AblationProfileUnknown;
    const p = &reg.profiles[profile_idx];
    if (p.refused != null) return error.AblationProfileUnknown;
    const strength: f32 = @bitCast(strength_bits);
    const max_s: f32 = if (p.is_glp) max_glp_alpha else 1.0;
    if (!(std.math.isFinite(strength) and strength > 0 and strength <= max_s)) return error.AblationStrength;
    return .{
        .direction = p.direction,
        .strength = strength,
        .profile_idx = profile_idx,
        .hash = p.hash,
        .layer_directions = p.layer_directions,
        .hook_point = p.hook_point,
    };
}

/// `y -= s (y . r) r` over one `[hidden]` row in f32, `r` a unit direction. Strength 0 touches no bit.
pub fn project(y: []f32, r: []const f32, s: f32) void {
    if (s == 0) return;
    const k = s * dotRow(y, r);
    for (y, r) |*a, b| a.* -= k * b;
}

/// `project` of every `hidden`-wide row of `y`: `[L, hidden]` and `[L, hc, hidden]` alike.
pub fn projectRows(y: []f32, hidden: usize, r: []const f32, s: f32) void {
    var row: usize = 0;
    while (row + hidden <= y.len) : (row += hidden) project(y[row..][0..hidden], r, s);
}

/// The projection of an FFN output an expand already wrote into the stream (`x2 = post * out + comb^T x1`, `[L, hc, hidden]`,
/// `x1` the stream copies before the write, `comb` `[L, hc, hc]`): copy k's component of the output along `r` is
/// `x2_k . r - sum_j comb[j, k] (x1_j . r)`, so the stream ends as the expand of the projected output would.
pub fn projectExpanded(x2: []f32, x1: []const f32, comb: []const f32, L: usize, hc: usize, hidden: usize, r: []const f32, s: f32) void {
    if (s == 0) return;
    var d1: [16]f32 = undefined;
    std.debug.assert(hc <= d1.len);
    for (0..L) |l| {
        for (0..hc) |j| d1[j] = dotRow(x1[(l * hc + j) * hidden ..][0..hidden], r);
        for (0..hc) |k| {
            var mixed: f32 = 0;
            for (0..hc) |j| mixed += comb[l * hc * hc + j * hc + k] * d1[j];
            const row = x2[(l * hc + k) * hidden ..][0..hidden];
            const share = (dotRow(row, r) - mixed) * s;
            for (row, r) |*a, b| a.* -= share * b;
        }
    }
}

fn dotRow(a: []const f32, b: []const f32) f32 {
    var d: f32 = 0;
    for (a, b) |x, y| d += x * y;
    return d;
}
