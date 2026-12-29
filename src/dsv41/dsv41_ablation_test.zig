//! Host tier (no Metal): profile loading, key file, request resolution, header, cache key, TP step word and projection oracle.
const std = @import("std");
const abl = @import("../ablation.zig");
const rpc = @import("../tp/rpc.zig");
const expectError = @import("../test_expect.zig").expectError;

const testing = std.testing;

const sha_a = "abababababababababababababababababababababababababababababababab";
const key = "kkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkk";

fn manifest(comptime extra: []const u8) []const u8 {
    return "{\"format\":\"mlx-serve-ablation\",\"version\":1,\"hidden_size\":4,\"base_config_sha256\":\"" ++ sha_a ++ "\"" ++ extra ++ "}";
}

fn f32Bytes(v: [4]f32) [16]u8 {
    var out: [16]u8 = undefined;
    for (v, 0..) |x, i| std.mem.writeInt(u32, out[i * 4 ..][0..4], @bitCast(x), .little);
    return out;
}

fn safetensors(a: std.mem.Allocator, name: []const u8, dtype: []const u8, shape: []const u8, data: []const u8) ![]u8 {
    const header = try std.fmt.allocPrint(a, "{{\"{s}\":{{\"dtype\":\"{s}\",\"shape\":{s},\"data_offsets\":[0,{d}]}}}}", .{ name, dtype, shape, data.len });
    const out = try a.alloc(u8, 8 + header.len + data.len);
    std.mem.writeInt(u64, out[0..8], header.len, .little);
    @memcpy(out[8..][0..header.len], header);
    @memcpy(out[8 + header.len ..], data);
    return out;
}

fn tensorF32(a: std.mem.Allocator, v: [4]f32) ![]u8 {
    return safetensors(a, "direction", "F32", "[4]", &f32Bytes(v));
}

test "profile: a valid pair gives a unit direction and a Wyhash over manifest then tensor" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const t = try tensorF32(a, .{ 3, 0, 4, 0 });
    const m = manifest(",\"source\":{\"method\":\"difference of means\",\"layer\":17,\"position\":-2}");
    const p = try abl.parseProfile(a, a, "p", m, t);
    try testing.expect(p.refused == null);
    try testing.expectApproxEqAbs(@as(f32, 0.6), p.direction[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.8), p.direction[2], 1e-6);
    var h = std.hash.Wyhash.init(0);
    h.update(m);
    h.update(t);
    try testing.expectEqual(h.final(), p.hash);
    const t2 = try safetensors(a, "direction", "F32", "[1,4]", &f32Bytes(.{ 1, 0, 0, 0 }));
    try testing.expect((try abl.parseProfile(a, a, "q", manifest(""), t2)).refused == null);
}

test "profile: bf16 and f16 directions are widened to f32" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const bf = [4]u16{ 0x3f80, 0, 0, 0 };
    const f16v = [4]u16{ 0x3c00, 0, 0, 0 };
    const pb = try abl.parseProfile(a, a, "b", manifest(""), try safetensors(a, "direction", "BF16", "[4]", std.mem.sliceAsBytes(&bf)));
    const ph = try abl.parseProfile(a, a, "h", manifest(""), try safetensors(a, "direction", "F16", "[4]", std.mem.sliceAsBytes(&f16v)));
    try testing.expectEqual(@as(f32, 1), pb.direction[0]);
    try testing.expectEqual(@as(f32, 1), ph.direction[0]);
}

test "profile: each malformed input is refused by name and holds no direction" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ok = try tensorF32(a, .{ 1, 0, 0, 0 });
    const nonfinite = try tensorF32(a, .{ std.math.inf(f32), 0, 0, 0 });
    const cases = [_]struct { m: []const u8, t: ?[]const u8, why: []const u8 }{
        .{ .m = "nope", .t = ok, .why = "not JSON" },
        .{ .m = "[]", .t = ok, .why = "not an object" },
        .{ .m = "{\"format\":\"other\",\"version\":1}", .t = ok, .why = "format" },
        .{ .m = "{\"format\":\"mlx-serve-ablation\",\"version\":2,\"hidden_size\":4}", .t = ok, .why = "version" },
        .{ .m = "{\"format\":\"mlx-serve-ablation\",\"version\":1,\"hidden_size\":0}", .t = ok, .why = "hidden_size" },
        .{ .m = "{\"format\":\"mlx-serve-ablation\",\"version\":1,\"hidden_size\":4}", .t = ok, .why = "base_config_sha256" },
        .{ .m = manifest(""), .t = null, .why = "missing" },
        .{ .m = manifest(""), .t = try safetensors(a, "direction", "F32", "[3]", &f32Bytes(.{ 1, 0, 0, 0 })), .why = "shape" },
        .{ .m = manifest(""), .t = try safetensors(a, "direction", "I32", "[4]", &f32Bytes(.{ 1, 0, 0, 0 })), .why = "dtype" },
        .{ .m = manifest(""), .t = try safetensors(a, "other", "F32", "[4]", &f32Bytes(.{ 1, 0, 0, 0 })), .why = "malformed" },
        .{ .m = manifest(""), .t = try tensorF32(a, .{ 0, 0, 0, 0 }), .why = "zero" },
        .{ .m = manifest(""), .t = nonfinite, .why = "malformed" },
        .{ .m = manifest(""), .t = "short", .why = "malformed" },
    };
    for (cases) |c| {
        const p = try abl.parseProfile(a, a, "bad", c.m, c.t);
        const why = p.refused orelse return error.TestExpectedRefusal;
        try testing.expect(std.mem.indexOf(u8, why, c.why) != null);
        try testing.expectEqual(@as(usize, 0), p.direction.len);
    }
}

fn tmpPath(tmp: *testing.TmpDir, buf: []u8) ![]const u8 {
    return buf[0..try tmp.dir.realPath(testing.io, buf)];
}

fn zpath(a: std.mem.Allocator, dir: []const u8, name: []const u8) ![:0]u8 {
    const joined = try std.fs.path.join(a, &.{ dir, name });
    defer a.free(joined);
    return a.dupeSentinel(u8, joined, 0);
}

test "key file: mode, owner, length, symlink and trim rules" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpPath(&tmp, &buf);
    const a = testing.allocator;
    const path = try zpath(a, root, "key");
    defer a.free(path);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "key", .data = key ++ "\n" });
    _ = std.c.chmod(path, 0o644);
    try expectError(error.GroupOrOtherAccess, abl.loadKeyFile(path));
    _ = std.c.chmod(path, 0o640);
    try expectError(error.GroupOrOtherAccess, abl.loadKeyFile(path));
    _ = std.c.chmod(path, 0o700);
    try expectError(error.GroupOrOtherAccess, abl.loadKeyFile(path));
    _ = std.c.chmod(path, 0o600);
    var want: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(key, &want, .{});
    try testing.expectEqualSlices(u8, &want, &(try abl.loadKeyFile(path)));
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "key", .data = "  " ++ key ++ " \r\n" });
    try testing.expectEqualSlices(u8, &want, &(try abl.loadKeyFile(path)));
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "key", .data = "short\n" });
    try expectError(error.TooShort, abl.loadKeyFile(path));
    const big = try a.alloc(u8, 4096);
    defer a.free(big);
    @memset(big, 'k');
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "key", .data = big });
    try expectError(error.TooLong, abl.loadKeyFile(path));
    const root_z = try a.dupeSentinel(u8, root, 0);
    defer a.free(root_z);
    try expectError(error.NotRegular, abl.loadKeyFile(root_z));
    const link = try zpath(a, root, "link");
    defer a.free(link);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "key", .data = key });
    try testing.expect(std.c.symlink(path, link) == 0);
    try expectError(error.NotRegular, abl.loadKeyFile(link));
    try expectError(error.Unreadable, abl.loadKeyFile("/nonexistent/key"));
    try testing.expectEqualStrings("mode must be 0600 (no group or other access)", abl.keyErrorReason(error.GroupOrOtherAccess));
}

fn digestOf(k: []const u8) [32]u8 {
    var d: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(k, &d, .{});
    return d;
}

fn testRegistry(a: std.mem.Allocator) !abl.Registry {
    var reg: abl.Registry = .{ .arena = .init(a), .profiles = &.{}, .key_digest = digestOf(key) };
    const aa = reg.arena.allocator();
    const ps = try aa.alloc(abl.Profile, 2);
    ps[0] = try abl.parseProfile(aa, aa, "good", manifest(",\"source\":{\"layer\":17}"), try tensorF32(aa, .{ 1, 0, 0, 0 }));
    ps[1] = try abl.parseProfile(aa, aa, "broken", "{}", null);
    reg.profiles = ps;
    return reg;
}

fn json(a: std.mem.Allocator, text: []const u8) !std.json.Value {
    return std.json.parseFromSliceLeaky(std.json.Value, a, text, .{});
}

const served_ok: abl.Served = .{ .hidden = 4, .config_sha256 = sha_a.* };

test "registry: profiles load from a directory in name order, a bad one kept refused, a non-profile entry skipped" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try tmp.dir.createDir(testing.io, "zeta", .default_dir);
    try tmp.dir.createDir(testing.io, "alpha", .default_dir);
    try tmp.dir.createDir(testing.io, "empty", .default_dir);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "zeta/manifest.json", .data = manifest("") });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "zeta/direction.safetensors", .data = try tensorF32(a, .{ 0, 1, 0, 0 }) });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "alpha/manifest.json", .data = "garbage" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "stray.txt", .data = "x" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    var reg = try abl.Registry.load(testing.allocator, testing.io, try tmpPath(&tmp, &buf), digestOf(key));
    defer reg.deinit();
    try testing.expectEqual(@as(usize, 2), reg.profiles.len);
    try testing.expectEqualStrings("alpha", reg.profiles[0].name);
    try testing.expect(reg.profiles[0].refused != null);
    try testing.expectEqualStrings("zeta", reg.profiles[1].name);
    try testing.expect(reg.profiles[1].refused == null);
    try testing.expectEqual(@as(?u32, 1), reg.indexOf("zeta"));
    try expectError(error.ProfilesUnreadable, abl.Registry.load(testing.allocator, testing.io, "/nonexistent/profiles", digestOf(key)));
}

test "registry: the fingerprint moves with a profile's bytes and name, not with the key" {
    var a1 = try testRegistry(testing.allocator);
    defer a1.deinit();
    var a2 = try testRegistry(testing.allocator);
    defer a2.deinit();
    a2.key_digest = digestOf("a-different-key-of-at-least-32-bytes!!");
    try testing.expectEqualSlices(u8, &a1.fingerprint(), &a2.fingerprint());
    a2.profiles[0].hash ^= 1;
    try testing.expect(!std.mem.eql(u8, &a1.fingerprint(), &a2.fingerprint()));
}

test "resolve: a request without the field is plain, with no key and no registry needed" {
    var buf: [256]u8 = undefined;
    try testing.expect(abl.resolve(null, null, null, served_ok, &buf) == .plain);
    var reg = try testRegistry(testing.allocator);
    defer reg.deinit();
    try testing.expect(abl.resolve(&reg, null, null, served_ok, &buf) == .plain);
}

test "resolve: every refusal row, in order, and the key never in a message" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var reg = try testRegistry(testing.allocator);
    defer reg.deinit();
    var buf: [256]u8 = undefined;
    const Case = struct { reg: ?*const abl.Registry, field: []const u8, key: ?[]const u8, served: abl.Served, code: u16, says: []const u8 };
    const other: abl.Served = .{ .hidden = 4, .config_sha256 = @splat('c') };
    const g = "{\"profile\":\"good\"}";
    const cases = [_]Case{
        .{ .reg = null, .field = g, .key = key, .served = served_ok, .code = 400, .says = "not enabled" },
        .{ .reg = &reg, .field = g, .key = null, .served = served_ok, .code = 401, .says = "missing" },
        .{ .reg = &reg, .field = g, .key = "wrong-key-of-another-length", .served = served_ok, .code = 401, .says = "rejected" },
        .{ .reg = &reg, .field = "{\"profile\":\"nope\"}", .key = "wrong", .served = served_ok, .code = 401, .says = "rejected" },
        .{ .reg = &reg, .field = "\"good\"", .key = key, .served = served_ok, .code = 400, .says = "must be an object" },
        .{ .reg = &reg, .field = "{\"profile\":\"good\",\"strenght\":1}", .key = key, .served = served_ok, .code = 400, .says = "unknown field" },
        .{ .reg = &reg, .field = "{\"strength\":1}", .key = key, .served = served_ok, .code = 400, .says = "profile is required" },
        .{ .reg = &reg, .field = "{\"profile\":7}", .key = key, .served = served_ok, .code = 400, .says = "must be a string" },
        .{ .reg = &reg, .field = "{\"profile\":\"good\",\"strength\":1.5}", .key = key, .served = served_ok, .code = 400, .says = "[0, 1]" },
        .{ .reg = &reg, .field = "{\"profile\":\"good\",\"strength\":-0.1}", .key = key, .served = served_ok, .code = 400, .says = "[0, 1]" },
        .{ .reg = &reg, .field = "{\"profile\":\"good\",\"strength\":2}", .key = key, .served = served_ok, .code = 400, .says = "[0, 1]" },
        .{ .reg = &reg, .field = "{\"profile\":\"good\",\"strength\":\"1\"}", .key = key, .served = served_ok, .code = 400, .says = "[0, 1]" },
        .{ .reg = &reg, .field = "{\"profile\":\"good\",\"strength\":1e999}", .key = key, .served = served_ok, .code = 400, .says = "[0, 1]" },
        .{ .reg = &reg, .field = "{\"profile\":\"nope\"}", .key = key, .served = served_ok, .code = 400, .says = "unknown ablation profile 'nope'" },
        .{ .reg = &reg, .field = "{\"profile\":\"broken\"}", .key = key, .served = served_ok, .code = 400, .says = "refused at load" },
        .{ .reg = &reg, .field = g, .key = key, .served = .{ .hidden = 8, .config_sha256 = sha_a.* }, .code = 400, .says = "hidden size" },
        .{ .reg = &reg, .field = g, .key = key, .served = .{ .hidden = 4, .config_sha256 = null }, .code = 400, .says = "could not be read" },
        .{ .reg = &reg, .field = g, .key = key, .served = other, .code = 400, .says = "digest differs" },
    };
    for (cases) |c| {
        const o = abl.resolve(c.reg, try json(a, c.field), c.key, c.served, &buf);
        const r = switch (o) {
            .refused => |r| r,
            else => return error.TestExpectedRefusal,
        };
        try testing.expectEqual(c.code, r.code);
        try testing.expect(std.mem.indexOf(u8, r.msg, c.says) != null);
        try testing.expect(std.mem.indexOf(u8, r.msg, key) == null);
        if (c.key) |k| try testing.expect(std.mem.indexOf(u8, r.msg, k) == null);
    }
}

test "resolve: selected carries the strength, defaults to 1, trims the presented key, and strength 0 runs plain" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var reg = try testRegistry(testing.allocator);
    defer reg.deinit();
    var buf: [256]u8 = undefined;
    const half = abl.resolve(&reg, try json(a, "{\"profile\":\"good\",\"strength\":0.5}"), key ++ "\n", served_ok, &buf);
    try testing.expect(half == .selected and half.selected.strength == 0.5);
    try testing.expectEqual(@as(u32, 0), half.selected.profile_idx);
    try testing.expect(half.selected.active() != null);
    const dflt = abl.resolve(&reg, try json(a, "{\"profile\":\"good\"}"), key, served_ok, &buf);
    try testing.expect(dflt == .selected and dflt.selected.strength == 1.0);
    const int_one = abl.resolve(&reg, try json(a, "{\"profile\":\"good\",\"strength\":1}"), key, served_ok, &buf);
    try testing.expect(int_one == .selected and int_one.selected.strength == 1.0);
    const zero = abl.resolve(&reg, try json(a, "{\"profile\":\"good\",\"strength\":0}"), key, served_ok, &buf);
    try testing.expect(zero == .selected and zero.selected.strength == 0);
    try testing.expect(zero.selected.active() == null);
}

test "header: names the profile, strength to three places and the 16-hex hash, header-safe" {
    var reg = try testRegistry(testing.allocator);
    defer reg.deinit();
    reg.profiles[0].hash = 0x3c2451d36bd7b8ad;
    var buf: [256]u8 = undefined;
    const sel: abl.Selected = .{ .profile = &reg.profiles[0], .profile_idx = 0, .strength = 1 };
    try testing.expectEqualStrings("X-Ablation: profile=good; strength=1.000; hash=3c2451d36bd7b8ad\r\n", abl.headerLine(&buf, sel));
    var odd = reg.profiles[0];
    odd.name = "a;b c\r\nd";
    odd.hash = 0xab;
    const h = abl.headerLine(&buf, .{ .profile = &odd, .profile_idx = 0, .strength = 0.5 });
    try testing.expectEqualStrings("X-Ablation: profile=a_b_c__d; strength=0.500; hash=00000000000000ab\r\n", h);
}

test "cache key: zero for plain, distinct per direction and per strength, stable across calls" {
    var reg = try testRegistry(testing.allocator);
    defer reg.deinit();
    const zero: [32]u8 = @splat(0);
    try testing.expectEqualSlices(u8, &zero, &abl.ablationCacheKey(null));
    const full = abl.Selected{ .profile = &reg.profiles[0], .profile_idx = 0, .strength = 1 };
    const half = abl.Selected{ .profile = &reg.profiles[0], .profile_idx = 0, .strength = 0.5 };
    const k1 = abl.ablationCacheKey(full.active());
    try testing.expect(!std.mem.eql(u8, &k1, &zero));
    try testing.expect(!std.mem.eql(u8, &k1, &abl.ablationCacheKey(half.active())));
    try testing.expectEqualSlices(u8, &k1, &abl.ablationCacheKey(full.active()));
    var other = reg.profiles[0];
    other.hash +%= 1;
    try testing.expect(!std.mem.eql(u8, &k1, &abl.ablationCacheKey((abl.Selected{ .profile = &other, .profile_idx = 0, .strength = 1 }).active())));
    try testing.expect(!std.mem.eql(u8, &abl.ablationCacheKey(full.active()), &abl.ablationCacheKey((abl.Selected{ .profile = &reg.profiles[0], .profile_idx = 0, .strength = 0.5000001 }).active())));
}

test "tp step: flag and strength ride the header, the profile index one body word, and a rank rebuilds the same ablation" {
    var reg = try testRegistry(testing.allocator);
    defer reg.deinit();
    const plain = abl.tpStepPayload(null);
    try testing.expectEqual(@as(u32, 0), plain.flags);
    try testing.expectEqual(@as(u32, 0), plain.strength_bits);
    const sel = abl.Selected{ .profile = &reg.profiles[0], .profile_idx = 0, .strength = 0.75 };
    const step = abl.tpStepPayload(sel.active());
    try testing.expectEqual(rpc.Header.flag_ablate, step.flags);
    try testing.expectEqual(@as(u32, @bitCast(@as(f32, 0.75))), step.strength_bits);
    const h: rpc.Header = .{ .flags = step.flags, .strength_bits = step.strength_bits };
    try testing.expect(h.hasAblate());
    const rebuilt = (try abl.tpStepActive(&reg, step.flags, step.strength_bits, step.profile_idx)).?;
    try testing.expectEqualSlices(f32, sel.active().?.direction, rebuilt.direction);
    try testing.expectEqual(@as(f32, 0.75), rebuilt.strength);
    try testing.expectEqualSlices(u8, &abl.ablationCacheKey(sel.active()), &abl.ablationCacheKey(rebuilt));
    try testing.expect((try abl.tpStepActive(&reg, 0, 0, 0)) == null);
    try expectError(error.AblationProfileUnknown, abl.tpStepActive(&reg, step.flags, step.strength_bits, 9));
    try expectError(error.AblationProfileUnknown, abl.tpStepActive(&reg, step.flags, step.strength_bits, 1));
    try expectError(error.AblationStrength, abl.tpStepActive(&reg, step.flags, @bitCast(@as(f32, 0)), 0));
    try expectError(error.AblationStrength, abl.tpStepActive(&reg, step.flags, @bitCast(@as(f32, 1.5)), 0));
    try expectError(error.AblationStrength, abl.tpStepActive(&reg, step.flags, @bitCast(std.math.nan(f32)), 0));
}

fn dot64(y: []const f32, r: []const f32) f64 {
    var s: f64 = 0;
    for (y, r) |a, b| s += @as(f64, a) * b;
    return s;
}

fn unit(comptime n: usize, seed: u64) [n]f32 {
    var prng = std.Random.DefaultPrng.init(seed);
    var v: [n]f32 = undefined;
    var norm: f64 = 0;
    for (&v) |*x| {
        x.* = prng.random().floatNorm(f32);
        norm += @as(f64, x.*) * x.*;
    }
    for (&v) |*x| x.* /= @floatCast(@sqrt(norm));
    return v;
}

test "projection: y - s (y.r) r matches an f64 oracle, strength 1 leaves no component, strength 0 leaves every bit" {
    const n = 64;
    const r = unit(n, 1);
    var y = unit(n, 2);
    for (&y) |*x| x.* *= 7;
    for ([_]f32{ 1, 0.5, 0.125 }) |s| {
        var got = y;
        abl.project(&got, &r, s);
        const d = dot64(&y, &r);
        for (got, y, r) |g, orig, ri| {
            const want: f64 = @as(f64, orig) - @as(f64, s) * d * ri;
            try testing.expectApproxEqAbs(@as(f32, @floatCast(want)), g, 1e-5);
        }
        try testing.expectApproxEqAbs(@as(f64, 1 - s) * d, dot64(&got, &r), 1e-4);
    }
    var same = y;
    abl.project(&same, &r, 0);
    try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.asBytes(&y)), std.mem.bytesAsSlice(u32, std.mem.asBytes(&same)));
}

test "projection: rows of [L, hidden] and [L, hc, hidden] are each projected on their own" {
    const hidden = 16;
    const rows = 3 * 4;
    const r = unit(hidden, 3);
    var y: [rows * hidden]f32 = undefined;
    for (&y, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 11)) - 4.5;
    var got = y;
    abl.projectRows(&got, hidden, &r, 1);
    for (0..rows) |row| {
        const base = y[row * hidden ..][0..hidden];
        var want = base.*;
        abl.project(&want, &r, 1);
        try testing.expectEqualSlices(f32, &want, got[row * hidden ..][0..hidden]);
        try testing.expectApproxEqAbs(@as(f64, 0), dot64(got[row * hidden ..][0..hidden], &r), 1e-5);
    }
}

test "projection: an FFN write already expanded into the stream ends as the expand of the ablated output would" {
    const L = 2;
    const hc = 4;
    const hidden = 8;
    const r = unit(hidden, 4);
    const s: f32 = 0.6;
    var prng = std.Random.DefaultPrng.init(5);
    var x1: [L * hc * hidden]f32 = undefined;
    var out: [L * hidden]f32 = undefined;
    var post: [L * hc]f32 = undefined;
    var comb: [L * hc * hc]f32 = undefined;
    for (&x1) |*v| v.* = prng.random().floatNorm(f32);
    for (&out) |*v| v.* = prng.random().floatNorm(f32);
    for (&post) |*v| v.* = prng.random().float(f32) + 0.5;
    for (&comb) |*v| v.* = prng.random().float(f32);
    // expand(out) = post[k] * out + sum_j comb[j][k] * x1[j]
    const expand = struct {
        fn run(dst: []f32, o: []const f32, p: []const f32, c: []const f32, x: []const f32) void {
            for (0..L) |l| for (0..hc) |k| for (0..hidden) |d| {
                var acc: f32 = p[l * hc + k] * o[l * hidden + d];
                for (0..hc) |j| acc += c[l * hc * hc + j * hc + k] * x[(l * hc + j) * hidden + d];
                dst[(l * hc + k) * hidden + d] = acc;
            };
        }
    }.run;
    var x2: [L * hc * hidden]f32 = undefined;
    expand(&x2, &out, &post, &comb, &x1);
    var ablated_out = out;
    abl.projectRows(&ablated_out, hidden, &r, s);
    var want: [L * hc * hidden]f32 = undefined;
    expand(&want, &ablated_out, &post, &comb, &x1);
    abl.projectExpanded(&x2, &x1, &comb, L, hc, hidden, &r, s);
    for (want, x2) |w, g| try testing.expectApproxEqAbs(w, g, 1e-4);
}

test "resolve: strength is range-checked as parsed, before narrowing to f32, and zero is always positive zero" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var reg = try testRegistry(testing.allocator);
    defer reg.deinit();
    var buf: [256]u8 = undefined;
    for ([_][]const u8{ "1.00000001", "1.0000000000000002", "-1e-50", "-0.0000000001", "NaN" }) |text| {
        const field = std.fmt.allocPrint(a, "{{\"profile\":\"good\",\"strength\":{s}}}", .{text}) catch unreachable;
        const o = abl.resolve(&reg, json(a, field) catch continue, key, served_ok, &buf);
        try testing.expect(o == .refused and o.refused.code == 400);
    }
    const neg_zero = abl.resolve(&reg, try json(a, "{\"profile\":\"good\",\"strength\":-0.0}"), key, served_ok, &buf);
    try testing.expect(neg_zero == .selected and neg_zero.selected.active() == null);
    try testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(neg_zero.selected.strength)));
    var hdr: [256]u8 = undefined;
    try testing.expect(std.mem.indexOf(u8, abl.headerLine(&hdr, neg_zero.selected), "strength=0.000;") != null);
    const just_under = abl.resolve(&reg, try json(a, "{\"profile\":\"good\",\"strength\":0.99999999}"), key, served_ok, &buf);
    try testing.expect(just_under == .selected and just_under.selected.strength <= 1);
}

test "profile: source.layer is metadata, so a matching-config profile for the terminal site (layer == layers) is served" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var reg: abl.Registry = .{ .arena = .init(testing.allocator), .profiles = &.{}, .key_digest = digestOf(key) };
    defer reg.deinit();
    const aa = reg.arena.allocator();
    const ps = try aa.alloc(abl.Profile, 3);
    for (ps, [_][]const u8{ ",\"source\":{\"layer\":40}", ",\"source\":{\"layer\":4000}", ",\"source\":{\"layer\":-1}" }) |*p, extra| {
        p.* = try abl.parseProfile(aa, a, "p", std.fmt.allocPrint(a, "{{\"format\":\"mlx-serve-ablation\",\"version\":1,\"hidden_size\":4,\"base_config_sha256\":\"{s}\"{s}}}", .{ sha_a, extra }) catch unreachable, try tensorF32(a, .{ 1, 0, 0, 0 }));
        try testing.expect(p.refused == null);
    }
    reg.profiles = ps;
    reg.profiles[0].name = "terminal";
    var msg: [256]u8 = undefined;
    const o = abl.resolve(&reg, try json(a, "{\"profile\":\"terminal\"}"), key, served_ok, &msg);
    try testing.expect(o == .selected);
}

test "profile: only the direction lives in the registry allocator, parse trees and refusals leave nothing there" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tight: [16]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&tight);
    const p = try abl.parseProfile(fba.allocator(), a, "p", manifest(",\"source\":{\"layer\":3}"), try tensorF32(a, .{ 1, 2, 3, 4 }));
    try testing.expect(p.refused == null);
    try testing.expectEqual(@as(usize, 16), fba.end_index);
    var none: [0]u8 = undefined;
    var empty = std.heap.FixedBufferAllocator.init(&none);
    const zero = try abl.parseProfile(empty.allocator(), a, "z", manifest(""), try tensorF32(a, .{ 0, 0, 0, 0 }));
    try testing.expect(zero.refused != null);
    const bad_shape = try abl.parseProfile(empty.allocator(), a, "s", manifest(""), try safetensors(a, "direction", "F32", "[3]", &f32Bytes(.{ 1, 0, 0, 0 })));
    try testing.expect(bad_shape.refused != null);
}

test "profile: an allocation failure fails the parse with OutOfMemory, never a refusal of valid input" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const t = try tensorF32(a, .{ 1, 2, 3, 4 });
    var small: [8]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&small);
    try expectError(error.OutOfMemory, abl.parseProfile(fba.allocator(), a, "p", manifest(""), t));
    var failed_once = false;
    for (0..64) |fail_at| {
        var backing = std.heap.ArenaAllocator.init(testing.allocator);
        defer backing.deinit();
        var failing = std.testing.FailingAllocator.init(backing.allocator(), .{ .fail_index = fail_at });
        if (abl.parseProfile(a, failing.allocator(), "p", manifest(""), t)) |p| {
            try testing.expect(p.refused == null);
        } else |e| {
            try testing.expectEqual(error.OutOfMemory, e);
            failed_once = true;
        }
    }
    try testing.expect(failed_once);
}

fn appendGgufStr(buf: *std.ArrayList(u8), a: std.mem.Allocator, s: []const u8) !void {
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, s.len, .little);
    try buf.appendSlice(a, &len_le);
    try buf.appendSlice(a, s);
}

fn appendGgufU32(buf: *std.ArrayList(u8), a: std.mem.Allocator, v: u32) !void {
    var le: [4]u8 = undefined;
    std.mem.writeInt(u32, &le, v, .little);
    try buf.appendSlice(a, &le);
}

fn appendGgufU64(buf: *std.ArrayList(u8), a: std.mem.Allocator, v: u64) !void {
    var le: [8]u8 = undefined;
    std.mem.writeInt(u64, &le, v, .little);
    try buf.appendSlice(a, &le);
}

fn appendGgufF32(buf: *std.ArrayList(u8), a: std.mem.Allocator, v: f32) !void {
    try appendGgufU32(buf, a, @bitCast(v));
}

fn buildTestGlpGguf(
    a: std.mem.Allocator,
    spec_ver: u32,
    hook_point: ?[]const u8,
    alpha: f32,
    layers: []const usize,
    vecs: []const []const f32,
    override_sha: ?[]const u8,
    override_layers_csv: ?[]const u8,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "GGUF");
    try appendGgufU32(&out, a, 3);
    try appendGgufU64(&out, a, layers.len);

    var n_kv: u64 = 4;
    if (hook_point != null) n_kv += 1;
    if (override_sha != null) n_kv += 1;
    if (override_layers_csv != null) n_kv += 1;
    try appendGgufU64(&out, a, n_kv);

    try appendGgufStr(&out, a, "glp.spec_version");
    try appendGgufU32(&out, a, 4);
    try appendGgufU32(&out, a, spec_ver);

    try appendGgufStr(&out, a, "glp.mode");
    try appendGgufU32(&out, a, 8);
    try appendGgufStr(&out, a, "project");

    try appendGgufStr(&out, a, "glp.rank");
    try appendGgufU32(&out, a, 4);
    try appendGgufU32(&out, a, 1);

    try appendGgufStr(&out, a, "glp.alpha_default");
    try appendGgufU32(&out, a, 6);
    try appendGgufF32(&out, a, alpha);

    if (hook_point) |hp| {
        try appendGgufStr(&out, a, "glp.hook_point");
        try appendGgufU32(&out, a, 8);
        try appendGgufStr(&out, a, hp);
    }
    if (override_sha) |sha| {
        try appendGgufStr(&out, a, "glp.content_sha256");
        try appendGgufU32(&out, a, 8);
        try appendGgufStr(&out, a, sha);
    }
    if (override_layers_csv) |csv| {
        try appendGgufStr(&out, a, "glp.layer_ids_zero_based");
        try appendGgufU32(&out, a, 8);
        try appendGgufStr(&out, a, csv);
    }

    var off: u64 = 0;
    for (layers, vecs) |li, v| {
        var nbuf: [64]u8 = undefined;
        const tname = std.fmt.bufPrint(&nbuf, "direction.{d}", .{li}) catch unreachable;
        try appendGgufStr(&out, a, tname);
        try appendGgufU32(&out, a, 1);
        try appendGgufU64(&out, a, v.len);
        try appendGgufU32(&out, a, 0);
        try appendGgufU64(&out, a, off);
        off += @as(u64, v.len) * 4;
    }

    const aligned = std.mem.alignForward(usize, out.items.len, 32);
    while (out.items.len < aligned) try out.append(a, 0);
    for (vecs) |v| {
        for (v) |x| try appendGgufF32(&out, a, x);
    }
    return out.toOwnedSlice(a);
}

test "GLP GGUF v3 parser validates per-layer steering, hook point, alpha, TP round-trip, and fail-closed gates" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const v1 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    const v2 = [_]f32{ 0.0, 1.0, 0.0, 0.0 };
    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    for ([_][]const f32{ &v1, &v2 }) |vec| {
        for (vec) |x| {
            var le: [4]u8 = undefined;
            std.mem.writeInt(u32, &le, @bitCast(x), .little);
            sha.update(&le);
        }
    }
    const digest = sha.finalResult();
    var hex: [64]u8 = undefined;
    const hc = "0123456789abcdef";
    for (digest, 0..) |b, i| {
        hex[i * 2] = hc[b >> 4];
        hex[i * 2 + 1] = hc[b & 0xf];
    }

    const good_bytes = try buildTestGlpGguf(a, 3, "hc_fold_pre_engram", 1.5, &.{ 11, 20 }, &.{ &v1, &v2 }, &hex, "11,20");
    const prof = try abl.parseGlpGguf(a, a, "test-glp", good_bytes);
    try testing.expectEqual(@as(?[]const u8, null), prof.refused);
    try testing.expect(prof.is_glp);
    try testing.expectEqual(abl.HookPoint.hc_fold_pre_engram, prof.hook_point);
    try testing.expectEqual(@as(u32, 2), prof.layer_count);
    try testing.expectApproxEqAbs(@as(f32, 1.5), prof.alpha_default, 1e-6);

    const sel = abl.Selected{ .profile = &prof, .profile_idx = 0, .strength = 1.5 };
    const act = sel.active().?;
    try testing.expect(!act.appliesToEmbedding());
    try testing.expectEqual(@as(?abl.Active, null), act.forLayer(0));
    try testing.expectEqual(@as(?abl.Active, null), act.forLayer(37));
    const l11 = act.forLayer(11).?;
    const l20 = act.forLayer(20).?;
    try testing.expectApproxEqAbs(@as(f32, 1.0), l11.direction[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 1.0), l20.direction[1], 1e-6);
    try testing.expect(l11.hash != l20.hash);

    var key_digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash("test-secret-ablation-key-0123456789abcdef", &key_digest, .{});
    const profs = try a.dupe(abl.Profile, &.{prof});
    const reg = abl.Registry{ .arena = std.heap.ArenaAllocator.init(testing.allocator), .profiles = profs, .key_digest = key_digest };
    const wire = abl.tpStepPayload(act);
    const rebuilt = (try abl.tpStepActive(&reg, wire.flags, wire.strength_bits, wire.profile_idx)).?;
    try testing.expectApproxEqAbs(@as(f32, 1.5), rebuilt.strength, 1e-6);
    try testing.expect(rebuilt.forLayer(11) != null);
    try testing.expect(rebuilt.forLayer(12) == null);

    // Per-request HTTP JSON resolution with default GLP alpha and alpha > 1.0.
    var msg_buf: [256]u8 = undefined;
    const raw_key = "test-secret-ablation-key-0123456789abcdef";
    const parsed_def = try std.json.parseFromSlice(std.json.Value, a, "{\"profile\":\"test-glp\"}", .{});
    const out_def = abl.resolve(&reg, parsed_def.value, raw_key, .{ .hidden = 4, .config_sha256 = null }, &msg_buf);
    switch (out_def) {
        .selected => |s| try testing.expectApproxEqAbs(@as(f32, 1.5), s.strength, 1e-6),
        else => return error.TestUnexpectedResult,
    }
    const parsed_hi = try std.json.parseFromSlice(std.json.Value, a, "{\"profile\":\"test-glp\",\"strength\":2.5}", .{});
    const out_hi = abl.resolve(&reg, parsed_hi.value, raw_key, .{ .hidden = 4, .config_sha256 = null }, &msg_buf);
    switch (out_hi) {
        .selected => |s| try testing.expectApproxEqAbs(@as(f32, 2.5), s.strength, 1e-6),
        else => return error.TestUnexpectedResult,
    }

    // Fail-closed checks: v3 missing hook_point, bad SHA, bad norm, mismatched layer CSV.
    const no_hp = try buildTestGlpGguf(a, 3, null, 0.65, &.{11}, &.{&v1}, null, null);
    try testing.expect((try abl.parseGlpGguf(a, a, "no-hp", no_hp)).refused != null);

    var bad_hex = hex;
    bad_hex[0] = if (bad_hex[0] == 'a') 'b' else 'a';
    const bad_sha = try buildTestGlpGguf(a, 3, "hc_fold_pre_engram", 0.65, &.{ 11, 20 }, &.{ &v1, &v2 }, &bad_hex, "11,20");
    try testing.expect((try abl.parseGlpGguf(a, a, "bad-sha", bad_sha)).refused != null);

    const bad_norm_vec = [_]f32{ 2.0, 0.0, 0.0, 0.0 };
    const bad_norm = try buildTestGlpGguf(a, 3, "hc_fold_pre_engram", 0.65, &.{11}, &.{&bad_norm_vec}, null, null);
    try testing.expect((try abl.parseGlpGguf(a, a, "bad-norm", bad_norm)).refused != null);

    const bad_csv = try buildTestGlpGguf(a, 3, "hc_fold_pre_engram", 0.65, &.{ 11, 20 }, &.{ &v1, &v2 }, null, "11,21");
    try testing.expect((try abl.parseGlpGguf(a, a, "bad-csv", bad_csv)).refused != null);
}

test "GLP GGUF v3 parses real downloaded DeepSeek-V4.1-Flash vector if present" {
    const raw_path = std.c.getenv("SUSHI_TEST_GLP_PATH") orelse return error.SkipZigTest;
    const real_path = std.mem.span(raw_path);
    if (real_path.len == 0) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const prof = try abl.loadGlpFile(a, a, real_path);
    if (prof.refused) |why| {
        if (std.mem.eql(u8, why, "GLP file unreadable or symlink")) return;
        std.debug.print("unexpected GLP refusal: {s}\n", .{why});
        return error.TestUnexpectedResult;
    }
    try testing.expect(prof.is_glp);
    try testing.expectEqual(@as(u32, 3), prof.glp_spec_version);
    try testing.expectEqual(abl.HookPoint.hc_fold_pre_engram, prof.hook_point);
    try testing.expectEqual(@as(u32, 27), prof.layer_count);
    try testing.expectEqual(@as(usize, 5120), prof.direction.len);
    try testing.expectApproxEqAbs(@as(f32, 0.65), prof.alpha_default, 1e-4);
    const sel = abl.Selected{ .profile = &prof, .profile_idx = 0, .strength = prof.alpha_default };
    const act = sel.active().?;
    try testing.expect(act.forLayer(0) == null);
    try testing.expect(act.forLayer(10) == null);
    try testing.expect(act.forLayer(11) != null);
    try testing.expect(act.forLayer(37) != null);
    try testing.expect(act.forLayer(38) == null);
}
