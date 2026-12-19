//! High-speed direct Thunderbolt TCP mesh collective backend for Cooler-native Tensor Parallel (`SUSHI_TP_TCP=1`).
//!
//! Plugs directly into `JacclGroup.backend.tcp` so Sushi's entire Cooler TP stack
//! (Metal `coherent(system)` hardware GPU fences, SPSC `qos_user_interactive` worker thread,
//! `route_spec`, `dsv41_plan`, DSpark MTP, on-the-fly asymmetric weight slicing) works natively
//! over Thunderbolt 5 TCP without requiring Recovery Mode `rdma_ctl enable`.
//!
//! Topology & macOS Local Network Privacy bypass:
//!   `SUSHI_TP_TCP_PEERS=<ip0>:<port0>,<ip1>:<port1>[,<ip2>:<port2>...]`
//!   For every pair (a, b) with a < b: rank `a` calls `connect()` to rank `b`, and rank `b` calls `accept()`.
//!   Putting Mac 3 = rank 0, Mac 2 = rank 1, Mac 1 = rank 2 ensures Mac 1 ONLY accepts inbound
//!   Thunderbolt connections and NEVER initiates outbound connect()!

const std = @import("std");
const log = @import("../../log.zig");
const common = @import("common.zig");
const reduce = @import("reduce.zig");
const mesh_fixed = @import("mesh_fixed.zig");
const side_channel = @import("side_channel.zig");

const DType = common.DType;
const MAX_PEERS = common.MAX_PEERS;
const FailureState = common.FailureState;
const ReadySignal = mesh_fixed.ReadySignal;
const FormOptions = side_channel.FormOptions;

const CHUNK_BYTES: usize = 256 * 1024;
const HELLO_MAGIC: u32 = 0x54505431; // "TPT1"

const HelloPkt = extern struct {
    magic: u32 = HELLO_MAGIC,
    rank: u32 = 0,
};

const PeerAddr = struct {
    ip: [4]u8,
    port: u16,
};

fn parseIpPort(s: []const u8) !PeerAddr {
    const trimmed = std.mem.trim(u8, s, " \t\r\n");
    const colon = std.mem.lastIndexOfScalar(u8, trimmed, ':') orelse return error.JacclInvalidCoord;
    const ip_str = trimmed[0..colon];
    const port = std.fmt.parseInt(u16, trimmed[colon + 1 ..], 10) catch return error.JacclInvalidCoord;
    var ip: [4]u8 = undefined;
    var it = std.mem.splitScalar(u8, ip_str, '.');
    for (0..4) |i| {
        const part = it.next() orelse return error.JacclInvalidCoord;
        ip[i] = std.fmt.parseInt(u8, part, 10) catch return error.JacclInvalidCoord;
    }
    if (it.next() != null) return error.JacclInvalidCoord;
    return .{ .ip = ip, .port = port };
}

fn parsePeersEnv(out: *[MAX_PEERS]PeerAddr) !usize {
    const raw_p = std.c.getenv("SUSHI_TP_TCP_PEERS") orelse return error.JacclNoValidTopology;
    const raw = std.mem.span(raw_p);
    var count: usize = 0;
    var it = std.mem.splitScalar(u8, raw, ',');
    while (it.next()) |tok| {
        if (std.mem.trim(u8, tok, " \t\r\n").len == 0) continue;
        if (count >= MAX_PEERS) return error.JacclWorldSizeMismatch;
        out[count] = try parseIpPort(tok);
        count += 1;
    }
    if (count < 2) return error.JacclNoValidTopology;
    return count;
}

fn makeSockAddr(p: PeerAddr) std.posix.sockaddr.in {
    return .{
        .family = std.posix.AF.INET,
        .port = std.mem.nativeToBig(u16, p.port),
        .addr = @bitCast(p.ip),
    };
}

fn tuneSocket(fd: c_int) void {
    const one: c_int = 1;
    _ = std.c.setsockopt(fd, std.posix.IPPROTO.TCP, std.posix.TCP.NODELAY, std.mem.asBytes(&one), @sizeOf(c_int));
    const SO_NOSIGPIPE: c_int = 0x1022;
    _ = std.c.setsockopt(fd, std.posix.SOL.SOCKET, SO_NOSIGPIPE, std.mem.asBytes(&one), @sizeOf(c_int));
    _ = std.c.setsockopt(fd, std.posix.SOL.SOCKET, std.posix.SO.KEEPALIVE, std.mem.asBytes(&one), @sizeOf(c_int));
    const buf_sz: c_int = 2 * 1024 * 1024;
    _ = std.c.setsockopt(fd, std.posix.SOL.SOCKET, std.posix.SO.SNDBUF, std.mem.asBytes(&buf_sz), @sizeOf(c_int));
    _ = std.c.setsockopt(fd, std.posix.SOL.SOCKET, std.posix.SO.RCVBUF, std.mem.asBytes(&buf_sz), @sizeOf(c_int));
}

fn writeAll(fd: c_int, data: []const u8) !void {
    var off: usize = 0;
    var retries: u32 = 0;
    while (off < data.len) {
        const n = std.c.write(fd, data.ptr + off, data.len - off);
        if (n > 0) {
            off += @intCast(n);
            retries = 0;
            continue;
        }
        const err = std.c._errno().*;
        if (n < 0 and err == @intFromEnum(std.posix.E.INTR)) continue;
        if (n < 0 and (err == @intFromEnum(std.posix.E.AGAIN) or err == @intFromEnum(std.posix.E.NOBUFS)) and retries < 500) {
            retries += 1;
            var ts = std.c.timespec{ .sec = 0, .nsec = 1 * 1000 * 1000 };
            _ = std.c.nanosleep(&ts, null);
            continue;
        }
        log.err("[jaccl-tcp] writeAll fail fd={d} errno={d} n={d} off={d}/{d}\n", .{ fd, err, n, off, data.len });
        return error.JacclIoFailed;
    }
}

fn readSpinUs() u64 {
    const raw_p = std.c.getenv("SUSHI_TP_TCP_SPIN_US") orelse return 1500;
    return std.fmt.parseInt(u64, std.mem.trim(u8, std.mem.span(raw_p), " \t\r\n"), 10) catch 1500;
}

fn readAll(fd: c_int, data: []u8, failure: *FailureState, allow_idle_wait: bool) !void {
    var off: usize = 0;
    if (!allow_idle_wait) {
        const spin_us = readSpinUs();
        if (spin_us > 0) {
            const MSG_DONTWAIT: c_int = 0x80; // macOS BSD MSG_DONTWAIT
            const deadline_ms: i64 = side_channel.monotonicMs() + @as(i64, @intCast(@max(@as(u64, 1), (spin_us + 999) / 1000)));
            var iters: usize = 0;
            while (off < data.len) {
                const n = std.c.recv(fd, data.ptr + off, data.len - off, MSG_DONTWAIT);
                if (n > 0) {
                    off += @intCast(n);
                    continue;
                }
                if (n == 0) return error.JacclPeerClosed;
                const err = std.c._errno().*;
                if (err == @intFromEnum(std.posix.E.INTR)) continue;
                if (err == @intFromEnum(std.posix.E.AGAIN)) {
                    if (failure.isFailed() or failure.isCancelled()) return error.JacclCancelled;
                    iters += 1;
                    if ((iters & 63) == 0 and side_channel.monotonicMs() >= deadline_ms) break;
                    std.atomic.spinLoopHint();
                    continue;
                }
                log.err("[jaccl-tcp] readAll.spin fail fd={d} errno={d} n={d} off={d}/{d}\n", .{ fd, err, n, off, data.len });
                return error.JacclIoFailed;
            }
        }
    }
    while (off < data.len) {
        if (failure.isFailed() or failure.isCancelled()) return error.JacclCancelled;
        if (allow_idle_wait) {
            var pfd = [_]std.posix.pollfd{.{ .fd = fd, .events = std.posix.POLL.IN, .revents = 0 }};
            const pr = std.c.poll(&pfd, 1, 250);
            if (pr == 0) continue;
            if (pr < 0) {
                const err = std.c._errno().*;
                if (err == @intFromEnum(std.posix.E.INTR)) continue;
                log.err("[jaccl-tcp] readAll.poll fail fd={d} errno={d} pr={d} off={d}/{d}\n", .{ fd, err, pr, off, data.len });
                return error.JacclIoFailed;
            }
        }
        const n = std.c.read(fd, data.ptr + off, data.len - off);
        if (n > 0) {
            off += @intCast(n);
            continue;
        }
        if (n == 0) return error.JacclPeerClosed;
        const err = std.c._errno().*;
        if (err == @intFromEnum(std.posix.E.INTR)) continue;
        log.err("[jaccl-tcp] readAll.read fail fd={d} errno={d} n={d} off={d}/{d}\n", .{ fd, err, n, off, data.len });
        return error.JacclIoFailed;
    }
}

fn recvPeersSimultaneous(
    fds: *const [MAX_PEERS]c_int,
    bufs: [MAX_PEERS][]u8,
    my_rank: u32,
    n_ranks: usize,
    chunk: usize,
    failure: *FailureState,
    allow_idle_wait: bool,
) !void {
    if (n_ranks <= 2) {
        for (0..n_ranks) |p| {
            if (p == my_rank) continue;
            try readAll(fds[p], bufs[p][0..chunk], failure, allow_idle_wait);
        }
        return;
    }
    var offs: [MAX_PEERS]usize = @splat(0);
    var remaining: usize = n_ranks - 1;
    if (!allow_idle_wait) {
        const spin_us = readSpinUs();
        if (spin_us > 0) {
            const MSG_DONTWAIT: c_int = 0x80;
            const deadline_ms: i64 = side_channel.monotonicMs() + @as(i64, @intCast(@max(@as(u64, 1), (spin_us + 999) / 1000)));
            var iters: usize = 0;
            while (remaining > 0) {
                var progressed = false;
                for (0..n_ranks) |p| {
                    if (p == my_rank or offs[p] >= chunk) continue;
                    const n = std.c.recv(fds[p], bufs[p].ptr + offs[p], chunk - offs[p], MSG_DONTWAIT);
                    if (n > 0) {
                        offs[p] += @intCast(n);
                        if (offs[p] >= chunk) remaining -= 1;
                        progressed = true;
                    } else if (n == 0) {
                        return error.JacclPeerClosed;
                    } else {
                        const err = std.c._errno().*;
                        if (err != @intFromEnum(std.posix.E.AGAIN) and err != @intFromEnum(std.posix.E.INTR)) {
                            log.err("[jaccl-tcp] recvPeers fail p={d} fd={d} errno={d} n={d} off={d}/{d}\n", .{ p, fds[p], err, n, offs[p], chunk });
                            return error.JacclIoFailed;
                        }
                    }
                }
                if (remaining == 0) return;
                if (!progressed) {
                    if (failure.isFailed() or failure.isCancelled()) return error.JacclCancelled;
                    iters += 1;
                    if ((iters & 63) == 0 and side_channel.monotonicMs() >= deadline_ms) break;
                    std.atomic.spinLoopHint();
                }
            }
        }
    }
    for (0..n_ranks) |p| {
        if (p == my_rank or offs[p] >= chunk) continue;
        try readAll(fds[p], bufs[p][offs[p]..chunk], failure, allow_idle_wait);
    }
}

pub const TcpGroup = struct {
    allocator: std.mem.Allocator,
    rank: u32,
    size: u32,
    fds: [MAX_PEERS]c_int = @splat(-1),
    rx_bufs: [MAX_PEERS][]u8 = @splat(&.{}),
    failure: *FailureState,
    owns_failure: bool = false,
    allow_idle_wait: bool = false,

    const AcceptCtx = struct {
        my_rank: u32,
        my_addr: PeerAddr,
        expect_count: usize,
        fds: *[MAX_PEERS]c_int,
        err: ?anyerror = null,
    };

    fn acceptThread(ctx: *AcceptCtx) void {
        const lfd = std.c.socket(std.posix.AF.INET, std.posix.SOCK.STREAM, 0);
        if (lfd < 0) {
            ctx.err = error.JacclSocketFailed;
            return;
        }
        defer _ = std.c.close(lfd);
        const one: c_int = 1;
        _ = std.c.setsockopt(lfd, std.posix.SOL.SOCKET, std.posix.SO.REUSEADDR, std.mem.asBytes(&one), @sizeOf(c_int));
        var addr = makeSockAddr(ctx.my_addr);
        if (std.c.bind(lfd, @ptrCast(&addr), @sizeOf(std.posix.sockaddr.in)) != 0) {
            log.err("[jaccl-tcp] rank {d} bind {d}.{d}.{d}.{d}:{d} failed\n", .{
                ctx.my_rank, ctx.my_addr.ip[0], ctx.my_addr.ip[1], ctx.my_addr.ip[2], ctx.my_addr.ip[3], ctx.my_addr.port,
            });
            ctx.err = error.JacclBindFailed;
            return;
        }
        if (std.c.listen(lfd, 16) != 0) {
            ctx.err = error.JacclListenFailed;
            return;
        }
        var accepted: usize = 0;
        var dummy_fail: FailureState = .{};
        while (accepted < ctx.expect_count) {
            var peer: std.posix.sockaddr.in = undefined;
            var plen: std.posix.socklen_t = @sizeOf(std.posix.sockaddr.in);
            const cfd = std.c.accept(lfd, @ptrCast(&peer), &plen);
            if (cfd < 0) {
                if (std.c._errno().* == @intFromEnum(std.posix.E.INTR)) continue;
                ctx.err = error.JacclAcceptFailed;
                return;
            }
            tuneSocket(cfd);
            var hello: HelloPkt = undefined;
            readAll(cfd, std.mem.asBytes(&hello), &dummy_fail, false) catch {
                _ = std.c.close(cfd);
                ctx.err = error.JacclHandshakeFailed;
                return;
            };
            if (hello.magic != HELLO_MAGIC or hello.rank >= ctx.my_rank) {
                _ = std.c.close(cfd);
                ctx.err = error.JacclHandshakeFailed;
                return;
            }
            ctx.fds[hello.rank] = cfd;
            accepted += 1;
        }
    }

    pub fn init(allocator: std.mem.Allocator, rank: u32, world_size: u32, opts: FormOptions) !TcpGroup {
        var addrs: [MAX_PEERS]PeerAddr = undefined;
        const n_peers = try parsePeersEnv(&addrs);
        if (world_size > 0 and n_peers != world_size) return error.JacclWorldSizeMismatch;
        if (rank >= n_peers) return error.JacclInvalidRank;

        const fail_ptr = if (opts.failure) |f| f else blk: {
            const p = try allocator.create(FailureState);
            p.* = .{};
            break :blk p;
        };
        const owns_fail = (opts.failure == null);
        errdefer if (owns_fail) allocator.destroy(fail_ptr);

        var self = TcpGroup{
            .allocator = allocator,
            .rank = rank,
            .size = @intCast(n_peers),
            .failure = fail_ptr,
            .owns_failure = owns_fail,
        };
        errdefer self.closeSockets();

        // Ranks < `rank` connect to us; we connect to ranks > `rank`.
        var actx = AcceptCtx{
            .my_rank = rank,
            .my_addr = addrs[rank],
            .expect_count = rank,
            .fds = &self.fds,
        };
        var ath: ?std.Thread = null;
        if (rank > 0) {
            ath = try std.Thread.spawn(.{ .stack_size = 256 * 1024 }, acceptThread, .{&actx});
        }

        // Dial every peer with peer_rank > rank (so Mac 3 dials Mac 2 & Mac 1; Mac 2 dials Mac 1; Mac 1 never dials!)
        for (@as(usize, rank) + 1..n_peers) |p| {
            var paddr = makeSockAddr(addrs[p]);
            var connected_fd: c_int = -1;
            const deadline_ms = opts.deadline_at_ms orelse (side_channel.monotonicMs() + (if (opts.deadline_ms > 0) opts.deadline_ms else 120_000));
            while (side_channel.monotonicMs() < deadline_ms) {
                if (fail_ptr.isCancelled()) return error.JacclCancelled;
                const fd = std.c.socket(std.posix.AF.INET, std.posix.SOCK.STREAM, 0);
                if (fd < 0) return error.JacclSocketFailed;
                if (std.c.connect(fd, @ptrCast(&paddr), @sizeOf(std.posix.sockaddr.in)) == 0) {
                    tuneSocket(fd);
                    connected_fd = fd;
                    break;
                }
                _ = std.c.close(fd);
                side_channel.sleepMs(50);
            }
            if (connected_fd < 0) {
                if (ath) |t| t.join();
                return error.JacclCoordinatorTimeout;
            }
            const hello = HelloPkt{ .magic = HELLO_MAGIC, .rank = rank };
            try writeAll(connected_fd, std.mem.asBytes(&hello));
            self.fds[p] = connected_fd;
        }

        if (ath) |t| t.join();
        if (actx.err) |e| return e;

        // Allocate pre-sized 256 KiB chunk receive buffers per peer (zero alloc on hot path!)
        for (0..n_peers) |p| {
            if (p == rank) continue;
            self.rx_bufs[p] = try allocator.alloc(u8, CHUNK_BYTES);
        }

        // Quick barrier via 4-byte allGather to confirm full mesh is synchronized
        var ping_in: u32 = HELLO_MAGIC +% rank;
        var ping_out: [MAX_PEERS]u32 = @splat(0);
        try self.allGather(std.mem.asBytes(&ping_in).ptr, std.mem.sliceAsBytes(ping_out[0..n_peers]).ptr, 4);

        log.info("[jaccl-tcp] direct TB5 TCP mesh READY: rank {d}/{d} ({d} peer sockets, TCP_NODELAY=1)\n", .{
            rank, n_peers, n_peers - 1,
        });
        return self;
    }

    fn closeSockets(self: *TcpGroup) void {
        for (&self.fds) |*fd| {
            if (fd.* >= 0) {
                _ = std.c.close(fd.*);
                fd.* = -1;
            }
        }
        for (&self.rx_bufs) |*b| {
            if (b.len > 0) {
                self.allocator.free(b.*);
                b.* = &.{};
            }
        }
    }

    pub fn deinit(self: *TcpGroup) void {
        self.closeSockets();
        if (self.owns_failure) self.allocator.destroy(self.failure);
        self.* = undefined;
    }

    pub fn allSumWithSignal(
        self: *TcpGroup,
        comptime dt: DType,
        in_ptr: [*]const u8,
        out_ptr: [*]u8,
        count: usize,
        ready: ?*ReadySignal,
    ) !void {
        const total_bytes = count * dt.elemBytes();
        if (total_bytes == 0) {
            if (ready) |sig| sig.fire();
            return;
        }

        const n_ranks: usize = self.size;
        var off: usize = 0;
        while (off < total_bytes) {
            const chunk = @min(CHUNK_BYTES, total_bytes - off);
            const src_chunk = in_ptr[off..][0..chunk];
            const dst_chunk = out_ptr[off..][0..chunk];

            // 1. Blast our local chunk to ALL peers concurrently BEFORE blocking on any read
            for (0..n_ranks) |p| {
                if (p == self.rank) continue;
                try writeAll(self.fds[p], src_chunk);
            }

            // 2. Copy local contribution into out_ptr (if out-of-place)
            if (in_ptr != out_ptr) {
                @memcpy(dst_chunk, src_chunk);
            }

            // 3. Receive ALL peers simultaneously (zero head-of-line blocking, zero kernel sleep!) then NEON-reduce in canonical rank order!
            try recvPeersSimultaneous(&self.fds, self.rx_bufs, self.rank, n_ranks, chunk, self.failure, self.allow_idle_wait);
            for (0..n_ranks) |p| {
                if (p == self.rank) continue;
                reduce.reduceAddSlice(dt, self.rx_bufs[p][0..chunk], dst_chunk);
            }
            off += chunk;
        }

        // Release Metal coherent(system) GPU hardware fence immediately!
        if (ready) |sig| sig.fire();
    }

    pub fn allGatherWithSignal(
        self: *TcpGroup,
        in_ptr: [*]const u8,
        out_ptr: [*]u8,
        elem_bytes: usize,
        ready: ?*ReadySignal,
    ) !void {
        if (elem_bytes == 0) {
            if (ready) |sig| sig.fire();
            return;
        }
        const n_ranks: usize = self.size;
        const my_dst = out_ptr[@as(usize, self.rank) * elem_bytes ..][0..elem_bytes];
        if (in_ptr != my_dst.ptr) {
            @memcpy(my_dst, in_ptr[0..elem_bytes]);
        }

        var off: usize = 0;
        while (off < elem_bytes) {
            const chunk = @min(CHUNK_BYTES, elem_bytes - off);
            for (0..n_ranks) |p| {
                if (p == self.rank) continue;
                try writeAll(self.fds[p], in_ptr[off..][0..chunk]);
            }
            for (0..n_ranks) |p| {
                if (p == self.rank) continue;
                const dst_slice = out_ptr[p * elem_bytes + off ..][0..chunk];
                try readAll(self.fds[p], dst_slice, self.failure, self.allow_idle_wait);
            }
            off += chunk;
        }
        if (ready) |sig| sig.fire();
    }

    pub fn allGather(self: *TcpGroup, in_ptr: [*]const u8, out_ptr: [*]u8, elem_bytes: usize) !void {
        return self.allGatherWithSignal(in_ptr, out_ptr, elem_bytes, null);
    }

    pub fn allGatherVar(self: *TcpGroup, local: []const u8, data: []u8, offsets: []const usize, lens: []const usize) !void {
        const n_ranks: usize = self.size;
        if (local.len > 0) {
            @memcpy(data[offsets[self.rank]..][0..local.len], local);
        }
        var max_len: usize = 0;
        for (0..n_ranks) |p| max_len = @max(max_len, lens[p]);

        var off: usize = 0;
        while (off < max_len) {
            const step = @min(CHUNK_BYTES, max_len - off);
            for (0..n_ranks) |p| {
                if (p == self.rank) continue;
                if (off < local.len) {
                    const send_n = @min(step, local.len - off);
                    try writeAll(self.fds[p], local[off..][0..send_n]);
                }
            }
            for (0..n_ranks) |p| {
                if (p == self.rank) continue;
                if (off < lens[p]) {
                    const recv_n = @min(step, lens[p] - off);
                    try readAll(self.fds[p], data[offsets[p] + off ..][0..recv_n], self.failure, self.allow_idle_wait);
                }
            }
            off += step;
        }
    }
};
