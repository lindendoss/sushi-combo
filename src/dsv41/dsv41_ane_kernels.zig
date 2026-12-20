//! Zero-dependency Metal kernel sources for DeepSeek-V4.1 ANE prefill offload,
//! shared by both runtime (`dsv41_ane.zig`) and `gen-metallib` (`metallib.zig`).

// Tiled 16x16 BF16 [L, D] -> FP16 [D, M] transpose kernel writing directly into ANE's zero-copy IOSurface.
pub const ANE_PACK_IN_SOURCE =
    \\const uint tx = thread_position_in_threadgroup.x, ty = thread_position_in_threadgroup.y;
    \\const uint row0 = threadgroup_position_in_grid.y * 16;
    \\const uint col0 = threadgroup_position_in_grid.x * 16;
    \\const uint L = uint(x_shape[0]), D = uint(x_shape[1]), M = threadgroups_per_grid.y * 16;
    \\threadgroup half tile[16][17];
    \\const uint r = row0 + ty, col = col0 + tx;
    \\tile[ty][tx] = (r < L && col < D) ? half(float(x[size_t(r) * D + col])) : half(0.0h);
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const uint oc = col0 + ty, orow = row0 + tx;
    \\if (oc < D && orow < M) dst[size_t(oc) * M + orow] = tile[tx][ty];
;

// Tiled 16x16 FP16 [D, M] transpose + add onto routed [L, D] -> out [L, D].
pub const ANE_ADD_OUT_SOURCE =
    \\const uint tx = thread_position_in_threadgroup.x, ty = thread_position_in_threadgroup.y;
    \\const uint row0 = threadgroup_position_in_grid.y * 16;
    \\const uint col0 = threadgroup_position_in_grid.x * 16;
    \\const uint L = uint(routed_shape[0]), D = uint(routed_shape[1]), M = uint(ane_out_shape[1]);
    \\threadgroup half tile[16][17];
    \\const uint ic = col0 + ty, irow = row0 + tx;
    \\tile[ty][tx] = (ic < D && irow < L) ? ane_out[size_t(ic) * M + irow] : half(0.0h);
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const uint r = row0 + ty, col = col0 + tx;
    \\if (r < L && col < D) {
    \\  const size_t idx = size_t(r) * D + col;
    \\  out[idx] = OT(float(routed[idx]) + float(tile[tx][ty]));
    \\}
;
