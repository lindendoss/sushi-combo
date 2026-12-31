# Sushi v2.0.0-Combo (Zero-MLX Pure Cooler + Asymmetric TP-3 RDMA + Spiky-MoE)

Built on upstream **`beamivalice/sushi v2.0.0`** (Zero-MLX native Zig + Metal 4 Cooler engine).

## What's Included (29 files, +420 / -75 lines over upstream `v2.0.0`)

1. **Asymmetric TP-3 RDMA (`7:7:4` MoE, `5:2:1` / `3:3:2` Attn, `TpWorld.tp3 = 3`):**
   - Full 3-rank direct Zig JACCL mesh + fixed-bucket BF16 sum (`ibv_shim_bf16_sum3`) + `exchangeFour` support for heterogeneous 3-Mac clusters (e.g., `2× M5 Pro 64 GB + 1× M4 Pro 48 GB`).
   - Weighted asymmetric grain splits (`SUSHI_TP_MOE_SPLITS`, `SUSHI_TP_ATTN_SPLITS`, `SUSHI_TP_REPLICATE_ATTN`) wired through `SlicePlan` and `ModelConfig.applyTpExpertSharding()`.
   - Heterogeneous-RAM `tpConfigDigest` guard (skips host-specific `iogpu.wired_limit_mb` mismatch when asymmetric TP splits are active) and heterogeneous M5 Pro + M4 Pro warmup lockstep harmonization (`dsv41_warm.zig`, `dsv41_serving.zig`).
2. **Pre-Sliced Spiky-MoE Experts (`SUSHI_TP_PRESLICED_EXPERTS=1`):**
   - `Geometry.packIntermediate()` + `preslicedTp()` shared across `expert_store.zig`, `expert_stream/bulk.zig`, `model_weights.zig`, and `pack_index.zig` (keeping unsliced `mtp.*` DSpark shards intact while enabling zero-bounce `canBulkFillGrouped` and `--drop-expert` on pre-sliced TP-3 packs).
3. **Single-Packet Bit-Exact RDMA Engram Owner Broadcast (`SUSHI_TP_ENGRAM_OWNER=1`):**
   - Single host serves the `~190 GB` Engram tables and broadcasts concatenated `raw.w || raw.s` in one RDMA packet across all ranks (`loadPassEngramBroadcast` / `joinedEngram`), with `engramLocalSlicesFor` guarded when owner broadcast is active.
4. **`B=8` DSpark `finish_verify` Cooler `GemmScope` Fix (`dsv41_plan.zig`):**
   - Wraps `finish_verify` probes and `runFinishVerify()` in `GemmScope.begin()` so `B=8` DSpark (`9` verify rows > 8 GEMM window threshold) plans and executes cleanly without `CacheFillDry`.
5. **Universal Zero-Overhead Spiky-MoE Live Router Profiler (`SUSHI_EXPERT_USAGE_OUT=<abs>.json`):**
   - Accumulates routed expert hit counts directly from host `occurrences` in `src/trunk_moe.zig` (zero overhead when unset, zero GPU sync, zero Cooler `PlanEscape`) and writes Sushi's native `version: 1` `expert_usage.json` for Qwen4-35B-A3B, Mistral 5, and Hy4 packs.

## Verified Live Hardware Results (Dec 30, 2026)

- **DeepSeek-V4.1 OBD-v2 Spiky-MoE (3-Mac TP-3 `7:7:4` / `5:2:1`, `64+64+48 GB`, `B=8` DSpark):**
  - `engine="cooler"`, `0.00 GB` MLX weights, `232/232` kept experts 100% RAM-resident (`0.000 GB` bounce, `routes read no SSD`), `SUSHI_DSV41_DSPARK_EXACT=1`.
  - Live `B=8` DSpark: **`5.84` accepted tokens/round (`86.7%` per-draft acceptance)**, hitting `rows=9` + `rows=16` copy bursts.
- **Qwen4-35B-A3B-Sushi-STQ-4bpw (Single Apple M5 Pro 64 GB, Pure Cooler):**
  - `18.41 GiB` GPU resident (`256/256` full `4.00 bpw` STQ experts, `28.97 GiB` wired RAM at 131K ctx), `75.3 tok/s` wall on Python code.
  - Live Spiky-MoE Medicine+STEM+Code profile (`40L × 256E`, `684,800` routed hits): top `32/256` (`12.5%`) = **`60.3%`** of activations; bottom `32/256` (`12.5%`) = **`0.07%`**; bottom `64/256` (`25%`) = **`0.72%`**.
