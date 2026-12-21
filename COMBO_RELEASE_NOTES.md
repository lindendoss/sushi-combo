# Sushi v1.11.2-Combo Release Notes

Merges upstream `beamivalice/sushi` **v1.11.2** (`29f951e`) with our Apple Silicon 3-Fabric / TP3 / Mistral 5 / Jaynes combo patches (`combo-v1.11.2`).

## Highlights
- **Upstream `sushi v1.11.2` merged cleanly** (zero conflicts in `src/dsv41/` / TP3 / AMX / ANE / `ibv_shim`, all 7 `src/mistral5/` merge sites unified):
  - Composable `--memory-budget-gb` + `--weight-budget-gb` with monotonic prefill-chunk solver
  - Closed-loop `--expert-cache-bias auto` and adaptive `--ssd-prefetch auto`
  - Unified 4-group PAIR1 + Metal 4 NAX prefill (`+4.4%` non-NAX DSv4.1 decode, `+10.9–12.3%` Mistral 5 NAX prefill)
  - Fused grouped greedy MTP verify, parallel `rejectionVerdict` / `markovRowMasked`, and `static_ledger` prefix-cache safety
- **Combo Engine Patches Preserved & Hardened:**
  - Asymmetric 3-Mac TB5 RDMA TP3 (`SUSHI_TP_ATTN_SPLITS=5,2,1`, `SUSHI_TP_MOE_SPLITS=7,7,4`) + Single-RDMA Engram
  - 3-Fabric Apple GPU (Metal 4 NAX) + ANE (`h17g`/`h16g`) + CPU `AMX_FMA16` offload
  - Mistral 5 `[THINK][/THINK]` instant voice/recall bypass (`reasoning_effort="off"`) + GPU Sparse-Q `T > 0` shortlist scatter
  - Fixed error-path double-free in `src/mistral5/mistral5_forward.zig` (`readoutUnnorm`, commit `0b38302`)
  - Verified `19/19` Mistral host tests passing + live 3-Mac DeepSeek-V4.1 552B TP3 serving at **`68.7–71.4 tok/s`** decode
- **Append-Only Note-Card Tool Router (`examples/notecard_tool_router.py`):**
  - Freezes token 0 `tools` schemas to a compact gateway (`-86%` cold prompt tokens vs. eager 36-tool injection; `1,491 → 1,093 tok` vs. slimmed 9-tool setup)
  - Appends specialist tool schemas strictly at the tail as tool results so hybrid KV/SSM prefix caches hold **`94.3%` → `90.8%` reuse across cross-domain tool jumps** on DeepSeek-V4.1 552B TP3 (`1,601 ms → 303 ms` prefill) and **`98.5%` reuse** on Qwen4-35B (`1,349 ms → 297 ms` total).

## Small-Model Coding Harness Hill-Climb (`examples/hashline_coding_harness.py`)
Measured on 3B-active local `Qwen4-35B-A3B` (`:8082`) across 6 deterministic multi-file coding tasks (deep-indent edit, 4-file signature refactor, hidden undefined-symbol/import bug, 260-line multi-hunk drift, competing-invariant rate limiter, multi-invariant interval merger):

| Stage | Harness Additions | Pass Rate | Edit Fails | Prompt Tok | Comp Tok | Wall Time |
|---|---|---:|---:|---:|---:|---:|
| **Stage 0 (Baseline)** | Plain `read_file` + string-replace `patch_file` | `0/6` (0%) | `34` | `176,755` | `10,260` | `119.0s` |
| **Stage 1** | Hashline `line:hash\|code` + bottom-up `patch_file` | `3/6` (50%) | `23` | `148,821` | `8,847` | `98.5s` |
| **Stage 2** | Flat 4-param Hashline + trailing-`\|` tolerance + `<15ms` zero-dep AST semantic diagnostics (`F821`) + `find_references` | `4/6` (67%) | **`6` (`-82%`)** | `150,852` | **`6,377` (`-38%`)** | **`74.7s`** |
| **Stage 4** | + `W=4` Observation Masking (*arXiv:2508.21433*) + non-invasive `git write-tree` checkpoints | `4/6` (67%) | `12` | **`137,349` (`-22%`)** | `6,339` | `92.2s` |
| **Stage 6 (Full)** | + Adaptive parallel `git worktree` Best-of-2 Kiwi + DeepSeek-V4.1 552B Tournament Judge + STIR Clean-Edit (*arXiv:2604.26102*, *arXiv:2503.23803*) | **`6/6` (100%)** | `30` | `241,140` | `13,916` | `182.1s` |
