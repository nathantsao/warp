# SYCL tile Cholesky: experiment log

Device: `sycl:0`, Intel Arc Pro B70. Harness: `tools/benchmark_sycl_cholesky.py`.
Workload: batch 1024, 10 warmups, 100 repeats, 7 samples, median of samples.
Speedup = baseline_ms / experiment_ms (values above 1.00 are faster than baseline).
Each experiment changes one thing relative to the baseline.
Single run per configuration; no variance is reported, so treat changes under about 5% as noise.

`factor` = `tile_cholesky_inplace` only. `factor+solve` = factor plus `tile_cholesky_solve`.

## Baseline (B0): block_dim 32, no code change

Files: `chol_baseline_fp32.json`, `chol_baseline_fp64.json`

| dtype | op | n=8 (ms) | n=16 (ms) | n=32 (ms) | n=64 (ms) |
|---|---|---|---|---|---|
| FP32 | factor | 0.0157 | 0.0182 | 0.2145 | 1.7166 |
| FP32 | factor+solve | 0.0182 | 0.0232 | 0.3117 | 3.6779 |
| FP64 | factor | 0.0162 | 0.0586 | 0.4126 | 4.8252 |
| FP64 | factor+solve | 0.0161 | 0.0690 | 0.6611 | 8.9111 |

## E1: block_dim sweep (configuration only, no code change)

Files: `E1_block-dim_fp32.json`, `E1_block-dim_fp64.json`

Times in ms, with speedup vs B0 in parentheses (n=8 was not run in E1).

FP32 factor

| block | n=16 | n=32 | n=64 |
|---|---|---|---|
| 16 | 0.0176 (1.03x) | 0.2033 (1.06x) | 2.7382 (0.63x) |
| 64 | 0.0190 (0.96x) | 0.1981 (1.08x) | 1.1217 (1.53x) |

FP32 factor+solve

| block | n=16 | n=32 | n=64 |
|---|---|---|---|
| 16 | 0.0253 (0.92x) | 0.3337 (0.93x) | 4.6202 (0.80x) |
| 64 | 0.0401 (0.58x) | 0.3288 (0.95x) | 2.9732 (1.24x) |

FP64 factor

| block | n=16 | n=32 | n=64 |
|---|---|---|---|
| 16 | 0.0350 (1.67x) | 0.4687 (0.88x) | 6.8055 (0.71x) |
| 64 | 0.0737 (0.80x) | 0.4438 (0.93x) | 2.7079 (1.78x) |

FP64 factor+solve

| block | n=16 | n=32 | n=64 |
|---|---|---|---|
| 16 | 0.0703 (0.98x) | 0.7039 (0.94x) | 10.9303 (0.82x) |
| 64 | 0.0910 (0.76x) | 0.7046 (0.94x) | 6.5961 (1.35x) |

Summary: block 64 gives the only clear gain, at n=64 (1.24x to 1.78x). It is neutral or slower at n=16 and n=32. Block 16 is slower at n=64 for every op.

## E2: panel size in the generic path (n in (32, 96])

Change: `panel_size` in `scalar_cholesky_impl` changed from 8 (B0) to 16 or 32. Affects only n=64 in this sweep. Reverted to 8 after measurement; `git diff` on `tile_cholesky.h` is empty.

Files: `E2_panel16_fp32.json`, `E2_panel16_fp64.json`, `E2_panel32_fp32.json`, `E2_panel32_fp64.json`

Speedup vs B0 (B0 block 32). Values below 1.00 are slower. Block 64 cells are also compared with B0 block 32, per the log rule. Vs E1 block 64, the ratios are lower still.

n=64 only. n=8, 16, 32 use code paths this change does not touch. Their B0 comparisons vary by up to about 30% run to run (for example FP64 n=16 factor, B0 0.0586 ms vs E2 panel-32 0.0417 ms), so they are not used as evidence.

| dtype | op | B0 (ms) | panel 16, block 32 | panel 16, block 64 | panel 32, block 32 | panel 32, block 64 |
|---|---|---|---|---|---|---|
| FP32 | factor | 1.7166 | 3.7890 (0.45x) | 3.0192 (0.57x) | 9.3679 (0.18x) | 8.9541 (0.19x) |
| FP32 | factor+solve | 3.6779 | 5.6314 (0.65x) | 4.8690 (0.76x) | 11.3276 (0.32x) | 10.8122 (0.34x) |
| FP64 | factor | 4.8252 | 8.9109 (0.54x) | 6.7154 (0.72x) | 20.1193 (0.24x) | 19.3130 (0.25x) |
| FP64 | factor+solve | 8.9111 | 12.8793 (0.69x) | 10.5596 (0.84x) | 24.6288 (0.36x) | 23.0249 (0.39x) |

Result: both panel sizes are slower than the baseline panel size of 8 at every n=64 cell. Panel 8 stays. Cause not measured; a plausible hypothesis is that the panel step runs its diagonal block on thread 0 alone, so larger panels serialize more work.

## Solves

Harness: `tools/benchmark_sycl_cholesky.py --operation solves --block-dims 32 --sizes 16 27 32 64` (batch 1024, block 32). The `--vector-rhs` flag was added to the harness for these runs (1D RHS, the form mujoco_warp calls in `solver.py` and `smooth.py`); without it the harness still uses 8 RHS columns as before. The solve kernels load a precomputed factor and RHS and store the result; factorization is excluded. `lower_solve` = `tile_lower_solve` (forward substitution). `chol_solve` = `tile_cholesky_solve` (forward plus back substitution). Every run passes the harness assertion against NumPy float64.

### S0: solve baseline, no code change

Files: `S0_solve-matrix_{fp32,fp64}.json` (8 RHS columns), `S0_solve-vector_{fp32,fp64}.json`. Times in ms.

| dtype | RHS | op | n=16 | n=27 | n=32 | n=64 |
|---|---|---|---|---|---|---|
| FP64 | matrix | lower_solve | 0.0309 | 0.1756 | 0.1210 | 2.9458 |
| FP64 | matrix | chol_solve | 0.0788 | 0.3068 | 0.3324 | 5.0253 |
| FP64 | vector | lower_solve | 0.0401 | 0.0972 | 0.1293 | 2.7630 |
| FP64 | vector | chol_solve | 0.0312 | 0.2052 | 0.2901 | 5.6110 |
| FP32 | matrix | lower_solve | 0.0248 | 0.0989 | 0.0651 | 0.7448 |
| FP32 | matrix | chol_solve | 0.0372 | 0.1774 | 0.1664 | 2.0746 |
| FP32 | vector | lower_solve | 0.0399 | 0.0615 | 0.0694 | 0.8033 |
| FP32 | vector | chol_solve | 0.0633 | 0.1276 | 0.1545 | 2.1674 |

### S1: SYCL vector-RHS back substitution (n in [16, 128])

Change: in `scalar_cholesky_back_substitution` (`tile_solve.h`), added a SYCL branch for vector RHS that mirrors the existing vector forward-substitution branch. Sub-group 0 holds the residuals in registers (row = lane + slot * width), solves from the last row up, and broadcasts each solved value with `group_broadcast`. B0 ran this case on thread 0 only. Matrix-RHS and other paths are untouched.

Files: `S1_vec-backsub_{fp32,fp64}.json`. Speedup vs S0 vector (S0 / S1, above 1.00 is faster).

| dtype | op | n=16 | n=27 | n=32 | n=64 |
|---|---|---|---|---|---|
| FP64 | chol_solve | 0.0662 (0.47x) | 0.1632 (1.26x) | 0.2185 (1.33x) | 3.8211 (1.47x) |
| FP64 | lower_solve (control, code unchanged) | 0.0681 (0.59x) | 0.0986 (0.99x) | 0.1308 (0.99x) | 2.7646 (1.00x) |
| FP32 | chol_solve | 0.0345 (1.83x) | 0.0997 (1.28x) | 0.1146 (1.35x) | 1.2685 (1.71x) |
| FP32 | lower_solve (control, code unchanged) | 0.0537 (0.74x) | 0.0648 (0.95x) | 0.0693 (1.00x) | 0.8032 (1.00x) |

n=16 is noise: the unchanged `lower_solve` control moved by 0.59x to 0.74x there, so no n=16 claim is made. For n=27 to 64 the controls are within about 5% of 1.00x, so the 1.26x to 1.71x gains are above that noise band. One run per configuration.

Implied back-substitution time (`chol_solve` minus `lower_solve` in the same run; indicative only, since it subtracts two noisy medians):

| dtype | n=27 S0 -> S1 | n=32 S0 -> S1 | n=64 S0 -> S1 |
|---|---|---|---|
| FP64 | 0.108 -> 0.065 ms | 0.161 -> 0.088 ms | 2.848 -> 1.057 ms |
| FP32 | 0.066 -> 0.035 ms | 0.085 -> 0.045 ms | 1.364 -> 0.465 ms |

Correctness: `test_tile_solve_no_mathdx` (93 tests), `test_tile_cholesky` (74 tests), and `test_tile_solve` (19 tests, 10 skipped as before) pass with CPU and all three SYCL devices selected.

Status: kept. This is a code change in `tile_solve.h`.

## S1b: load/store control (no code change vs S1)

Harness addition: with `--vector-rhs` the harness also runs `load_store`, which loads the factor and RHS to shared memory, multiplies the RHS by one factor element, and stores it. It has the same global traffic as a solve and no substitution work. The result is checked against NumPy. Files: `S1_vec-loadstore_{fp32,fp64}.json` (this is the S1 code; the solve rows come from a second run of it). Times in ms, vector RHS.

| dtype | op | n=16 | n=27 | n=32 | n=64 |
|---|---|---|---|---|---|
| FP64 | load_store | 0.0164 | 0.0302 | 0.0401 | 1.4390 |
| FP64 | lower_solve | 0.0199 | 0.0971 | 0.1294 | 2.7592 |
| FP64 | chol_solve | 0.0440 | 0.1615 | 0.2165 | 3.8181 |
| FP32 | load_store | 0.0145 | 0.0271 | 0.0249 | 0.3120 |
| FP32 | lower_solve | 0.0161 | 0.0638 | 0.0792 | 0.8012 |
| FP32 | chol_solve | 0.0163 | 0.0985 | 0.1133 | 1.2664 |

At n=64 FP64 the load/store alone is 1.44 ms of the 3.82 ms `chol_solve`: 38%. Subtracting it, forward substitution is about 1.32 ms and back substitution about 1.06 ms. Load/store time falls in proportion to block_dim (probe, FP64, `/tmp/probe_loadstore.json`, not kept): n=64 takes 1.44, 0.72, 0.37 ms at block 32, 64, 128; n=48 takes 0.25, 0.13, 0.07 ms. Time per loaded element rises with n (n=32 to 64 is a 36x time increase for 4x the data), so the SYCL shared-memory copy in `tile_shared_t::copy_from_global` is the dominant cost at n=64, not the substitution. The cause is untested; load latency not overlapping across the per-thread loop is one hypothesis.

## S2: batched global loads in the SYCL shared-memory copy (tried, reverted)

Change (`tile.h`, `copy_from_global` scalar path, N >= 2, SYCL only): each thread issued 8 global loads into registers before storing them to shared memory, using `Layout::coord_from_linear` per element instead of the incremental coordinate iterator. Reverted; `git diff` on `tile.h` is empty.

Files: `S2_batched-load_vec_{fp32,fp64}.json`. Speedup vs S1b (S1b / S2; above 1.00 is faster).

| dtype | op | n=16 | n=27 | n=32 | n=64 |
|---|---|---|---|---|---|
| FP64 | load_store | 0.0151 (1.09x) | 0.0523 (0.58x) | 0.0509 (0.79x) | 0.7210 (2.00x) |
| FP64 | chol_solve | 0.0443 (0.99x) | 0.2238 (0.72x) | 0.2194 (0.99x) | 2.8638 (1.33x) |
| FP32 | load_store | 0.0146 (0.99x) | 0.0352 (0.77x) | 0.0308 (0.81x) | 0.3658 (0.85x) |
| FP32 | chol_solve | 0.0169 (0.96x) | 0.1063 (0.93x) | 0.1151 (0.98x) | 1.3180 (0.96x) |

Result: it helps FP64 n=64 only (load_store 2.00x, chol_solve 1.33x). It is slower for FP64 n=27 and for FP32 at n=27, 32, 64, including load_store 0.58x to 0.85x. Rejected because it is slower in most cells and improves only FP64 n=64. The per-element coordinate math may have cost more than the overlap gained; not tested. A variant that keeps the iterator, or applies only above a size threshold, was not tried.

## S3: faster global-to-shared tile copy (`copy_from_global`, SYCL only)

Motivation: S1b showed the copy dominates at n=64. Each variant below is one change, with the baseline for its row being S1b (the S1 code, vector RHS, block 32, batch 1024). Applies to dense, in-bounds tiles that span full inner dimensions (the check `tile_can_coalesce` already used on CUDA); everything else keeps the original scalar path. Files: `S3a_flat-copy_{vec,matrix}_{fp32,fp64}.json`, `S3b_float4-copy_*`, `S3c_float4-tail_*`, `S3d_prefetch_*`, `S3e_subgroup-block-read_*`, `S3f_block-read-prefetch_*`, `S3e_factor_{fp32,fp64}.json`.

Variants:
- S3a: flat linear copy, one element per iteration, no coordinate math.
- S3b: S3a plus 128-bit (`float4`) loads and stores when the tile size is a multiple of 16 bytes and both addresses are 16-byte aligned.
- S3c: S3b plus a scalar tail so sizes that are not a multiple of 16 bytes also vectorize. Not an improvement over S3b; dropped.
- S3d: S3b plus `sycl::ext::oneapi::experimental::prefetch` of the whole tile (64 bytes per call) before the copy.
- S3e: sub-group block read (`group_load`, striped placement, `full_group`, 8 elements per lane) for 4-byte and 8-byte element types, scalar tail for the remainder. Kept.
- S3f: S3e plus the prefetch of S3d. Dropped.

Vector RHS, ms (speedup vs S1b in parentheses; above 1.00 is faster). `load_store` is the control from S1b.

FP64 `load_store`

| variant | n=16 | n=27 | n=32 | n=64 |
|---|---|---|---|---|
| S1b | 0.0164 | 0.0302 | 0.0401 | 1.4390 |
| S3a | 0.0147 (1.12x) | 0.0220 (1.37x) | 0.0344 (1.17x) | 1.3170 (1.09x) |
| S3b | 0.0149 (1.10x) | 0.0219 (1.38x) | 0.0323 (1.24x) | 0.7573 (1.90x) |
| S3c | 0.0172 (0.95x) | 0.0256 (1.18x) | 0.0322 (1.25x) | 0.7599 (1.89x) |
| S3d | 0.0165 (0.99x) | 0.0266 (1.14x) | 0.0352 (1.14x) | 0.3743 (3.84x) |
| S3e | 0.0150 (1.09x) | 0.0184 (1.64x) | 0.0199 (2.02x) | 0.3565 (4.04x) |
| S3f | 0.0152 (1.08x) | 0.0254 (1.19x) | 0.0225 (1.78x) | 0.2276 (6.32x) |

FP32 `load_store`

| variant | n=16 | n=27 | n=32 | n=64 |
|---|---|---|---|---|
| S1b | 0.0145 | 0.0271 | 0.0249 | 0.3120 |
| S3a | 0.0146 (0.99x) | 0.0158 (1.72x) | 0.0200 (1.25x) | 0.2473 (1.26x) |
| S3b | 0.0161 (0.90x) | 0.0252 (1.08x) | 0.0143 (1.74x) | 0.0956 (3.26x) |
| S3c | 0.0164 (0.88x) | 0.0291 (0.93x) | 0.0145 (1.72x) | 0.0958 (3.26x) |
| S3d | 0.0155 (0.94x) | 0.0269 (1.01x) | 0.0146 (1.71x) | 0.1041 (3.00x) |
| S3e | 0.0151 (0.96x) | 0.0152 (1.78x) | 0.0164 (1.52x) | 0.0707 (4.41x) |
| S3f | 0.0150 (0.97x) | 0.0150 (1.81x) | 0.0150 (1.66x) | 0.0779 (4.00x) |

FP64 `chol_solve` (`tile_cholesky_solve`)

| variant | n=16 | n=27 | n=32 | n=64 |
|---|---|---|---|---|
| S1b | 0.0440 | 0.1615 | 0.2165 | 3.8181 |
| S3a | 0.0436 (1.01x) | 0.1539 (1.05x) | 0.2120 (1.02x) | 3.4828 (1.10x) |
| S3b | 0.0428 (1.03x) | 0.1538 (1.05x) | 0.2032 (1.07x) | 2.8983 (1.32x) |
| S3c | 0.0556 (0.79x) | 0.1571 (1.03x) | 0.2032 (1.07x) | 2.9021 (1.32x) |
| S3d | 0.0340 (1.29x) | 0.1538 (1.05x) | 0.2052 (1.05x) | 2.4923 (1.53x) |
| S3e | 0.0448 (0.98x) | 0.1523 (1.06x) | 0.2029 (1.07x) | 2.4951 (1.53x) |
| S3f | 0.0558 (0.79x) | 0.1499 (1.08x) | 0.1994 (1.09x) | 2.3561 (1.62x) |

FP32 `chol_solve`

| variant | n=16 | n=27 | n=32 | n=64 |
|---|---|---|---|---|
| S1b | 0.0163 | 0.0985 | 0.1133 | 1.2664 |
| S3a | 0.0171 (0.95x) | 0.0935 (1.05x) | 0.1112 (1.02x) | 1.2004 (1.05x) |
| S3b | 0.0212 (0.77x) | 0.0936 (1.05x) | 0.1009 (1.12x) | 1.0496 (1.21x) |
| S3c | 0.0212 (0.77x) | 0.1096 (0.90x) | 0.1009 (1.12x) | 1.0498 (1.21x) |
| S3d | 0.0227 (0.72x) | 0.0943 (1.04x) | 0.1017 (1.11x) | 1.0561 (1.20x) |
| S3e | 0.0217 (0.75x) | 0.0887 (1.11x) | 0.1005 (1.13x) | 1.0241 (1.24x) |
| S3f | 0.0220 (0.74x) | 0.0894 (1.10x) | 0.1551 (0.73x) | 1.0326 (1.23x) |

n=16 is at the launch-overhead floor of about 0.015 ms, so differences there are not meaningful. An A/B of factorization at n=8 and 16 with and without the `tile.h` change, two rounds each, gave 0.016 to 0.020 ms for both (and FP64 n=16 0.039 to 0.070 ms for both). The S3f FP32 n=32 `chol_solve` value of 0.1551 is an outlier against 0.1005 for S3e and 0.1017 for S3d; not investigated.

Results by variant:
- S3a (flat copy): small gains, no regressions. Removing coordinate math alone does not fix n=64 (FP64 `load_store` 1.09x), so per-element address math was not the main cost.
- S3b (`float4`): FP64 n=64 `load_store` 1.90x, FP32 3.26x. It only applies when the tile is a multiple of 16 bytes, so n=27 gains come from the flat path only.
- S3c (tail): no gain over S3b. For n=27 the global address of odd worlds is not 16-byte aligned, so those fall back; dropped.
- S3d (prefetch): helps FP64 n=64 a lot (`load_store` 3.84x vs 1.90x for S3b), but not FP64 n=27/32 or FP32.
- S3e (sub-group block read): best across the board in `load_store`: FP64 1.64x, 2.02x, 4.04x at n=27, 32, 64; FP32 1.78x, 1.52x, 4.41x. It also covers n=27 because the tail is scalar and the block read needs only 4-byte alignment.
- S3f (S3e plus prefetch): better only at FP64 n=64 (0.2276 vs 0.3565 ms), worse at FP64 n=27 and n=32 (0.0254 and 0.0225 vs 0.0184 and 0.0199 ms). Dropped: not a consistent gain.

Final choice: S3e. The change in `tile.h` is the flat-copy branch plus the sub-group block read; `git diff` on `tile.h` shows only that.

Implementation notes:
- `group_load` on `const double*` or `const float*` returned the raw bit patterns converted to numbers (for example FP32 1.0 came back as 1.0653532e+09). The kept code loads `unsigned int` or `unsigned long long` and stores the bits to shared memory.
- The sub-group width must be `get_max_local_range()`, not `get_local_linear_range()`. With a block of one thread the local range is 1, the block read ran on a 16-wide hardware sub-group, and `test_cholesky_solve_matrix_block_dim_1` and two other block_dim_1 tests failed. They pass with the max-range check, which also keeps the branch uniform across the work-group.

Final S3e vs the original baselines (vector RHS, ms; S0 is the original code, S1b is S1):

| dtype | op | n=27 S0 / S3e | n=32 S0 / S3e | n=64 S0 / S3e |
|---|---|---|---|---|
| FP64 | chol_solve | 0.2052 / 0.1523 (1.35x) | 0.2901 / 0.2029 (1.43x) | 5.6110 / 2.4951 (2.25x) |
| FP32 | chol_solve | 0.1276 / 0.0887 (1.44x) | 0.1545 / 0.1005 (1.54x) | 2.1674 / 1.0241 (2.12x) |

Matrix RHS (8 columns), ms, S0 vs S3e (S1 does not touch this path, so the change is S3e alone):

| dtype | op | n=27 | n=32 | n=64 |
|---|---|---|---|---|
| FP64 | lower_solve | 0.1756 / 0.1609 (1.09x) | 0.1210 / 0.1054 (1.15x) | 2.9458 / 1.3301 (2.21x) |
| FP64 | chol_solve | 0.3068 / 0.2808 (1.09x) | 0.3324 / 0.2780 (1.20x) | 5.0253 / 3.6397 (1.38x) |
| FP32 | lower_solve | 0.0989 / 0.0897 (1.10x) | 0.0651 / 0.0573 (1.14x) | 0.7448 / 0.4819 (1.55x) |
| FP32 | chol_solve | 0.1774 / 0.1678 (1.06x) | 0.1664 / 0.1519 (1.10x) | 2.0746 / 1.7420 (1.19x) |

Factorization vs B0 (file `S3e_factor_*.json`, block 32, batch 1024; includes the S1 and S3e changes; the factor-only rows are affected only by S3e):

| dtype | op | n=32 B0 / S3e | n=64 B0 / S3e |
|---|---|---|---|
| FP32 | factor | 0.2145 / 0.1644 (1.30x) | 1.7166 / 1.3485 (1.27x) |
| FP32 | factor+solve | 0.3117 / 0.2520 (1.24x) | 3.6779 / 2.3506 (1.56x) |
| FP64 | factor | 0.4126 / 0.3625 (1.14x) | 4.8252 / 3.4633 (1.39x) |
| FP64 | factor+solve | 0.6611 / 0.5381 (1.23x) | 8.9111 / 5.7143 (1.56x) |

At n=8 and n=16 the S3e factorization readings (for example FP32 factor+solve n=8 0.0254 vs B0 0.0182) are inside the run-to-run noise at the launch floor; the A/B above shows no difference.

Correctness: harness assertions against NumPy float64 pass for every row. On CPU and all three SYCL devices, `test_tile_oob`, `test_tile_struct`, `test_tile_view`, `test_tile_load_indexed`, `test_tile_load_extract`, `test_tile_matmul`, `test_tile_cholesky`, `test_tile_cholesky_no_mathdx`, `test_tile_solve`, `test_tile_solve_no_mathdx`, `test_tile_empty`, `test_tile_fused_ops` pass. `test_tile` (3 failures, 3 errors) and `test_tile_reduce` (69 errors, "SYCL module requires N bytes of local memory" and similar) fail identically with the committed `tile.h`, so they are not caused by this change. I did not investigate them. The CPU path is untouched (`#if defined(__SYCL_DEVICE_ONLY__)`).

Remaining gap at n=64 FP64, vector RHS, after S1 and S3e: `load_store` 0.36 ms, `chol_solve` 2.50 ms. The solve itself is about 2.1 ms of that.

## Header table refresh (`tile_solve.h`)

The SYCL B70 column of the performance table in `tile_solve.h` was replaced with a new run of the header's own reproduction settings: `--operation solves --dtype float64 --sizes 4 8 16 32 64 --block-dims 32 --batch 64`, 8 RHS columns, on `sycl:1` (`sycl:0` was in use). Files: `header_solves_fp64_batch64.json` (current code, S1 and S3e) and `header_solves_fp64_batch64_pre-change.json` (committed `tile.h` and `tile_solve.h`, same device and settings). Times in us; speedup is pre-change / current.

| op | n=4 | n=8 | n=16 | n=32 | n=64 |
|---|---|---|---|---|---|
| lower_solve, pre-change | 14.9 | 19.4 | 17.4 | 18.3 | 123.3 |
| lower_solve, current | 14.5 (1.03x) | 16.6 (1.17x) | 14.8 (1.18x) | 14.3 (1.28x) | 75.4 (1.64x) |
| chol_solve, pre-change | 17.5 | 17.3 | 16.6 | 48.5 | 253.6 |
| chol_solve, current | 15.0 (1.17x) | 15.2 (1.14x) | 14.2 (1.17x) | 40.3 (1.20x) | 216.2 (1.17x) |

Values at n<=16 are at the launch floor of about 15 us, so those ratios are not meaningful. The old header values for the SYCL column (for example 1525.9 us for the n=64 full solve) were not reproduced by the committed code on this setup, which gives 253.6 us; the old values are replaced, not explained.

### Second refresh after C2, C2b and C4

Same settings (`sycl:1`, FP64, 8 RHS columns, block 32, batch 64, sizes 4 8 16 32 64), run three times with the code at the end of C4. Files: `header2_solves_fp64_batch64.json`, `header2_solves_fp64_batch64_run2.json`, `header2_solves_fp64_batch64_run3.json`. The table in `tile_solve.h` now holds the median of the three runs. Times in us.

| op | n=4 | n=8 | n=16 | n=32 | n=64 |
|---|---|---|---|---|---|
| lower_solve, runs | 15.5, 14.7, 15.0 | 15.1, 14.9, 14.8 | 15.9, 14.6, 14.4 | 30.5, 14.5, 14.7 | 81.4, 74.2, 74.2 |
| lower_solve, median | 15.0 | 14.9 | 14.6 | 14.7 | 74.2 |
| chol_solve, runs | 15.6, 14.5, 14.5 | 14.6, 14.6, 14.5 | 30.3, 15.1, 14.6 | 63.9, 40.4, 40.4 | 215.2, 215.0, 215.1 |
| chol_solve, median | 14.5 | 14.6 | 15.1 | 40.4 | 215.1 |

The matrix-RHS numbers are essentially the same as the first refresh (n=64 `chol_solve` 216.2 us then, 215.1 us now): C2 and C2b change the vector-RHS paths only, and C4 only changes how the result tile is stored. A single run at n=32 varied by 1.6x to 2.1x, which is why the header now uses the median of three runs.

## Batch-64 probe on sycl:1 (current code, S1 and S3e; probes, JSON not kept)

FP64, n=64, batch 64 (the header's batch), block 32 unless stated. Times in us.

| measurement | value |
|---|---|
| `load_store` (vector RHS) | 15.7 (launch floor is about 14 to 15) |
| vector `lower_solve` / `chol_solve` | 86 / 146 |
| matrix-RHS `lower_solve` / `chol_solve` | 75 / 216 |
| factor, block 32 / 64 / 128 / 256 | 207 / 138 / 123 / 118 |
| factor+solve, block 32 / 64 / 128 / 256 | 343 / 272 / 264 / 257 |
| matrix-RHS `chol_solve`, block 32 / 64 / 128 | 216 / 209 / 207 |

FP32 at the same settings: factor 77, factor+solve 136, vector `chol_solve` 80. The copy is no longer a bottleneck at batch 64. Factor time stops improving past block 64 (a floor of about 120 us), and the matrix-RHS solve does not change with block size. Neither is explained yet.

## FP32 and FP64 multiply-add microbenchmark (`sycl:1`)

Tool: `tools/benchmark_sycl_fma.py`, file `fma_microbenchmark.json`. Throughput: 1M threads, 8 independent `x = x * a + b` chains per thread, 2000 iterations, median of 7. Latency: 32 threads, one dependent chain, 20000 iterations. One run.

| dtype | throughput (GFLOP/s, mul+add = 2 flops) | dependent mul+add (ns) |
|---|---|---|
| FP32 | 7864 | 39.6 |
| FP64 | 707 | 30.2 |

FP64 is about 11x slower than FP32 on this device. The FP32 latency being higher than FP64 is probably clock ramp-up (FP32 ran first) and is not reliable; read the latency as roughly 30 to 40 ns per dependent step.

Lower bound on FP64 compute for the header workload (arithmetic, not measured): the n=64 factor is about n^3/3 = 87k FMA per matrix, so 64 matrices is about 11.2 MFLOP, which takes at least 16 us even if all of the GPU ran at 0.71 TFLOP/s. The n=64 solve with 8 RHS (forward plus back, about 65k FMA per matrix) is about 8.4 MFLOP, at least 12 us. These are floors for the whole GPU; with only 64 work-groups the real floor is higher. For comparison mathdx takes 54.3 us (factor) and 34.7 us (solve) on the L40. So FP64 rate does not make matching impossible, but it leaves little margin at n=64, and the same work in FP32 has a floor of about 1.4 us and 1.1 us.

## S4a: 4 lanes per column in matrix-RHS forward substitution (tried, reverted)

Change (`tile_solve.h`, `scalar_cholesky_forward_substitution`, matrix RHS, SYCL, n in [16, 96], block_dim a multiple of 4): replace the thread-per-column register panels with the structure the n=64 back substitution already uses (4 lanes per column, residuals in registers, `select_from_group` broadcast per solved row). Motivation: the thread-per-column path leaves 24 of 32 threads idle at 8 RHS columns. Reverted; the original panel path is kept.

Baseline S4base is the current code (S1 and S3e) on `sycl:1`, matrix RHS (8 columns), block 32. Files: `S4base_matrix_b{64,1024}_{fp32,fp64}.json` and `S4a_fwd-4lanes_matrix_b{64,1024}_{fp32,fp64}.json`. FP64 n=96 does not run on this device (the module needs 234128 bytes of local memory, the limit is 131072), so those rows are absent. Times in ms; speedup is S4base / S4a (below 1.00 is slower).

Batch 1024, FP64

| op | n=16 | n=27 | n=32 | n=48 | n=64 |
|---|---|---|---|---|---|
| lower_solve, S4base | 0.0486 | 0.1605 | 0.1054 | 0.4381 | 1.3417 |
| lower_solve, S4a | 0.0330 (1.47x) | 0.1364 (1.18x) | 0.1764 (0.60x) | 0.8273 (0.53x) | 2.6570 (0.50x) |
| chol_solve, S4base | 0.0575 | 0.2808 | 0.2778 | 1.4379 | 3.6633 |
| chol_solve, S4a | 0.0626 (0.92x) | 0.2627 (1.07x) | 0.3641 (0.76x) | 1.8273 (0.79x) | 4.9601 (0.74x) |

Batch 1024, FP32

| op | n=16 | n=27 | n=32 | n=48 | n=64 | n=96 |
|---|---|---|---|---|---|---|
| lower_solve, S4base | 0.0241 | 0.0897 | 0.0435 | 0.1424 | 0.4812 | 2.2432 |
| lower_solve, S4a | 0.0353 (0.68x) | 0.0965 (0.93x) | 0.0979 (0.44x) | 0.3806 (0.37x) | 1.3249 (0.36x) | 4.5739 (0.49x) |
| chol_solve, S4base | 0.0254 | 0.1678 | 0.1517 | 0.5426 | 1.7152 | 9.3611 |
| chol_solve, S4a | 0.0306 (0.83x) | 0.1749 (0.96x) | 0.2023 (0.75x) | 0.7803 (0.70x) | 2.5310 (0.68x) | 10.9207 (0.86x) |

Batch 64 (the header's batch), FP64, ms

| op | n=16 | n=27 | n=32 | n=48 | n=64 |
|---|---|---|---|---|---|
| lower_solve, S4base | 0.0166 | 0.0505 | 0.0266 | 0.0363 | 0.0753 |
| lower_solve, S4a | 0.0155 | 0.0222 | 0.0359 | 0.0505 | 0.1573 |
| chol_solve, S4base | 0.0195 | 0.0447 | 0.0802 | 0.0861 | 0.2161 |
| chol_solve, S4a | 0.0200 | 0.0545 | 0.0526 | 0.1137 | 0.2969 |

Batch 64 FP32 shows the same pattern (n=64 `lower_solve` 0.0390 to 0.0803 ms, `chol_solve` 0.1020 to 0.1534 ms); the files have every row. Single runs; at batch 64 and n<=32 the values are near the launch floor and vary by tens of percent, so only the n>=48 differences are clear.

Result: slower for n >= 32 in both dtypes and both batch sizes (0.36x to 0.79x at batch 1024), with small gains only at n=16 (FP64) and n=27 (FP64). The hypothesis that idle threads were the limit is wrong for this path: adding a sub-group `select_from_group` per solved row costs more than the serial FMAs it removes. The same cost shows in the vector forward substitution (also a per-row sub-group broadcast), which is no faster than the thread-per-column path at n=64.

Observation from the baseline, not yet acted on: back substitution is the larger half at the sizes that have no 4-lane branch. At batch 1024, back (`chol_solve` minus `lower_solve`) is 1.00 ms at FP64 n=48 and 7.1 ms at FP32 n=96, against 0.44 ms and 2.2 ms for the forward solve; at n=64 (which has the 4-lane branch) FP64 back is 2.3 ms against 1.34 ms forward. Only n=64 has the 4-lane back-substitution branch, so a better back substitution for other sizes is the next candidate.

## Candidate experiments C1 to C4 (`sycl:1`)

All four were run one at a time against a same-device baseline taken immediately before (current code at that point), block 32, FP64 and FP32, batch 1024 and batch 64. Speedup is baseline / experiment (above 1.00 is faster). At batch 64 and n <= 32 times sit at the launch floor and vary by tens of percent between runs, so conclusions use batch 1024 and, for n >= 48, batch 64. Files: `S4base_matrix_*`, `C1_backsub-panels_matrix_*`, `C2base_vec_*`, `C2_const-lane-fwd_vec_*`, `C2b_const-lane-bwd_vec_*`, `C3base_factor_*`, `C3_diag-subgroup_factor_*`, `C4_block-write_factor_*`, `store_probe_before.json`, `C4_block-write_store_probe.json`. FP64 n=96 does not run on this device (local memory limit), so it is absent.

| id | change | verdict |
|---|---|---|
| C1 | thread-per-column register-panel back substitution, matrix RHS, n in [16, 96] except 64 | no effect, reverted |
| C2 | vector forward substitution with a compile-time source lane for each broadcast | kept |
| C2b | same for vector back substitution | kept |
| C3 | factor diagonal block on 8 lanes with sub-group broadcasts instead of thread 0 | slower, reverted |
| C4 | sub-group block write in `copy_to_global` (dense in-bounds tiles, 4- or 8-byte elements) | kept |

### C1: register-panel back substitution (matrix RHS, n != 64), reverted

`cholesky_solve` and `lower_solve`, batch 1024 (`lower_solve` is a control: its code is unchanged). Baseline times in ms from `S4base`.

| dtype | op | n=27 | n=32 | n=48 | n=64 | n=96 |
|---|---|---|---|---|---|---|
| FP64 | lower_solve (control) | 0.99x | 1.00x | 1.00x | 1.01x | n/a |
| FP64 | chol_solve | 0.2808 → 0.2962 (0.95x) | 0.2778 → 0.2873 (0.97x) | 1.4379 → 1.4307 (1.00x) | 3.6633 → 3.6385 (1.01x) | n/a |
| FP32 | lower_solve (control) | 1.00x | 1.00x | 1.00x | 1.00x | 1.00x |
| FP32 | chol_solve | 0.1678 → 0.1626 (1.03x) | 0.1517 → 0.1395 (1.09x) | 0.5426 → 0.4934 (1.10x) | 1.7152 → 1.7154 (1.00x) | 9.3611 → 8.4741 (1.10x) |

No gain for FP64 and at most 1.10x for FP32 in a single run, so the register panels do not fix the back substitution. The per-thread serial chain of reads of the factor from shared memory is unchanged by this layout. Reverted; `tile_solve.h` has no C1 code. Batch 64 rows are in the JSON files and show no consistent change at n >= 48 (FP64 `chol_solve` n=48 0.0861 → 0.0849, n=64 0.2161 → 0.2177 ms).

### C2 and C2b: compile-time source lane for sub-group broadcasts (vector RHS), kept

Hypothesis from S4a: the broadcast with a runtime source lane (`column % width`) is expensive. Change: in the SYCL vector paths of `scalar_cholesky_forward_substitution` (C2) and `scalar_cholesky_back_substitution` (C2b), run the row loop fully unrolled with the sub-group width as a compile-time constant (16 or 32), so each `group_broadcast` source lane is a constant. Other widths keep the original code.

The first version only handled width 16 and made no difference at all (for example FP64 n=64 `lower_solve` 1.4367 vs 1.4402 ms). I inferred that the sub-group width on this device is 32 and did not print it directly; adding the width-32 version gave the gains below.

Vector RHS, batch 1024, ms (speedup vs `C2base`; C2b includes C2).

| dtype | op | variant | n=27 | n=32 | n=48 | n=64 | n=96 |
|---|---|---|---|---|---|---|---|
| FP64 | lower_solve | base | 0.0861 | 0.1123 | 0.4703 | 1.4402 | n/a |
| FP64 | lower_solve | C2 | 0.0638 (1.35x) | 0.0809 (1.39x) | 0.3698 (1.27x) | 1.0868 (1.33x) | n/a |
| FP64 | chol_solve | base | 0.1527 | 0.2030 | 0.8437 | 2.5019 | n/a |
| FP64 | chol_solve | C2 | 0.1294 (1.18x) | 0.1696 (1.20x) | 0.7345 (1.15x) | 2.1359 (1.17x) | n/a |
| FP64 | chol_solve | C2b | 0.1061 (1.44x) | 0.1383 (1.47x) | 0.6342 (1.33x) | 1.7878 (1.40x) | n/a |
| FP32 | lower_solve | base | 0.0501 | 0.0552 | 0.1601 | 0.5589 | 2.2933 |
| FP32 | lower_solve | C2 | 0.0371 (1.35x) | 0.0371 (1.49x) | 0.1147 (1.40x) | 0.3616 (1.55x) | 1.5292 (1.50x) |
| FP32 | chol_solve | base | 0.0887 | 0.1005 | 0.2906 | 1.0241 | 3.9797 |
| FP32 | chol_solve | C2 | 0.0758 (1.17x) | 0.0829 (1.21x) | 0.2452 (1.19x) | 0.8269 (1.24x) | 3.2150 (1.24x) |
| FP32 | chol_solve | C2b | 0.0599 (1.48x) | 0.0644 (1.56x) | 0.2024 (1.44x) | 0.6422 (1.59x) | 2.4990 (1.59x) |

At batch 64 (the header's batch) FP64 n=64 `chol_solve` goes 0.1458 → 0.1026 ms (1.42x) and FP32 n=96 0.2302 → 0.1403 ms (1.64x); smaller n at batch 64 are within the noise. The gain is consistent across sizes and both dtypes at batch 1024, so the runtime-lane broadcast was a real cost, of the order of 0.3 to 0.6 ms of a 1.4 to 2.5 ms solve at n=64. The same cost probably applies to other runtime-lane shuffles (the n=64 matrix back substitution uses `select_from_group` with a per-lane source and cannot take a constant lane as written); not tried.

### C3: diagonal block of the factor on 8 lanes, reverted

Change (`tile_cholesky.h`, panel path n in (32, 96]): replace the thread-0 factorization of each 8x8 diagonal block with one row per lane of sub-group 0, in registers, 36 constant-lane broadcasts, same operation order as the original. Motivation: the factor stops improving past block 64 at batch 64 (batch-64 probe), which I read as a serial part.

Factor only, batch 1024, ms (speedup vs `C3base`):

| dtype | n=33 | n=48 | n=64 | n=96 |
|---|---|---|---|---|
| FP64 base | 0.4127 | 1.1114 | 3.4807 | n/a |
| FP64 C3 | 0.4244 (0.97x) | 1.5444 (0.72x) | 4.9634 (0.70x) | n/a |
| FP32 base | 0.2524 | 0.3570 | 1.3488 | 7.1428 |
| FP32 C3 | 0.2739 (0.92x) | 0.4680 (0.76x) | 1.7696 (0.76x) | 8.1876 (0.87x) |

Slower at every size, and the same at batch 64 (FP64 n=64 0.2112 → 0.2963 ms). So the thread-0 diagonal step is not the factor's dominant serial cost, or this replacement costs more than it saves. The earlier hypothesis that it explained the floor at block 256 is not supported. Reverted; `git diff` on `tile_cholesky.h` is empty.

### C4: sub-group block write in `copy_to_global`, kept

Change (`tile.h`, `copy_to_global`, SYCL only): for dense in-bounds tiles that span full inner dimensions with 4- or 8-byte elements, write with `group_store` (striped placement, 8 elements per lane) from shared memory, scalar tail for the remainder. Same structure as the S3e block read, with unsigned-integer bit reinterpretation. Other tiles keep the original scalar store.

Store cost, `tools/benchmark_sycl_tile_store.py` (load tile then store full tile, versus load only), ms, before / after:

| dtype | batch | n | load only | load + store before | load + store after | speedup of the store path |
|---|---|---|---|---|---|---|
| FP64 | 1024 | 48 | 0.0476 | 0.2359 | 0.1061 | 2.22x |
| FP64 | 1024 | 64 | 0.2530 | 0.6302 | 0.3299 | 1.91x |
| FP32 | 1024 | 48 | 0.0179 | 0.1031 | 0.0292 | 3.53x |
| FP32 | 1024 | 64 | 0.0625 | 0.3659 | 0.1585 | 2.31x |
| FP64 | 64 | 64 | 0.0136 | 0.0535 | 0.0331 | 1.62x |
| FP32 | 64 | 64 | 0.0138 | 0.0394 | 0.0167 | 2.36x |

The probe asserts the stored tile equals the source. The store was a large share of the factorization: at FP32 n=64 batch 1024 it cost 0.30 ms of 1.35 ms.

Factor only and factor plus solve, speedup vs `C3base` (which includes C2 and C2b for the solve part):

| dtype | batch | op | n=33 | n=48 | n=64 | n=96 |
|---|---|---|---|---|---|---|
| FP64 | 1024 | factor | 0.3888 (1.06x) | 0.7784 (1.43x) | 2.6040 (1.34x) | n/a |
| FP64 | 1024 | factor+solve | 0.5320 (1.16x) | 1.3154 (1.29x) | 4.1635 (1.25x) | n/a |
| FP32 | 1024 | factor | 0.2324 (1.09x) | 0.2778 (1.28x) | 1.1786 (1.14x) | 5.4663 (1.31x) |
| FP32 | 1024 | factor+solve | 0.2998 (1.07x) | 0.4693 (1.15x) | 1.7670 (1.13x) | 7.7663 (1.14x) |
| FP64 | 64 | factor | 0.0560 (1.06x) | 0.0453 (1.45x) | 0.1528 (1.38x) | n/a |
| FP32 | 64 | factor | 0.0585 (1.09x) | 0.0526 (1.28x) | 0.0674 (1.15x) | 0.3198 (1.32x) |

Caveat: `group_store` needs a 16-byte-aligned global pointer for the fast path; otherwise the library falls back to its own element-wise path, which is correct but not faster. Tiles that start on an unaligned address (for example odd worlds of an odd n) were not benchmarked separately; at n=27 the store probe shows 1.05x to 1.86x.

### Correctness for C2, C2b, C4

Harness assertions against NumPy float64 pass for every row. On CPU and all three SYCL devices, these modules pass: `test_tile_oob`, `test_tile_struct`, `test_tile_view`, `test_tile_load_indexed`, `test_tile_load_extract`, `test_tile_matmul`, `test_tile_cholesky`, `test_tile_cholesky_no_mathdx`, `test_tile_solve`, `test_tile_solve_no_mathdx`, `test_tile_empty`, `test_tile_fused_ops`. `test_tile` (3 failures, 3 errors) and `test_tile_reduce` (69 errors) fail with exactly the same test names as with the committed headers, so nothing new fails.

### State after C1 to C4

Code in the working tree: S1 and C2, C2b (`tile_solve.h`), S3e and C4 (`tile.h`). `tile_cholesky.h` is unmodified. The `tile_solve.h` header table was refreshed after C4 (see the end of the header table refresh section).

## Experiments E1 to E3 (`sycl:1`)

Same method as C1 to C4: each change against a same-device baseline taken just before it, block 32 unless stated, FP64 and FP32, batch 64 and 1024. Speedup is baseline / experiment (above 1.00 is faster). At batch 64 and small n the launch floor (about 15 us) and run-to-run variation hide differences, so the batch-1024 rows carry the conclusions. Files: `E1base_factor_*`, `E1_const-lane-factor_factor_*`, `E2base_matrix_*`, `E2_scalar-bwd64_matrix_*`, `E3_blocks_factor_*`, `E3_blocks_matrix_*`.

| id | change | verdict |
|---|---|---|
| E1 | constant-lane broadcasts in the factor's sub-group register path, n in [17, 32] | kept |
| E2 | A/B of the n=64 matrix back-substitution branch against the plain scalar path | branch is faster, kept unchanged |
| E3 | block-size sweep with the current code | configuration finding, no code change |

### E1: constant-lane factor register path (n in [17, 32]), kept

Change (`tile_cholesky.h`, `scalar_cholesky_impl`, SYCL, n in [16, 32]): the path used `owner = j % width` with a runtime sub-group width, so every one of its roughly 500 `group_broadcast` calls at n=32 had a runtime source lane. The same body is now also instantiated with the width as a compile-time constant (16 or 32), as in C2, selected at run time; the original code stays as the fallback for other widths. It is applied for n > 16 only: at n=16 the constant-lane version was slower and reproducibly so (three alternating A/B rounds at batch 1024: FP64 factor 0.0454 vs 0.0527 ms, FP32 0.0198 vs 0.0258 ms), so n=16 keeps the original path and is unchanged (1.00x below).

Batch 1024, ms (E1base → E1, speedup):

| dtype | op | n=16 | n=27 | n=32 |
|---|---|---|---|---|
| FP64 | factor | 0.0454 → 0.0453 (1.00x) | 0.2422 → 0.1449 (1.67x) | 0.3553 → 0.2144 (1.66x) |
| FP64 | factor+solve | 0.0843 → 0.0842 (1.00x) | 0.3452 → 0.2528 (1.37x) | 0.4847 → 0.3545 (1.37x) |
| FP32 | factor | 0.0197 → 0.0197 (1.00x) | 0.1249 → 0.0467 (2.68x) | 0.1594 → 0.0554 (2.88x) |
| FP32 | factor+solve | 0.0176 → 0.0176 (1.00x) | 0.1745 → 0.1119 (1.56x) | 0.2259 → 0.1219 (1.85x) |

Batch 64 (the header's batch), ms:

| dtype | op | n=27 | n=32 |
|---|---|---|---|
| FP64 | factor | 0.0427 → 0.0222 (1.92x) | 0.0668 → 0.0405 (1.65x) |
| FP64 | factor+solve | 0.0712 → 0.0390 (1.82x) | 0.0736 → 0.0637 (1.16x) |
| FP32 | factor | 0.0308 → 0.0155 (1.99x) | 0.0524 → 0.0200 (2.62x) |
| FP32 | factor+solve | 0.0573 → 0.0345 (1.66x) | 0.0731 → 0.0495 (1.48x) |

This confirms the C2 finding: a runtime source lane for `group_broadcast` is expensive on this device. At n=32 FP64 batch 64 the factor is now about 40 us, against 25.3 us for mathdx on the L40 (not matched). The FP32 gain is larger than the FP64 gain.

### E2: n=64 matrix back-substitution branch against the scalar path

I suspected the n=64 four-lane branch (runtime-source `select_from_group`) might now be slower than the plain scalar path. I disabled it temporarily and measured; it is not slower. Back in place, unchanged.

`chol_solve`, matrix RHS, ms (4-lane branch / scalar path; the speedup of the branch is scalar / 4-lane):

| dtype | batch | n=64, 4-lane | n=64, scalar | branch speedup | n=48 (no branch, control) |
|---|---|---|---|---|---|
| FP64 | 1024 | 3.6259 | 4.5770 | 1.26x | 1.4310 vs 1.4304 |
| FP32 | 1024 | 1.7004 | 2.1701 | 1.28x | 0.5383 vs 0.5382 |
| FP64 | 64 | 0.2205 | 0.2745 | 1.24x | 0.0848 vs 0.0848 |
| FP32 | 64 | 0.1013 | 0.1290 | 1.27x | 0.0775 vs 0.0776 |

The branch gives 1.24x to 1.28x on the full solve at n=64 (the forward-substitution control rows are unchanged within noise). Together with S4a this says the sub-group approach helps the back substitution at n=64 but hurt the forward substitution; the constant-source-lane form is not available for it as written.

### E3: block-size sweep with the current code

Speedup vs block 32, same batch. Factor and factor+solve; batch 1024.

| dtype | op | n | block 64 | block 128 | block 256 |
|---|---|---|---|---|---|
| FP64 | factor | 64 | 1.36x | 1.47x | 1.53x |
| FP64 | factor+solve | 64 | 1.23x | 1.28x | 1.31x |
| FP32 | factor | 64 | 1.43x | 1.66x | 1.72x |
| FP32 | factor+solve | 64 | 1.20x | 1.34x | 1.37x |
| FP64 | factor | 32 | 0.84x | 0.68x | 0.59x |
| FP64 | factor+solve | 32 | 0.87x | 0.74x | 0.60x |
| FP32 | factor | 32 | 1.03x | 0.99x | 0.53x |
| FP32 | factor+solve | 32 | 1.05x | 1.00x | 0.52x |

At batch 64: FP64 n=64 factor 1.30x, 1.40x, 1.44x at blocks 64, 128, 256 (0.1530 ms at block 32 to 0.1065 ms at block 256). FP64 n=32 gets worse with larger blocks (0.94x, 0.73x, 0.71x); FP32 n=32 factor at batch 64 improves 1.53x to 1.60x, but factor+solve at n=32 FP32 is erratic (0.49x to 0.77x), so I do not use it.

Matrix-RHS solves, batch 1024: n=64 `chol_solve` 1.06x (FP64) and 1.04x (FP32) at block 64, 1.08x and 1.12x at block 128; n=32 is best at block 32 or 64 and 0.68x to 0.78x at block 128.

Reading: for the factor, n=64 wants a large block (128 to 256 gives 1.5x to 1.7x at batch 1024), n=32 wants 32 (FP64) or 32 to 64 (FP32). The solve path is nearly insensitive. In `mujoco_warp/_src/types.py` the block dimensions are configurable (`cholesky_factorize` and `cholesky_factorize_solve` default to 32, `cholesky_solve` to 64); I did not change them. Block 256 at n=32 FP32 doubles the time, so a per-size choice is needed rather than one larger value.

### Correctness for E1

Harness assertions against NumPy float64 pass for every E1 row (n=16, 27, 32). On CPU and all three SYCL devices these pass: `test_tile_oob`, `test_tile_struct`, `test_tile_view`, `test_tile_load_indexed`, `test_tile_load_extract`, `test_tile_matmul`, `test_tile_cholesky`, `test_tile_cholesky_no_mathdx`, `test_tile_solve`, `test_tile_solve_no_mathdx`, `test_tile_empty`, `test_tile_fused_ops`. `test_tile` (3 failures, 3 errors) and `test_tile_reduce` (69 errors) fail with the same test names as with the committed headers; nothing new fails. I did not check that the existing tests cover n between 17 and 31 on SYCL; the harness does cover n=27 and 32.

### State after E1 to E3

Code in the working tree: S1, C2, C2b (`tile_solve.h`), S3e, C4 (`tile.h`), E1 (`tile_cholesky.h`). No code change for E2 and E3.

## Experiments E4 to E10 (`sycl:1`)

Same method as before: each change against a same-device baseline taken just before it (`E4base_*`, `E5base_*`, `E6base_*`, `E9base_*`), block 32, FP64 and FP32, batch 64 and 1024. Speedup is baseline / experiment. Batch-64 values below about 50 us carry large run-to-run variation, so conclusions rest on batch 1024 and, for n >= 48, batch 64. Several of these experiments were run in an earlier session and are reconstructed here from their saved JSON files (`E4_trailing-unroll_*`, `E5_xor-bwd64_*`, `E5b_xor-unroll-bwd64_*`, `E6_bwd-4lane-all_*`, `E7_fwd-4lane-xor_*`, `E7b_fwd-4lane-fp64_*`, `E9_fp32-register-to-48_*`, `E9b_fp32-register-to-40_*`, `E10*`); E5, E6 and E7 are cumulative on top of each other, so the baseline of each is the previous kept state.

| id | change | verdict |
|---|---|---|
| E4 | n in (32, 96] factor, trailing update: for full 8-column panels, hold the row's 8 panel values in registers and run a constant-trip, unrolled inner loop | kept |
| E5 | n=64 matrix back substitution: replace the runtime `select_from_group` with xor shuffles (`permute_group_by_xor` with masks 1 and 2, summed, so 2 shuffles per solved row) | no effect on its own |
| E5b | E5 with the row loop unrolled so the xor masks are compile-time | kept |
| E6 | the xor four-lane back substitution for n in [16, 96], not only n=64 | kept |
| E7 | the xor four-lane forward substitution, FP32 and FP64 | FP32 rejected |
| E7b | the same for FP64 only | kept |
| E8 | find the sizes and precision of the training benchmark | done, see below |
| E9 | FP32 factor: use the constant-lane register path up to n=40 (it stopped at n=32) | kept at 40 |
| E10 | FP64 forward four-lane path only for n > 16 | kept |

### E4: register-held panel values in the trailing update

Factor only, batch 1024, ms: n=33 FP64 0.3887 → 0.3126 (1.24x), FP32 0.2324 → 0.1693 (1.37x); n=48 and n=64 are within 1% to 7% (FP32 n=64 1.1787 → 1.1053, 1.07x; FP64 n=64 2.6040 → 2.6293, 0.99x). The FP32 n=48 batch-64 value 0.0524 → 0.0686 (0.76x) is noise (batch-1024 1.03x). Helps the n=33 case; neutral otherwise.

### E5, E5b: xor shuffles in the n=64 matrix back substitution

E5 alone changes nothing (`chol_solve` n=64 b1024 FP64 3.6289 → 3.5938 ms, 1.01x). Unrolling the row loop so the xor masks are constants (E5b) is what works. `chol_solve`, matrix RHS, n=64:

| dtype | batch | before | E5b | speedup |
|---|---|---|---|---|
| FP64 | 1024 | 3.6289 | 1.9859 | 1.83x |
| FP32 | 1024 | 1.7005 | 0.7941 | 2.14x |
| FP64 | 64 | 0.2154 | 0.1149 | 1.87x |
| FP32 | 64 | 0.1017 | 0.0621 | 1.64x |

The `lower_solve` rows (code unchanged) stay at 1.00x at batch 1024. This is the same lesson as C2 and E1: sub-group shuffles are cheap when the source is a compile-time constant and expensive when it is not. It also reverses the S4a result: the four-lane scheme loses only with runtime sources.

### E6: four-lane xor back substitution for n in [16, 96]

`chol_solve`, matrix RHS, batch 1024, ms (E6base -> E6). n=64 is the E5b path in both columns, so it shows 1.00x.

| dtype | n=16 | n=27 | n=32 | n=48 | n=64 | n=96 |
|---|---|---|---|---|---|---|
| FP64 | 0.0596 -> 0.0512 (1.16x) | 0.2778 -> 0.1970 (1.41x) | 0.2781 -> 0.1717 (1.62x) | 1.4335 -> 0.6710 (2.14x) | 1.00x | n/a |
| FP32 | 0.0256 -> 0.0211 (1.21x) | 0.1679 -> 0.1202 (1.40x) | 0.1514 -> 0.0810 (1.87x) | 0.5386 -> 0.2497 (2.16x) | 1.00x | 9.3053 -> 5.7340 (1.62x) |

`lower_solve` controls are 1.00x except n=16 (0.88x to 1.77x between runs; noise at the launch floor).

### E7, E7b: four-lane xor forward substitution

Increment over E6, `lower_solve`, batch 1024, FP64: n=27 1.84x, n=32 1.17x, n=48 1.23x, n=64 1.27x (`chol_solve` 1.45x, 1.07x, 1.13x, 1.20x). Applied to FP32 as well (E7) it is slower: `lower_solve` n=32 0.81x, n=48 0.94x, n=64 0.93x, n=96 0.50x, and `chol_solve` n=96 0.70x. So the forward path uses four lanes for FP64 only (E7b) and keeps the 8-row register panels for FP32. FP64 n=16 got slightly slower (`lower_solve` 0.0296 -> 0.0326 ms, `chol_solve` 0.0512 -> 0.0538 ms, batch 1024); E10 restricts the FP64 forward path to n > 16, which gave `chol_solve` n=16 0.0538 -> 0.0512 ms (1.05x) and no change at n=27 in two alternating rounds.

Cumulative result for the matrix-RHS `chol_solve` at batch 1024 (E5base, before E5b, to the final code):

| dtype | n=48 | n=64 | n=96 |
|---|---|---|---|
| FP64 | 1.4335 -> 0.5822 (2.46x) | 3.6289 -> 1.6536 (2.19x) | n/a |
| FP32 | 0.5386 -> 0.2495 (2.16x) | 1.7005 -> 0.7986 (2.13x) | 9.3053 -> 5.7339 (1.62x) |

### E8: what the training benchmark uses

- Precision: mujoco_warp defaults to float32 on the GPU (comment at `io.py` line 469, kernels use `float`). The FP32 rows are the relevant ones, not the FP64 rows that the header and mathdx comparisons use.
- Sizes: `/tmp/enabling_g1_train.py` trains `Mjlab-Velocity-Flat-Unitree-G1` with 4096 envs. The mjlab G1 XML has 29 hinge joints and one free joint, so nv is 35 (I counted joints in the XML; I did not load the model). `_get_padded_sizes` in `io.py` rounds nv up to a multiple of the SYCL tile size (8) when nv > 32, so the solver's Hessian tile is n=40; the mass-matrix block (a single connected block, at most `M_BLOCK_DENSE_MAX` = 64) is n=35 if it is not padded. That is why E9 targets n up to 40. nv <= 32 models pad to a multiple of 4 instead.
- Not done: I did not profile what share of a training step these kernels take.

### E9: FP32 constant-lane register path up to n=40

Change (`tile_cholesky.h`): the E1 sub-group register path covered FP32 and FP64 for n in [17, 32]; it now also covers FP32 for n in [33, 40], and the panel path excludes FP32 n <= 40. FP64 is unchanged. Factor-only, FP32, ms (E9base -> E9b):

| batch | op | n=33 | n=35 | n=40 | n=48 (unchanged path) |
|---|---|---|---|---|---|
| 1024 | factor | 0.1692 -> 0.0753 (2.25x) | 0.1816 -> 0.0658 (2.76x) | 0.1559 -> 0.1393 (1.12x) | 0.2707 -> 0.2706 (1.00x) |
| 1024 | factor+solve | 0.2369 -> 0.1624 (1.46x) | 0.2590 -> 0.1853 (1.40x) | 0.3006 -> 0.2745 (1.10x) | 0.4619 -> 0.4630 (1.00x) |
| 64 | factor | 0.0428 -> 0.0218 (1.96x) | 0.0622 -> 0.0235 (2.65x) | 0.0559 -> 0.0231 (2.42x) | 0.0523 -> 0.0512 (1.02x) |

The earlier trial up to n=48 (`E9_fp32-register-to-48_*`) gave n=40 1.19x and n=48 1.16x on the factor (b1024) but at a large JIT cost, see below; the code stops at 40.

JIT cost (one measurement each, first launch of a single factor kernel including compile, `/tmp/compile_time.py`): committed `tile_cholesky.h`: n=16 3.55 s, n=32 5.87 s, FP32 n=40 3.26 s. Current: n=32 8.28 s, FP32 n=40 about 17 to 18 s, and a trial with the limit at 48 gave n=48 24.7 s. The register path is fully unrolled, so its compile time grows steeply with n, and E1's second width instantiation added about 2.4 s at n=32. The compile result is cached on disk, so this is a one-time cost per size, dtype and Warp version, but it is a real cost to a first run and to CI.

### Headline for the training sizes (current tree against the committed headers)

Factor with `fill_mode="upper"` plus vector-RHS `tile_cholesky_solve`, the form mujoco_warp calls, batch 4096 (the env count), block 32, `sycl:1`, ms. "Committed" is the repository HEAD for `tile.h`, `tile_cholesky.h` and `tile_solve.h`; files `G1base-committed_factor_b4096_*` and `G1cur_factor_b4096_*`.

| dtype | op | n=32 | n=35 | n=40 | n=48 | n=64 |
|---|---|---|---|---|---|---|
| FP32 | factor | 0.6416 -> 0.2053 (3.13x) | 1.0065 -> 0.2528 (3.98x) | 0.9685 -> 0.5145 (1.88x) | 1.6765 -> 1.0614 (1.58x) | 6.6391 -> 4.2238 (1.57x) |
| FP32 | factor+solve | 1.1147 -> 0.4163 (2.68x) | 1.5532 -> 0.5389 (2.88x) | 2.1139 -> 1.0055 (2.10x) | 3.4966 -> 1.7666 (1.98x) | 14.1342 -> 6.6233 (2.13x) |
| FP64 | factor | 1.5773 -> 0.8167 (1.93x) | 2.1628 -> 1.2995 (1.66x) | 2.5189 -> 1.4032 (1.80x) | 5.5585 -> 2.9600 (1.88x) | 18.9372 -> 10.2980 (1.84x) |
| FP64 | factor+solve | 2.5331 -> 1.3517 (1.87x) | 3.3706 -> 1.9105 (1.76x) | 4.9321 -> 2.5089 (1.97x) | 10.6669 -> 4.9911 (2.14x) | 34.9075 -> 16.2204 (2.15x) |

At the G1 sizes (FP32, n=35 and n=40) the factor plus solve is 2.88x and 2.10x faster. This is a kernel-level number; the effect on training step time was not measured.

### Header table refresh

The `tile_solve.h` header table was re-measured (three runs, medians; `header3_*` before E10, `header4_solves_fp64_batch64_run{1,2,3}.json` final). FP64, 8 RHS columns, batch 64, us: `lower_solve` 14.5, 14.0, 14.2, 14.5, 56.6 and `chol_solve` 14.1, 14.1, 14.6, 22.0, 95.9 for n = 4, 8, 16, 32, 64. The n=64 full solve was 215.1 us at the previous refresh and 253.6 us before any SYCL tuning of this series; n=32 (22.0 us) is now level with the 22.4 us in the mathdx column (not a matched comparison).

### Tests

Two SYCL-only tests were added to `warp/tests/tile/test_tile_cholesky_no_mathdx.py`, because the existing tests only reach n=8, 32 and 33: `test_cholesky_factor_solve_size_sweep` (upper factor plus vector-RHS solve, FP32 and FP64, n = 17, 27, 33, 40, 48, 64, batch 4) and `test_matrix_solve_size_sweep` (matrix-RHS `tile_lower_solve` and `tile_cholesky_solve`, FP32 and FP64, n = 17, 48, 64, 8 columns). They use the benchmark's tolerances (FP32 rtol 2e-5, atol 2e-6; FP64 rtol 1e-10, atol 1e-12). The first run took about 110 s because of JIT; 6 tests (2 tests on 3 SYCL devices) pass. I did not run them against the committed headers, so I do not know whether they would catch a regression of the old code; they do compare every output against NumPy. They cover FP32 forward substitution only through n=17, 48, 64 and the FP32 register path at n=33 and 40.

On CPU and all three SYCL devices these modules pass: `test_tile_cholesky`, `test_tile_cholesky_no_mathdx` (45 tests), `test_tile_solve`, `test_tile_solve_no_mathdx`, `test_tile_matmul`, `test_tile_fused_ops`, `test_tile_view`, `test_tile_struct`, and, earlier in this state, `test_tile_oob`, `test_tile_load_indexed`, `test_tile_load_extract` and `test_tile_empty`. `test_tile` (3 failures, 3 errors) and `test_tile_reduce` (69 errors) fail with the same test names as with the committed headers.

### State after E4 to E10

Code in the working tree: S1, C2, C2b, E5b, E6, E7b, E10 (`tile_solve.h`); S3e, C4 (`tile.h`); E1, E4, E9 (`tile_cholesky.h`); plus the two new tests in `test_tile_cholesky_no_mathdx.py`. The header table in `tile_solve.h` is current.

## Training bisect and keep-if-faster rebuild

End-to-end check with `Mjlab-Velocity-Flat-Unitree-G1`, 4096 envs, seed 1234, 12 iterations, `ZE_AFFINITY_MASK=1` (`enabling/mujoco_intel`). Metric: mean iteration time over iterations 3 and later, after a warm JIT pass. Adjacent runs of the same state differ by about 1 to 5 percent, so effects under about 3 percent need an adjacent repeat.

Bisect (committed headers vs changed headers):

| Configuration | Mean iter time (s) |
|---|---|
| Committed (HEAD) | 1.73 |
| `tile.h` changes only | 3.05 |
| `tile_cholesky.h` changes only (E1, E4, E9) | 1.61 |
| `tile_solve.h` changes only | 1.63 |
| All three changed | 2.79 |

Kernel gains did not transfer to training. `tile.h` changes were the main regression.

Feature loop from the `tile_cholesky.h` base (E1, E4, E9), each feature added alone against a same-session baseline (s0 = 1.611 s):

| Feature | Mean iter time (s) | Decision |
|---|---|---|
| S1 (runtime-width sub-group back-substitution) | 1.518 | keep |
| C2 (forward vector, sub-group) | 1.516 | drop (within drift) |
| C2b (constant-width 16/32 dispatch on top of S1) | 1.486 | keep (see note) |
| E5b (matrix back-substitution unroll) | 1.494 | drop (within drift) |
| E5b + E6 (range change) | 1.522 | drop |
| E7b / E10 (matrix forward FP64) | 1.500 | drop (within drift) |
| S3e (`tile.h` copy path) | 1.754 | drop |
| C4 (`tile.h` copy to global) | 1.754 | drop (strongly negative) |

Note on C2b: S1 + C2b measured 1.486 s and 1.519 s; the adjacent S1 repeat measured 1.550 s. Both adjacent pairs show about 31 ms (about 2 percent) lower time with C2b, which is at the drift level. It is kept on that basis, not on a single run.

Final kept state at this point: `tile_cholesky.h` (E1, E4, E9), `tile_solve.h` (S1, C2b), `tile.h` (HEAD). Mean iter time 1.519 s versus 1.611 s baseline (about 6 to 8 percent faster). Only the S1 versus baseline difference is clearly outside drift. The later restore section supersedes the `tile_solve.h` set.

Correctness on the kept state, all SYCL devices visible (`sycl:0`, `sycl:1`, `sycl:2`) and CPU, run with the test runner's device selection set to all devices:

- `test_tile_cholesky`: 74 tests, OK (1 skipped, `test_tile_cholesky_block_cholesky`, "No suitable devices to run the test").
- `test_tile_cholesky_no_mathdx`: 45 tests, OK.
- `test_tile_solve`: 19 tests, OK (10 skipped).
- `test_tile_solve_no_mathdx`: 93 tests, OK.

Running with `ZE_AFFINITY_MASK=1` exposes only one device and gives different counts (42, 25, 19, 55 for the four modules in the same order); the counts above are the full-device run.

## Restore of dropped solve features (`tile_solve.h`)

Request: add back the solve features dropped in the table above if they are faster for other workflows and do not hurt mjwarp training. Kept as-is, the training check was run with the restored set:

- Restored: C2 (forward vector, constant-width 16/32 sub-group), E5b and E6 (matrix back-substitution four-lane xor, n in [16, 96]), E7b and E10 (FP64 matrix forward four-lane xor, n in (16, 96]), S1 and C2b (vector back-substitution sub-group paths).
- Excluded: S3e (`tile.h` copy from global) and C4 (`tile.h` copy to global). Both regressed training (1.754 s) and stay out. `tile.h` is at HEAD.
- Training (same protocol, 12 iterations, mean over iterations 3 and later): restored warm 1.510 s (median 1.500 s), restored timed 1.491 s (median 1.490 s). Kept state 1.519 s, baseline 1.611 s. All within the restored-versus-kept drift.
- Correctness on the restored state, all devices visible: `test_tile_cholesky` 74 OK (1 skipped), `test_tile_cholesky_no_mathdx` 45 OK, `test_tile_solve` 19 OK (10 skipped), `test_tile_solve_no_mathdx` 93 OK.
- Solve re-measure (FP64, block_dim 32, batch 64, one run on `sycl:1`, `tools/benchmark_sycl_cholesky.py --operation solves`):

| n | lower_solve (us) | cholesky_solve (us) |
|---|---|---|
| 4 | 17.0 | 17.3 |
| 8 | 16.9 | 17.0 |
| 16 | 16.6 | 21.6 |
| 32 | 23.5 | 38.4 |
| 64 | 94.9 | 134.1 |

The header in `tile_solve.h` previously showed n=64 values of 56.6 us (lower) and 95.9 us (cholesky), measured before the `tile.h` copy paths were reverted. Those values are replaced with the numbers above. The copy paths also feed the solve benchmark, so the n=64 difference is most likely from the excluded `tile.h` changes (S3e, C4), but this was not isolated.

## Next experiments

Not yet run. Candidates, each a single change against the baseline:
- JIT time of the register path: the constant-lane factor path now costs 8 s at n=32 and 17 s at FP32 n=40 on first use. Options: instantiate only the sub-group width this device uses (32), or restructure the unrolled loops. Measure compile time and run time together.
- n=64 factor: the current `tile_cholesky.h` header reports 250.1 to 252.4 us at FP64 batch 64 (the older 106 to 150 us figure is superseded and was not reproduced in the current tree). mathdx on the L40 is 54 us: C3 and E3 rule out the diagonal block and the thread count; the remaining candidates are the barrier count (three per panel) and the load imbalance of the trailing update.
- Forward substitution for FP32 still uses 8-row register panels (E7 was slower); a constant-source form for FP32 is untried.
- Profile the training run (`Mjlab-Velocity-Flat-Unitree-G1`, 4096 envs) to see what share of a step these kernels take at n=35 and n=40, and pick per-size `block_dim` values for the factor (E3).
