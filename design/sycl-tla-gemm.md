# SYCL*TLA Device GEMM Integration

## Status

**The demonstrated arithmetic failures are repaired in the standalone probe;
production integration remains blocked by performance and incomplete coverage.**
The normalized, compensated XMX reconstruction passes the original failures and
seven additional exact FP32 contract cases on both B70 GPUs. It also matches
same-order FP32 FMA exactly on the existing matrix workloads. It is approximately
12-14 times slower than the standalone vector comparator. There are no skips,
expected-failure annotations, scalar GEMM substitutions, or relaxed tolerances.

The implementation is a standalone device-atom and strided-matrix probe in
`tools/sycl_tla_probe.cpp`. It compiles and runs against Intel SYCL*TLA without
changing Warp's production GEMM dispatch, module options, or physics precision.
It now includes a three-component TF32 reconstruction experiment, but is not a
production Warp tile adapter or a solver acceleration benchmark.

Inspected upstream revision:
`7b56b936b87f799f80dde60c2fd8d11c1128cebb` (SYCL*TLA main).

## Source Findings

- `include/cute/arch/mma_xe.hpp` exposes device-callable `XE_DPAS_TT` atoms.
  Their fragment layouts and assembly use a 16-lane subgroup. Warp work-groups
  must participate uniformly; arbitrary Warp tile storage cannot be passed
  directly as these register fragments.
- The wrapper specializes FP32 accumulation for TF32, BF16, and FP16 operands.
  It does not declare an FP32-by-FP32 DPAS specialization.
- `include/cutlass/gemm/collective/builders/xe_mma_builder.inl` selects a matching
  atom when available, otherwise BF16 or FP16. Supplying a float interface must
  not be interpreted as a guarantee of full-FP32 operand arithmetic.
- CuTe foundations must be included before the atom header. Host fragments are
  typed arrays; device TF32/BF16 fragments use integer storage for raw bits.
- The linked functionality document largely describes inherited NVIDIA CUDA
  configurations. Its CUDA datatype tables are not evidence for Intel support.

## Reproduce the Probe

From the Warp repository root, using the official installed oneAPI compiler:

```sh
git clone https://github.com/intel/sycl-tla.git /tmp/warp-sycl-tla-inspect
git -C /tmp/warp-sycl-tla-inspect checkout 7b56b936b87f799f80dde60c2fd8d11c1128cebb
/opt/intel/oneapi/compiler/2026.1/bin/icpx \
  -fsycl -std=c++17 -O2 -ffp-model=precise \
  -DCUTLASS_ENABLE_SYCL -DSYCL_INTEL_TARGET \
  -I/tmp/warp-sycl-tla-inspect/include \
  tools/sycl_tla_probe.cpp -o /tmp/warp-sycl-tla-probe
timeout 120 /tmp/warp-sycl-tla-probe
```

Reuse an existing checkout rather than repeating the clone command. The probe
requires a Level Zero GPU with 16-lane subgroup support and surfaces runtime
errors. It does not silently skip failed devices.

The initial atom cases run 64 work-groups, one subgroup per group, and verify
every output fragment with uniform inputs. The matrix cases use the upstream
MMA traits to pack nonuniform A/B fragments. They test all four transpose
combinations with padded leading dimensions and a 27-by-27-by-37 GEMM. Row,
column, and K tails are masked. A negative alpha and nonzero beta are tested;
beta zero is also tested with NaN-filled C to detect unwanted reads.

The reconstruction uses `frexp` to normalize each finite operand before splitting
it into three TF32 components by rounding and residual subtraction. Each K term
uses all nine component products through DPAS, with unused K lanes zero-filled.
Compensated summation retains the product's high/low pair. The accumulator is
combined at a common exponent before restoring range, preventing premature
overflow and loss of fused cancellation. Subnormal outputs are rounded directly
in units of `2^-149`, with the residual included and ties rounded to even.
NaN, infinity, and infinity-times-zero are handled explicitly without decomposing
nonfinite operands. GEMM and the alpha/beta epilogue remain in one device kernel.
This correctness-first implementation is not a proof over all IEEE values.

Every matrix output is checked against a CPU FP64 reference using
`atol=1e-5, rtol=1e-5`. A separate ordinary FP32 FMA kernel is checked against the
same reference. The batched case uses 1,024 independently generated matrices.
Every reconstructed output must additionally equal the same-order FP32 FMA
comparator exactly. This is a local algorithm check, not a requirement for
cross-vendor bitwise identity.
These tests do not cover arbitrary Warp tile views, overlapping input/output,
gradients, or solver convergence. Additional exact contract cases now exercise
large finite values, zero multiplication, positive infinity, and an amplified
subnormal input.

The full probe now exits successfully on both GPUs. Any contract failure still
causes a nonzero exit; successful completion does not imply production readiness.

## Observed Results

Both Intel Arc Pro B70 GPUs passed BF16 and TF32 cases whose operands are exactly
representable. For TF32 input `1 + 2^-12` multiplied by `1`, the fused result was
`10`, compared with the full-FP32 reference `10.0009765625`. The probe treats this
difference as evidence of precision loss, not as an acceptable FP32 result.

Individual kernel event durations were approximately 2.7-3.0 microseconds.
These are single-launch capability measurements, not warmed-up throughput,
speedup comparisons, or estimates for MuJoCo-Warp physics.

The original unnormalized reconstruction passed nonuniform inputs on both B70
GPUs before failing the extreme contract cases. Maximum absolute FP64
reference error was approximately `5.61e-7` for the single-matrix layout cases
and `1.18e-6` for the 1,024-matrix case. The corresponding ordinary FP32 FMA
errors were approximately `8.77e-7` and `1.83e-6`. These observations are not
universal error bounds and do not imply bitwise equivalence.

For the 1,024-matrix case, kernel-event timings exclude allocation and transfers
and use five warm-up iterations followed by 25 measured iterations per method.
The two methods are interleaved and synchronized independently. Mean XMX times
were approximately 64.3 and 60.7 microseconds on the two GPUs; ordinary FP32 FMA
times were 111.2 and 109.6 microseconds. The comparator is the probe's simple
FP32 implementation, not Warp's tuned register-blocked GEMM or CUDA/cuBLASDx.
No Warp, solver, or end-to-end physics speedup has been established.

The repaired normalized/compensated implementation passes all layout and beta
variants and the unchanged 1,024-matrix workload on both B70s. Its outputs match
the vector FMA comparator exactly, including maximum FP64-reference errors of
`8.77e-7` for nonzero-beta single matrices and `1.83e-6` for the batch. In the final
run, mean XMX kernel times were `1284.2` and `1589.3` microseconds, versus `110.9`
and `117.6` microseconds for vector FMA, ratios `11.58` and `13.52`. The extra
per-K DPAS calls, normalization, and compensation make this implementation
unsuitable for default acceleration. The earlier speedup does not survive the
arithmetic repair.

## Repaired Contract Failures

Before the repair, exact single-product checks on both B70 GPUs produced:

| Inputs | FP32 FMA reference | Three-component XMX |
| --- | --- | --- |
| `max_float * 0.25` | `8.507058666e37` | NaN |
| `max_float * 0` | `0` | NaN |
| `+Inf * 1` | `+Inf` | NaN |
| `2^-149 * 2^126` | `2^-23` | `0` |

SYCL*TLA's TF32 constructor adds a half-ULP rounding increment before truncation.
For `max_float`, that increment creates infinity. Residual subtraction then
produces infinities or NaNs before the matrix product, even when the FP32 product
is finite. For an infinite operand, the decomposition encounters `Inf - Inf`.
The subnormal case demonstrates that the current DPAS decomposition loses a
contribution which ordinary FP32 FMA preserves as a normal output.

All four original cases now pass exactly on both GPUs. Additional exact cases
cover negative infinity, infinity-times-zero, NaN propagation, fused cancellation,
a finite fused result despite a standalone product overflowing, and positive
and negative subnormal double rounding. All eleven cases pass on each GPU.
NaN cases require a NaN result, not identical payload bits. The intermediate
normalization-only implementation failed cancellation and fused overflow;
compensation repaired those failures. A subsequent check exposed subnormal double
rounding, repaired by rounding the high/low pair directly to the subnormal grid.

A backend-shared regression was added to the existing
`warp/tests/tile/test_tile_matmul.py` suite. It reuses `tile_grouped_gemm`, the
existing 56-matrix batch and 64-thread launch, and checks all finite-case outputs
exactly against FP64 products converted to FP32. No existing tests were modified.
It passed on CPU and both SYCL GPUs. CUDA execution is unavailable on this host;
the same test is registered for CUDA through the original device selection.

The earlier failures did not prove that multi-pass XMX arithmetic is impossible.
The repair demonstrates that these cases can be handled without scalar product
fallbacks, but a universal error analysis, broader exponent/conditioning coverage,
Warp tile/alias/gradient validation, and a performance-positive design are still
required before production deployment. CUDA execution remains unavailable.

## Next Implementation Gate

The remaining correctness-coverage and performance gates must pass before these
integration steps proceed. Production dispatch and existing opt-outs remain
unchanged.

1. Build a general register-fragment adapter for Warp tile layouts in an
   isolated benchmark before touching the production dispatcher. Test
   nonuniform operands, transpose/stride variants, boundary padding, and
  alpha/beta behavior against the existing CUDA-quality tests. Basic strided
  pointer layouts are now implemented; Warp storage/alias/gradient semantics
  and the existing test-suite integration remain outstanding.
2. For default FP32 physics, investigate a multi-component operand decomposition
   using multiple DPAS products. Prove an appropriate FP32 error bound and test
   cancellation, conditioning, exponent extremes, subnormals, NaN/Inf, and
   accumulation order. A few matching examples do not establish the contract.
3. Only integrate a candidate after correctness and matched-shape performance
   gates pass. Honor existing `enable_mathdx_gemm` opt-outs and retain the
   existing path for unsupported layouts/dtypes. Do not add a separate switch
   that bypasses CUDA's eligibility policy.
4. Keep Cholesky and triangular solves as separate device-side FP32 primitives.
   SYCL*TLA matrix instructions are not a cuSolverDx factorization replacement.
5. Profile the actual solver kernels and then measure uninstrumented physics
   using identical model, controls, world count, capacities, solver settings,
   and tolerances. No default XMX or physics speedup is claimed by this probe.