# SYCL Test Coverage and CUDA Parity

## Status: 2026-11-12

Coverage is incomplete and the expanded suites are not passing. Registering an
existing CUDA test on SYCL is not proof that the capability works. The shared
tests retain CUDA workloads, assertions, precision, and tolerances. Do not reduce
them or skip a supported operation merely because it fails or stalls.

Validated environment: Linux, Python 3.14, Warp 1.18.0, PyTorch 2.15.0+xpu,
and two Intel Arc Pro B70 GPUs (`sycl:0`, `sycl:1`). CUDA was disabled in this
build, so CUDA execution and numerical parity were not verified.

Some tests are only performed on CUDA devices instead of CUDA and SYCL devices (e.g. tests/test_tape.py).

### Test Utility Fixes: 2026-11-12

- CUDA and SYCL device selection now share mode validation and selection logic.
  `get_selected_cuda_test_devices("all")` no longer deduplicates architectures,
  and invalid modes raise `ValueError` consistently across wrappers.
- CPU-only subprocesses now mask both CUDA and SYCL visibility. A real child
  process enumerated only CPU even when `env_updates` requested SYCL devices.
- JUnit subtest records and console markers distinguish assertion failures
  (`FAIL`) from unexpected exceptions (`ERROR`), matching unittest counts.

Focused runtime probes passed for all four selection modes, empty devices,
single/multiple architecture groups, invalid modes, GPU-hidden children, and
both subtest outcomes. CUDA enumeration was mocked; CUDA execution is unavailable.
Default backend selection remains the documented CPU/CUDA policy; SYCL coverage
still requires explicit registration outside `"all"` mode. The array suite
explicitly selects `("cpu", "cuda", "sycl")`, so these utility changes do not
exclude its SYCL cases. A fresh run passed **all 142 SYCL array cases** on both
GPUs using the command below.

### Device API Coverage: 2026-11-12

`warp/tests/test_devices.py` shares allocator-access, compute-unit count,
local-memory size, and graph-capability tests across CPU, CUDA, and SYCL. GPU
metric assertions are identical for CUDA and SYCL. The CUDA-only prerequisite
on the access test is removed; distinct SYCL devices and CPU/SYCL pairs must
report no direct allocator access under the current implementation.

SYCL graph tests verify native capability reporting. Conditional graphs remain
unsupported on SYCL. The extra general-purpose lookup/scoped-device and alias
rename tests and the repeated per-GPU mocked graph-capability matrix were
removed because they are not needed for SYCL parity. Real-device graph checks
and the existing access/metric assertions remain unchanged.

CUDA-specific lookup, external-context
mapping/unmapping, architecture, and verification APIs remain separate; CUDA
verification no-ops are not counted as SYCL coverage.

Fresh full-module result: **19 cases, 17 passed, two CUDA-hardware skips**,
including **eight passing SYCL cases** across both Intel GPUs. No SYCL cases are
skipped. CUDA hardware execution remains unavailable.

```bash
cd /home/nathan/Documents/code/enabling/warp
source /home/nathan/Documents/code/enabling/mjlab_test/.venv/bin/activate
timeout --kill-after=5s 120s python -m unittest warp.tests.test_devices -v
timeout --kill-after=5s 300s python -m unittest warp.tests.test_array -k sycl_ -v
```

### Torch Interoperability Coverage: 2026-11-12

The original multi-GPU, accelerator-stream, graph, and bfloat16 functions in
`warp/tests/interop/test_torch.py` now run on SYCL as well as CUDA. Backend
routing changes device names, stream contexts, and graph classes only; array
sizes, sort sizes, graph replay counts, assertions, and tolerances are unchanged.
CUDA array-interface and CUDA APIC-specific tests remain CUDA-only.

Fresh validation against this checkout on both Intel GPUs: **53 SYCL cases,
41 passed, eight errors, four pre-existing skips**. All **20 CPU interop cases
pass**. Of the 21 newly registered SYCL cases, 13 pass and eight error:

- All three multi-GPU tests pass, exercising both GPUs in each test. The two
  conversion tests retain 32 elements and the stream-interoperability test
  retains 1,048,576 elements. Torch's current stream is supplied explicitly to
  `wp.stream_from_torch()` because its no-argument default selects CUDA.
- Both non-default-stream Tape/autograd cases, all four scalar/compound
  bfloat16 cases, and all four Warp-owned graph cases pass.
- Six Torch-owned registered-capture cases error because SYCL
  `wp.capture_begin(external=True)` is not implemented: graph capture on a Torch
  stream, graph capture on a Warp stream, and registered radix-sort capture,
  each on both GPUs.
- Two unregistered Torch-owned radix-sort capture cases error with
  `UR_RESULT_ERROR_UNKNOWN` from Level Zero, one per GPU.
- The four pre-existing direct-XPU-tensor kernel-argument skips remain unchanged.
  No graph failure was converted into a skip or expected failure. The added
  bfloat16 availability check is hardware-based; neither Intel GPU is skipped.

The full SYCL interop suite is therefore not passing. These tests establish
multi-GPU array/stream interop, not multiprocess XCCL training or performance
scaling. CUDA execution remains unavailable in this build.

```bash
cd /home/nathan/Documents/code/enabling/warp
source /home/nathan/Documents/code/enabling/mjlab_test/.venv/bin/activate
timeout --kill-after=5s 240s python -m unittest warp.tests.interop.test_torch -k mgpu -v
timeout --kill-after=5s 240s python -m unittest warp.tests.interop.test_torch -k sycl_ -v
timeout --kill-after=5s 240s python -m unittest warp.tests.interop.test_torch -k cpu -v
```

### Array Fixes: 2026-11-12

All **142 registered SYCL array cases pass** on both GPUs, including four new
array-interface cases. Existing test bodies, assertions, tolerances, and workloads
are unchanged. This resolves the baseline array suite's six failures and 54 error
records.

Root causes and fixes:

- Construction from an existing SYCL Warp array fell through to NumPy
  conversion because only CUDA array-interface inputs had a device-array path.
  SYCL inputs now expose and consume the standard
  `__sycl_usm_array_interface__`, using the existing CUDA device-array
  shape/stride validation and reference-retaining pointer construction, including
  vector and matrix reshaping. Element strides and offsets are normalized to
  byte strides and pointers before entering that shared path. Interface-only
  providers no longer require a sequence `__len__` on either GPU backend.
  Physical device/context mismatches are rejected rather than aliased.
- The SYCL copy branch returned before the shared gradient-copy and tape-recording
  tail. CPU, CUDA, and SYCL copies now share that bookkeeping. Assign/clone
  gradients and the existing copy-adjoint accumulation, consumption, views,
  offsets, and out-of-scope tests pass.
- Host/device staging temporaries now preserve source gradient tracking rather
  than severing the recorded copy chain.
- Runtime zero-step slices only printed an error on SYCL. A raw device trap
  also failed to report the required diagnostic/failure status on this runtime.
  Calling SYCL's `__assert_fail` now rejects the slice in release builds and
  passes the unchanged isolated-subprocess assertion on both GPUs.

Validation after these changes:

- SYCL arrays: **142 passed**, zero failures/errors/skips.
- SYCL tape: **30 cases, 28 passed, two failures**, zero errors/skips.
  Only `test_tape_copy_adjoint_fallback_warning_sycl_0` and `_sycl_1` remain
  failing: the staged host/device path reports `cross-device copy` instead of
  the assertion's expected `non-contiguous copy` warning. The test is unchanged
  and remains enabled; full CPU/SYCL cross-device adjoint parity is not claimed.
- CPU array/tape selection: **89 cases, 88 passed, one skipped** because no
  suitable CUDA device exists for `test_tape_copy_adjoint_cpu_cuda`.
- Exact SYCL gradient regression suite: **40 passed** on both GPUs.

The earlier broader-suite totals below are historical, not a fresh full-suite
run after the array fixes. CUDA execution remains unavailable.

#### SYCL USM Array Interface

Export uses version 1, scalar element strides, zero offset relative to the
logical first-element pointer, and a fresh `SyclQueueRef` capsule for the current
Warp stream. Each capsule retains its stream until capsule destruction, including
after a consumer renames it. Scalar, vector, matrix, strided, negative-stride,
and empty-array metadata follow the CUDA interface layout.

Import accepts queue capsules and objects with `_get_capsule()` returning one,
normalizes element offsets/strides, validates the allocation's device/context,
and orders the consumer stream after the producer. Read-only allocations are
rejected because Warp aliases are writable. Context-only `syclobj` values and
filter strings are not yet supported; they cannot supply a producer queue for
ordering. Structured dtypes and byte strides not divisible by the scalar item
size cannot be exported through this numeric protocol.

The protocol selection passes all **seven** cases available on CPU and both
Intel GPUs; the CPU array selection passes all **74** cases. A separate native
queue probe verifies capsule retention and cleanup after consumer-style
renaming, with copied queues remaining usable on both GPUs.
The shared GPU metadata test is also registered on CUDA. Neither
CUDA execution nor a real dpctl/dpnp consumer was available for validation;
those libraries are not installed. No dependency was added.

```bash
cd /home/nathan/Documents/code/enabling/warp
source /home/nathan/Documents/code/enabling/mjlab_test/.venv/bin/activate
timeout --kill-after=5s 240s python -m unittest warp.tests.test_array -k array_interface -v
timeout --kill-after=5s 240s python -m unittest warp.tests.test_array -k sycl_ -v
```

### Gradient Fix: 2026-11-12

The strict upstream gradient suite now passes: **40 tests on both SYCL GPUs,
zero failures/errors/skips**, with no changes to assertions, inputs, or
tolerances. This resolves the 14 gradient failures in the baseline below.

Investigation and fix:

- `fast_math` was already false by default. The SYCL JIT already supplied
  `-ffp-model=precise` and correctly rounded division/square-root flags.
- Adding `-fimf-precision=high` did not fix the failing exact square-gradient
  assertion (`6.000000476837158` instead of `6.0`).
- Adding `-fno-math-errno` to the non-fast-math SYCL JIT path was sufficient.
  An explicit high-accuracy power flag was unnecessary and was removed after a
  controlled run passed without it, using a distinct cache fingerprint.
- This changes the compiler's errno-sensitive math policy, not the test
  tolerances or derivative formulas. Constant-power simplification is a likely
  explanation, but the exact device lowering was not verified: this compiler
  rejected LLVM-IR output in the attempted diagnostic modes.
- Explicit `fast_math=True` still selects the original `-ffast-math` path.
  The existing precise division/square-root policy is unchanged.
- The SYCL cache fingerprint already includes `build.py`, so the policy change
  invalidates affected cached binaries without clearing the kernel cache.

Before the subsequent array fixes, `test_grad` ran **40 tests and passed**. The neighboring
array, atomic, math, and tape suites ran **350 tests**, with the same remaining
**16 failures and 54 errors** as before. Array/copy-adjoint defects are not fixed
by this compiler-policy change. Geometry and texture results below remain the
pre-fix baseline, not a fresh full-suite result.

### Pre-Fix Baseline

The pre-fix core, geometry, and texture run executed **590 tests**, reporting
**42 failures, 194 errors, and 18 skips**. Failure/error totals include subtests
and results from both GPUs; they are not counts of distinct defects.

| Area | Failures | Errors | Observed problems |
| --- | ---: | ---: | --- |
| Arrays | 6 | 54 | Construction/casting from existing arrays, assign/clone adjoints, and runtime zero-step slicing. |
| Gradients | 14 | 0 | Internal/external gradients, precedence, slicing, and scalar-gradient assertions. |
| Tape | 10 | 0 | Copy-adjoint accumulation, consumption, views/offsets, out-of-scope behavior, and warnings. |
| Geometry | 0 | 16 | Tests request unsupported constructors; SYCL currently accepts SAH and median host constructors only. |
| Textures | 12 | 124 | Unsupported dimensions/formats/mipmaps, rejection diagnostics, and module compilation failures. |

The 18 skips are existing `Requires usd-core` dependency checks, not new
SYCL-specific exclusions.

Streams/events were checked separately: **30 tests, 24 passed, six skipped**.
The six skips are three documented parity gaps on both GPUs:

- Explicit-stream copies: `wp.copy(..., stream=...)` is unsupported on SYCL.
- CUDA legacy null-stream implicit ordering is unavailable on SYCL.
- External event waits between captured SYCL graphs are unsupported.

The unchanged `test_stream_event_is_complete_sycl_0` workload previously
exceeded a 60-second external timeout. It remains enabled. This is an unresolved
timeout, not a skipped test or proof that the completion API is unsupported.
The corresponding `sycl:1` completion case has not been separately validated.

Repository pre-commit checks passed for the modified test files.

### Remaining Failures and Errors

- **Array construction/casting (resolved):** `test_array_from_data` previously
  produced 52 error records; `test_casting` produced two. Both now pass on both
  GPUs, including their unchanged reshaping and dtype assertions.
- **Array behavior (resolved):** `test_assign_adjoint`, `test_clone_adjoint`,
  and `test_array_runtime_zero_step` now pass on both GPUs.
- **Gradients (resolved by the fix above):** `test_gradient_internal`, `test_gradient_external`,
  `test_gradient_precedence`, `test_gradient_slice_2d`,
  `test_gradient_slice_3d_1d`, `test_gradient_slice_3d_2d`, and
  `test_scalar_grad` previously failed on both GPUs. Some failures were strict precision
  differences, such as `6.000000476837158` versus exact `6.0`; assertions have
  not been relaxed.
- **Tape (partly resolved):** `test_tape_copy_adjoint_accumulation`,
  `test_tape_copy_adjoint_consumption`, `test_tape_copy_adjoint_views_and_offsets`,
  and `test_tape_copy_adjoint_out_of_scope` now pass on both GPUs.
  `test_tape_copy_adjoint_fallback_warning` now reaches its host/device-copy
  branch but still fails the warning assertion on both GPUs, as detailed above.
- **Geometry:** constructor errors affect `test_bvh_cubql_constructor`,
  `test_grouped_mesh_query_ray`, `test_mesh_query_point`, `test_mesh_query_ray`,
  `test_mesh_read_properties`, `test_mesh_refit`, `test_tile_mesh_query_aabb`,
  and `test_mesh_query_ray_edge`, on both GPUs.
- **Texture capabilities:** SYCL currently supports only 2D float32 RGBA data
  without mipmaps. Other dimensions, channel counts, and integer formats raise
  `NotImplementedError`. Integer-sampling rejection tests do not reach the
  expected CUDA-aligned diagnostic, producing 12 failed subtests.
- **Supported texture cases are also blocked:** `test_texture2d_4channel` and
  `test_texture2d_resolution_query` fail module compilation while parsing the
  unsupported `sample_texture1d_mipmap` kernel. Their registration does not yet
  establish working coverage of supported 2D RGBA behavior.

### Work Remaining

- [ ] Finish a supported-SYCL-API-to-upstream-test inventory. Shared registrations
  alone do not establish complete coverage.
- [x] Fix array construction/casting, assign/clone adjoints, and runtime zero-step
  rejection at their owning implementations; all 138 registered SYCL array
  cases pass with the existing assertions.
- [x] Connect SYCL copies to the shared tape bookkeeping; the existing same-device
  copy-adjoint accumulation/consumption/view/offset/out-of-scope cases pass.
- [ ] Resolve the two remaining staged host/device copy-warning failures and
  verify full CPU/SYCL cross-device adjoint semantics without weakening tests.
- [x] Resolve strict discrepancies in the registered `test_grad` suite without
  SYCL-only tolerance changes; all 40 SYCL cases still pass after the array fixes.
- [ ] Diagnose the original completion stress-test timeout without reducing its
  workload, iterations, or dtype.
- [ ] Resolve the texture compilation blocker so supported 2D RGBA tests execute
  without removing coverage of unsupported operations from the test inventory.
- [ ] Track unsupported geometry constructors and texture features as explicit
  CUDA parity gaps, separately from defects in supported behavior.
- [ ] Expand the existing vector, quaternion, spatial, and operator suites to
  SYCL. Their default selectors currently select CPU/CUDA only.
- [ ] Assess texture compiler coverage; its registrations remain CUDA-only.
- [ ] Add CUDA-aligned policy/regression coverage for `set_torch_stream_enabled()`
  in the owning interoperability module. Removing the SYCL-only suite left no
  focused tests for this policy.
- [ ] Install the missing `usd-core` dependency in a compatible test environment
  and execute the 18 currently skipped geometry cases.
- [ ] Close the three documented stream/event parity gaps before removing their
  explicit skips. Direct XPU tensor kernel arguments also remain a documented
  interoperability gap; conversion through `wp.from_torch()` is required.
- [ ] Validate on a CUDA-enabled build as well as SYCL before claiming parity.

## Reproduce the Tests

### Environment

Use the existing test virtual environment, not system Python. The commands below
assume this checkout and its editable Warp installation. Do not clear the kernel
cache; first-time compilation can take longer than the warm-cache results above.

```bash
cd /home/nathan/Documents/code/enabling/warp
source /home/nathan/Documents/code/enabling/mjlab_test/.venv/bin/activate
python -c 'import warp as wp; print(wp.__file__); print(wp.get_devices())'
```

Confirm the imported Warp is this checkout and that both SYCL GPUs are visible.
`-k sycl_` below selects generated SYCL test methods on both GPUs. A missing
SYCL device can result in no matching tests; check the reported test count.

### Core, Geometry, and Textures

This selects the same 590 cases as the baseline. Tests are still expected to
fail, but the array/gradient failures and most tape failures above are resolved;
do not expect the historical failure totals after these fixes.
The log preserves full tracebacks, subtest parameters, and actual/expected values.

```bash
timeout --kill-after=5s 180s python -m unittest \
  warp.tests.test_array \
  warp.tests.test_atomic \
  warp.tests.test_math \
  warp.tests.test_grad \
  warp.tests.test_tape \
  warp.tests.geometry.test_bvh \
  warp.tests.geometry.test_mesh \
  warp.tests.geometry.test_mesh_query_aabb \
  warp.tests.geometry.test_mesh_query_point \
  warp.tests.geometry.test_mesh_query_ray \
  warp.tests.cuda.test_texture \
  -k sycl_ -v > /tmp/warp-sycl-status.log 2>&1
result=$?
tail -n 40 /tmp/warp-sycl-status.log
printf 'Test exit status: %s\n' "$result"
```

GNU `timeout` normally returns 124 when its limit expires; a forced kill may
return 137. Record either as an incomplete run, not a pass. Exit status one from
`unittest` indicates test failures/errors. The displayed shell block ends with
`printf`, so use the captured `result`, not the block's final shell exit status.

Run one module or one exact case to investigate a failure:

```bash
timeout --kill-after=5s 60s python -m unittest warp.tests.test_grad -k sycl_ -v
timeout --kill-after=5s 60s python -m unittest \
  warp.tests.test_array.TestArray.test_assign_adjoint_sycl_0 -v
timeout --kill-after=5s 60s python -m unittest \
  warp.tests.test_tape.TestTape.test_tape_copy_adjoint_accumulation_sycl_0 -v
timeout --kill-after=5s 60s python -m unittest \
  warp.tests.cuda.test_texture.TestTexture.test_texture2d_4channel_sycl_0 -v
```

The `test_grad` command now passes all 40 SYCL cases. For a cold cache, use a
240-second timeout instead of 60 seconds; the final cold-cache validation took
about 141 seconds. To rerun the previously failing exact assertions directly:

```bash
timeout --kill-after=5s 90s python -m unittest \
  warp.tests.test_grad.TestGrad.test_gradient_internal_sycl_0 \
  warp.tests.test_grad.TestGrad.test_gradient_external_sycl_1 -v
```

Replace `_sycl_0` with `_sycl_1` to exercise the other GPU. Do not interpret
individual-case results as coverage of an entire capability.

### Arrays and Copy Adjoints

Run all registered SYCL array cases (138 cases, now passing), then the combined
array/tape selection (168 cases, two tape-warning failures remain):

```bash
timeout --kill-after=5s 240s python -m unittest warp.tests.test_array -k sycl_ -v
timeout --kill-after=5s 240s python -m unittest \
  warp.tests.test_array warp.tests.test_tape -k sycl_ -v
```

Check the shared CPU paths and isolate the remaining warning mismatch:

```bash
timeout --kill-after=5s 180s python -m unittest \
  warp.tests.test_array warp.tests.test_tape -k cpu -v
timeout --kill-after=5s 90s python -m unittest \
  warp.tests.test_tape.TestTape.test_tape_copy_adjoint_fallback_warning_sycl_0 -v
```

### Streams and Events

Run the unchanged completion workload separately so a stall does not prevent
the other stream tests from running:

```bash
timeout --kill-after=5s 60s python -m unittest \
  warp.tests.cuda.test_streams.TestStreams.test_stream_event_is_complete_sycl_0 -v
```

Repeat with `_sycl_1` for the second GPU. The following command reproduces the
30-case result by excluding only those separately run completion cases. This
selection does not modify their normal test-suite registration.

```bash
timeout --kill-after=5s 90s python - <<'PY'
import unittest

from warp.tests.cuda.test_streams import TestStreams

suite = unittest.TestSuite(
    TestStreams(name)
    for name in unittest.defaultTestLoader.getTestCaseNames(TestStreams)
    if "_sycl_" in name and not name.startswith("test_stream_event_is_complete_")
)
result = unittest.TextTestRunner(verbosity=2).run(suite)
raise SystemExit(not result.wasSuccessful())
PY
```

To run every registered SYCL stream case together, including completion tests:

```bash
timeout --kill-after=5s 180s python -m unittest \
  warp.tests.cuda.test_streams -k sycl_ -v
```

### Formatting and Repository Checks

```bash
uvx pre-commit run --files TODO.md
uvx pre-commit run --files $(git diff --name-only --diff-filter=M -- warp/tests)
```

These checks do not replace execution of the GPU tests. After formatting changes
test files, rerun the affected tests with their original assertions intact.