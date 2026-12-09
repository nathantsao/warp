"""Benchmark FP32 or FP64 tile Cholesky and solves on a selected GPU.

--operation factorization: times tile_cholesky_inplace (optionally with solve) and can compare against a oneMKL adapter.
--operation solves: times solve-only kernels on precomputed factors (lower_solve, cholesky_solve; load_store with --vector-rhs).
"""

import argparse
import ctypes
import json
import statistics
from pathlib import Path

import numpy as np

import warp as wp


def make_kernel(size, solve, dtype=wp.float32):
    @wp.kernel(module="unique", enable_backward=False)
    def kernel(
        matrices: wp.array3d[dtype],
        factors: wp.array3d[dtype],
        rhs: wp.array2d[dtype],
        solutions: wp.array2d[dtype],
    ):
        world = wp.tid()
        matrix = wp.tile_load(matrices[world], shape=(size, size), storage="shared")
        wp.tile_cholesky_inplace(matrix, fill_mode="upper")
        wp.tile_store(factors[world], matrix)
        if wp.static(solve):
            vector = wp.tile_load(rhs[world], shape=size, storage="shared")
            solution = wp.tile_cholesky_solve(matrix, vector, fill_mode="upper")
            wp.tile_store(solutions[world], solution)

    return kernel


def make_solve_kernel(size, cholesky, dtype=wp.float64):
    @wp.kernel(module="unique", enable_backward=False)
    def kernel(
        factors: wp.array3d[dtype],
        rhs: wp.array3d[dtype],
        solutions: wp.array3d[dtype],
    ):
        world = wp.tid()
        factor = wp.tile_load(factors[world], shape=(size, size), storage="shared")
        vectors = wp.tile_load(rhs[world], shape=(size, 8), storage="shared")
        if wp.static(cholesky):
            solution = wp.tile_cholesky_solve(factor, vectors)
        else:
            solution = wp.tile_lower_solve(factor, vectors)
        wp.tile_store(solutions[world], solution)

    return kernel


def make_vector_solve_kernel(size, cholesky, dtype=wp.float64):
    @wp.kernel(module="unique", enable_backward=False)
    def kernel(
        factors: wp.array3d[dtype],
        rhs: wp.array2d[dtype],
        solutions: wp.array2d[dtype],
    ):
        world = wp.tid()
        factor = wp.tile_load(factors[world], shape=(size, size), storage="shared")
        vector = wp.tile_load(rhs[world], shape=size, storage="shared")
        if wp.static(cholesky is None):
            # Load/store control: same traffic as a solve, no substitution work.
            solution = vector * wp.tile_extract(factor, 0, 0)
        elif wp.static(cholesky):
            solution = wp.tile_cholesky_solve(factor, vector)
        else:
            solution = wp.tile_lower_solve(factor, vector)
        wp.tile_store(solutions[world], solution)

    return kernel


def measure_launches(kernel, inputs, args, block_dim):
    samples = []
    for _ in range(args.samples):
        start = wp.Event(enable_timing=True)
        end = wp.Event(enable_timing=True)
        wp.record_event(start)
        for _ in range(args.repeats):
            wp.launch_tiled(kernel, dim=args.batch, inputs=inputs, block_dim=block_dim)
        wp.record_event(end)
        wp.synchronize_event(end)
        samples.append(wp.get_event_elapsed_time(start, end) / args.repeats)
    return samples


def benchmark_solves(args):
    wp.init()
    rng = np.random.default_rng(42)
    numpy_dtype = np.float32 if args.dtype == "float32" else np.float64
    warp_dtype = wp.float32 if args.dtype == "float32" else wp.float64
    rtol, atol = (2e-5, 2e-6) if args.dtype == "float32" else (1e-10, 1e-12)
    report = {
        "label": args.label,
        "device": args.device,
        "device_name": wp.get_device(args.device).name,
        "dtype": args.dtype,
        "batch": args.batch,
        "rhs_columns": "vector" if args.vector_rhs else 8,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "samples": args.samples,
        "complete": False,
        "timing": "GPU event interval per solve-only launch, including inter-launch submission gaps",
        "results": [],
    }
    with wp.ScopedDevice(args.device):
        for size in args.sizes:
            base = rng.standard_normal((args.batch, size, size))
            matrices = base @ np.swapaxes(base, 1, 2) + size * np.eye(size)
            factors = np.linalg.cholesky(matrices).astype(numpy_dtype)
            rhs_shape = (args.batch, size) if args.vector_rhs else (args.batch, size, 8)
            rhs = rng.standard_normal(rhs_shape).astype(numpy_dtype)
            rhs_ref = rhs.astype(np.float64)[..., None] if args.vector_rhs else rhs.astype(np.float64)
            forward_ref = np.linalg.solve(factors.astype(np.float64), rhs_ref)
            cholesky_ref = np.linalg.solve(np.swapaxes(factors.astype(np.float64), 1, 2), forward_ref)
            if args.vector_rhs:
                forward_ref, cholesky_ref = forward_ref[..., 0], cholesky_ref[..., 0]
            inputs = [
                wp.array(factors, dtype=warp_dtype),
                wp.array(rhs, dtype=warp_dtype),
                wp.empty(rhs.shape, dtype=warp_dtype),
            ]
            for block_dim in args.block_dims:
                for cholesky in (None, False, True) if args.vector_rhs else (False, True):
                    make = make_vector_solve_kernel if args.vector_rhs else make_solve_kernel
                    kernel = make(size, cholesky, warp_dtype)
                    wp.set_module_options({"enable_mathdx_solver": False}, module=kernel.module)
                    for _ in range(args.warmup):
                        wp.launch_tiled(kernel, dim=args.batch, inputs=inputs, block_dim=block_dim)
                    wp.synchronize_device()
                    if cholesky is None:
                        reference = rhs.astype(np.float64) * factors[:, 0, :1].astype(np.float64)
                    else:
                        reference = cholesky_ref if cholesky else forward_ref
                    np.testing.assert_allclose(inputs[2].numpy(), reference, rtol=rtol, atol=atol)
                    samples = measure_launches(kernel, inputs, args, block_dim)
                    row = {
                        "operation": "load_store" if cholesky is None else "cholesky_solve" if cholesky else "lower_solve",
                        "size": size,
                        "block_dim": block_dim,
                        "median_ms": statistics.median(samples),
                        "samples_ms": samples,
                    }
                    report["results"].append(row)
                    args.output.write_text(json.dumps(report, indent=2) + "\n")
                    print(f"{row['operation']} n={size} block={block_dim}: {row['median_ms']:.4f} ms", flush=True)
    report["complete"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n")


def benchmark_onemkl(args, matrices, rhs, factors_ref, solutions_ref):
    library = ctypes.CDLL(str(args.onemkl_library.resolve()))
    run = library.benchmark_onemkl_cholesky
    float_array = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    double_array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    run.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        float_array,
        float_array,
        float_array,
        float_array,
        double_array,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    run.restype = ctypes.c_int
    device = wp.get_device(args.device)
    if not device.is_sycl:
        raise ValueError("The oneMKL comparison requires an explicit SYCL device")
    size = matrices.shape[1]
    results = []
    for solve in (False, True):
        factors = np.empty_like(matrices)
        solutions = np.empty_like(rhs)
        samples = np.empty(args.samples, dtype=np.float64)
        error = ctypes.create_string_buffer(8192)
        status = run(
            size,
            args.batch,
            device.ordinal,
            int(solve),
            args.warmup,
            args.repeats,
            args.samples,
            matrices,
            rhs,
            factors,
            solutions,
            samples,
            error,
            len(error),
        )
        if status:
            raise RuntimeError(f"oneMKL benchmark failed: {error.value.decode()}")
        np.testing.assert_allclose(np.triu(np.swapaxes(factors, 1, 2)), factors_ref, rtol=2e-5, atol=2e-6)
        if solve:
            np.testing.assert_allclose(solutions, solutions_ref, rtol=2e-5, atol=2e-6)
        if not np.all(np.isfinite(samples) & (samples > 0)):
            raise RuntimeError("Invalid oneMKL event timing")
        row = {
            "backend": "onemkl",
            "size": size,
            "block_dim": None,
            "solve": solve,
            "median_ms": statistics.median(samples),
            "samples_ms": samples.tolist(),
            "includes": "Device input reset copies, potrf_batch, and optionally potrs_batch",
        }
        results.append(row)
        print(f"oneMKL n={size} solve={solve}: {row['median_ms']:.4f} ms", flush=True)
    return results


def benchmark(args):
    wp.init()
    results = []
    rng = np.random.default_rng(42)
    numpy_dtype = np.float32 if args.dtype == "float32" else np.float64
    warp_dtype = wp.float32 if args.dtype == "float32" else wp.float64
    rtol, atol = (2e-5, 2e-6) if args.dtype == "float32" else (1e-10, 1e-12)
    with wp.ScopedDevice(args.device):
        for size in args.sizes:
            base = rng.standard_normal((args.batch, size, size)).astype(numpy_dtype)
            matrices = base @ np.swapaxes(base, 1, 2) + numpy_dtype(size) * np.eye(size, dtype=numpy_dtype)
            rhs = rng.standard_normal((args.batch, size)).astype(numpy_dtype)
            factors_ref = np.swapaxes(np.linalg.cholesky(matrices.astype(np.float64)), 1, 2)
            solutions_ref = np.linalg.solve(matrices.astype(np.float64), rhs[..., None])[..., 0]
            if args.onemkl_library:
                results.extend(benchmark_onemkl(args, matrices, rhs, factors_ref, solutions_ref))
            inputs = [
                wp.array(matrices, dtype=warp_dtype),
                wp.empty(matrices.shape, dtype=warp_dtype),
                wp.array(rhs, dtype=warp_dtype),
                wp.empty(rhs.shape, dtype=warp_dtype),
            ]
            for block_dim in args.block_dims:
                for solve in (False, True):
                    kernel = make_kernel(size, solve, warp_dtype)
                    wp.set_module_options({"enable_mathdx_solver": False}, module=kernel.module)
                    for _ in range(args.warmup):
                        wp.launch_tiled(kernel, dim=args.batch, inputs=inputs, block_dim=block_dim)
                    wp.synchronize_device()
                    np.testing.assert_allclose(inputs[1].numpy(), factors_ref, rtol=rtol, atol=atol)
                    if solve:
                        np.testing.assert_allclose(inputs[3].numpy(), solutions_ref, rtol=rtol, atol=atol)
                    samples = measure_launches(kernel, inputs, args, block_dim)
                    row = {
                        "backend": "warp",
                        "size": size,
                        "block_dim": block_dim,
                        "solve": solve,
                        "median_ms": statistics.median(samples),
                        "samples_ms": samples,
                    }
                    results.append(row)
                    print(f"n={size} block={block_dim} solve={solve}: {row['median_ms']:.4f} ms", flush=True)
                    partial_report = {
                        "label": args.label,
                        "device": args.device,
                        "dtype": args.dtype,
                        "batch": args.batch,
                        "complete": False,
                        "results": results,
                    }
                    args.output.write_text(json.dumps(partial_report, indent=2) + "\n")
    report = {
        "label": args.label,
        "device": args.device,
        "device_name": wp.get_device(args.device).name,
        "dtype": args.dtype,
        "batch": args.batch,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "samples": args.samples,
        "complete": True,
        "timing": "GPU event interval per launch, including inter-launch submission gaps",
        "results": results,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="sycl:0")
    parser.add_argument("--operation", choices=("factorization", "solves"), default="factorization")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--sizes", nargs="+", type=int, default=[8, 16, 27, 32, 64])
    parser.add_argument("--block-dims", nargs="+", type=int, default=[32, 64, 128])
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--vector-rhs", action="store_true", help="Solves only: use a vector RHS instead of 8 columns")
    parser.add_argument("--label", default="current")
    parser.add_argument("--onemkl-library", type=Path, help="Optional compiled benchmark_onemkl_cholesky.cpp adapter")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.onemkl_library and args.operation == "solves":
        parser.error("The optional oneMKL adapter does not support solve-only measurements")
    if args.onemkl_library and args.dtype != "float32":
        parser.error("The optional oneMKL adapter supports FP32 only")
    if any(
        value <= 0 for value in [*args.sizes, *args.block_dims, args.batch, args.warmup, args.repeats, args.samples]
    ):
        parser.error("Matrix/launch sizes and measurement counts must be positive")
    if args.operation == "solves":
        benchmark_solves(args)
    else:
        benchmark(args)


if __name__ == "__main__":
    main()
