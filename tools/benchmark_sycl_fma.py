"""Measure FP32 and FP64 multiply-add throughput and dependent-chain latency on a selected GPU."""

import argparse
import json
import statistics
from pathlib import Path

import warp as wp


def make_throughput_kernel(dtype):
    @wp.kernel(module="unique", enable_backward=False)
    def kernel(out: wp.array[dtype], iters: int, a: dtype, b: dtype):
        i = wp.tid()
        x0 = dtype(i)
        x1 = x0 + b
        x2 = x1 + b
        x3 = x2 + b
        x4 = x3 + b
        x5 = x4 + b
        x6 = x5 + b
        x7 = x6 + b
        for _ in range(iters):
            x0 = x0 * a + b
            x1 = x1 * a + b
            x2 = x2 * a + b
            x3 = x3 * a + b
            x4 = x4 * a + b
            x5 = x5 * a + b
            x6 = x6 * a + b
            x7 = x7 * a + b
        out[i] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7

    return kernel


def make_latency_kernel(dtype):
    @wp.kernel(module="unique", enable_backward=False)
    def kernel(out: wp.array[dtype], iters: int, a: dtype, b: dtype):
        i = wp.tid()
        x = dtype(i)
        for _ in range(iters):
            x = x * a + b
        out[i] = x

    return kernel


def time_launch(kernel, dim, inputs, block_dim, samples):
    times = []
    for _ in range(samples):
        start = wp.Event(enable_timing=True)
        end = wp.Event(enable_timing=True)
        wp.record_event(start)
        wp.launch(kernel, dim=dim, inputs=inputs, block_dim=block_dim)
        wp.record_event(end)
        wp.synchronize_event(end)
        times.append(wp.get_event_elapsed_time(start, end))
    return statistics.median(times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="sycl:0")
    parser.add_argument("--threads", type=int, default=1 << 20)
    parser.add_argument("--iters", type=int, default=2000)
    parser.add_argument("--latency-iters", type=int, default=20000)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    wp.init()
    report = {"device": args.device, "device_name": wp.get_device(args.device).name, "results": []}
    with wp.ScopedDevice(args.device):
        for name, dtype in (("float32", wp.float32), ("float64", wp.float64)):
            out = wp.empty(args.threads, dtype=dtype)
            a, b = dtype(1.0000001), dtype(1e-7)

            kernel = make_throughput_kernel(dtype)
            inputs = [out, args.iters, a, b]
            wp.launch(kernel, dim=args.threads, inputs=inputs, block_dim=256)
            wp.synchronize_device()
            ms = time_launch(kernel, args.threads, inputs, 256, args.samples)
            # One multiply plus one add per accumulator per iteration, 8 accumulators.
            gflops = args.threads * args.iters * 8 * 2 / (ms * 1e-3) / 1e9

            kernel = make_latency_kernel(dtype)
            lat_out = wp.empty(32, dtype=dtype)
            inputs = [lat_out, args.latency_iters, a, b]
            wp.launch(kernel, dim=32, inputs=inputs, block_dim=32)
            wp.synchronize_device()
            lat_ms = time_launch(kernel, 32, inputs, 32, args.samples)
            ns_per_step = lat_ms * 1e6 / args.latency_iters

            row = {
                "dtype": name,
                "throughput_ms": ms,
                "mul_add_gflops": gflops,
                "latency_ms": lat_ms,
                "dependent_mul_add_ns": ns_per_step,
            }
            report["results"].append(row)
            print(f"{name}: {gflops:.0f} GFLOP/s (mul+add), dependent mul+add {ns_per_step:.2f} ns", flush=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
