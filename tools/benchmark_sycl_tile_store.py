import json
import statistics
import sys

import numpy as np
import warp as wp

wp.init()
device = "sycl:1"


def make(n, dtype, store_full):
    @wp.kernel(module="unique", enable_backward=False)
    def kernel(a: wp.array3d[dtype], o: wp.array3d[dtype]):
        w = wp.tid()
        t = wp.tile_load(a[w], shape=(n, n), storage="shared")
        if wp.static(store_full):
            wp.tile_store(o[w], t)
        else:
            wp.tile_store(o[w], wp.tile_extract(t, 0, 0) * wp.tile_ones(shape=(1, 1), dtype=dtype))

    return kernel


results = []
with wp.ScopedDevice(device):
    for dtype, npdt in ((wp.float64, np.float64), (wp.float32, np.float32)):
        for batch in (64, 1024):
            for n in (16, 27, 32, 48, 64):
                src = np.random.default_rng(0).standard_normal((batch, n, n)).astype(npdt)
                a = wp.array(src, dtype=dtype)
                row = {"dtype": str(dtype.__name__), "batch": batch, "n": n}
                for store_full in (False, True):
                    o = wp.zeros_like(a) if store_full else wp.zeros((batch, 1, 1), dtype=dtype)
                    k = make(n, dtype, store_full)
                    for _ in range(10):
                        wp.launch_tiled(k, dim=batch, inputs=[a, o], block_dim=32)
                    wp.synchronize_device()
                    if store_full:
                        np.testing.assert_array_equal(o.numpy(), src)
                    times = []
                    for _ in range(7):
                        s, e = wp.Event(enable_timing=True), wp.Event(enable_timing=True)
                        wp.record_event(s)
                        for _ in range(100):
                            wp.launch_tiled(k, dim=batch, inputs=[a, o], block_dim=32)
                        wp.record_event(e)
                        wp.synchronize_event(e)
                        times.append(wp.get_event_elapsed_time(s, e) / 100)
                    row["store_full_ms" if store_full else "load_only_ms"] = statistics.median(times)
                results.append(row)
                print(row, flush=True)
json.dump(results, open(sys.argv[1], "w"), indent=2)
