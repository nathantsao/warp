Fix exact power-gradient regressions in SYCL kernels with `fast_math=False` by
disabling math errno handling during JIT compilation. Preserve precise
division/square-root settings and the explicit fast-math opt-in.