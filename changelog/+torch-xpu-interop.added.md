Add zero-copy PyTorch XPU/SYCL array, stream, and oneAPI DLPack interoperability with native device/context matching, runtime ABI validation, retained owners, and shared-queue graph replay. Require explicit consumer queues for SYCL DLPack exports and retain canonical queue copies until allocation retirement; use `warp.to_torch()` for automatic queue selection. Support ordinary timing on imported queues through SYCL profiling tags, subject to device/queue capabilities.

Extend the existing CUDA Torch interoperability tests to SYCL for multi-GPU
conversion and streams, non-default-stream autograd, graph capture/replay, and
scalar/compound bfloat16. Preserve workloads and assertions. Torch-owned external
and unregistered radix-sort graph capture remain enabled as failing parity tests;
this does not add support for those capture paths.
