Fix construction, casting, and reshaping from SYCL arrays through the standard
`__sycl_usm_array_interface__`, reusing CUDA's descriptor validation. Export
queue capsules with stream lifetime retention; import queue-bearing providers
with element-stride/offset normalization, device/context checks, and producer
ordering. Context-only providers are not supported. Record SYCL copy adjoints
through the shared tape bookkeeping and
preserve gradient tracking through host/device staging buffers. Reject runtime
zero-step array slices using a SYCL device assertion instead of continuing
after printing a diagnostic.