Fixed grouped SAH and median BVH depth metadata to include the group hierarchy.
This prevents SYCL refits from skipping deep leaves in multi-world rendering and ray queries.
The existing query-stack depth limit now also accounts for the group hierarchy.
