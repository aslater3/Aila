# Qwen4 35B A3B on Arc A770: GPU candidate findings

**Decision: keep both switches off.** The isolated kernels passed bitwise checks, but neither candidate logged a dispatch during the server screen. No full-model speedup or output equivalence is established. CPU affinity and production settings are unchanged.

[Final benchmark medians and percentiles](Qwen4-35B-kernels.csv) · Aila base `8e54b30`, Linux, Level Zero driver `1.14.37020`, NF4 target, INT8 KV, 262144 configured context, DFlash2 enabled. These are short engineering screens, not sustained benchmarks.

Local experiments; keep defaults unchanged until a full-model paired test passes. The loaded 35B NF4 configuration uses H=2048, I=512, top-8, 16 linear key heads and 32 linear value heads. Do not use the larger default expert fixture for speed claims. The benchmark CMake switch only changes the benchmark, not the worker.

```bash
source /opt/intel/oneapi/setvars.sh --force >/dev/null
export ONEAPI_DEVICE_SELECTOR=level_zero:0
cmake -S . -B build-dg2 -DAILA_BENCH_QWEN4_35B=ON
ninja -C build-dg2 -j3 AilaWorker AilaQwen4ExpGdnBench AilaQwen4ExpDecodeMoeBench
build-dg2/AilaQwen4ExpGdnBench --vh 32 --rows 512,1024 --r 32 --samples 7 --warm 2
for mode in 0 1; do
  AILA_Q4E_UNIFORM_DOWN=$mode build-dg2/AilaQwen4ExpDecodeMoeBench --experts 8 --rows 1,2,4 --iters 32 --rounds 5 --chain 0 --fp32 0
done
```

* `AILA_Q4E_GDN_SLM32=1` selects the shared-memory recurrence only on eligible fallback calls. Baseline→candidate 10.341→8.431 ms (512), 20.311→16.739 ms (1024). State, history and output bitwise equal. The benchmark directly invokes the kernel; normal chunked XMX prefill has priority. Do not disable chunking to force this path. No end-to-end gate passed.
* `AILA_Q4E_UNIFORM_DOWN=1`: compare `dn-host-fixed` across processes, not the unrelated division-based GO gate. 79.9→78.9, 80.1→78.7, 80.3→79.1 µs. Compared rank buffers against device reference; all guarded shapes passed. The effect is too small for promotion. Device-descriptor, resident and Q8 dispatch remain unchanged.
* Direct arena staging and contiguous DMA merging already exist. No new memory ownership or speculative cache changes.

Before rollout compare warmed control/candidate individually on a dedicated idle service. Check true runtime dispatch, contention, output IDs, prefix reuse, retrieval, rejection/rollback and wall time. Do not attribute full-model parity or a speedup to these isolated checks. Keep four pinned threads and unset both opt-ins for the control. Candidate binaries are development builds, not release artifacts.

## Four-thread integration check

Both the temporary worker and restored production worker showed separate masks 2, 3, 4, 5 for the expert threads and 0,1,6,7 for three non-worker threads. The revised build retained the production CPU implementation. No thread-count override was installed.

Final isolated recheck: GDN 512 rows 10.237 → 8.442 ms; 1024 rows 20.301 → 16.804 ms. Both bitwise. The host fixed down medians were 79.8 → 78.7, 79.9 → 78.5 and 79.8 → 78.8 microseconds. The opt-in selection marker appeared for the uniform benchmark only.

A temporary localhost server with the candidate worker and both flags verified in the worker environment returned Paris and both exact ticket strings from uncached 512- and 1024-token prompts. C++ and ARM64 generated 128 tokens each. A repeated ARM request reused 45 of 46 prompt tokens but had a different text hash. The server logged chunked GDN (first call 16 rows); neither opt-in kernel logged selection. This is evidence of worker compatibility, not end-to-end improvement or quality parity. Keep the defaults. Profile the active chunked GDN and resident/Level Zero expert paths rather than bypassing them.

### Candidate server observations

| Request | Input | Reused | Generated | Server TTFT (ms) | Decode (tok/s) | Text SHA-256 prefix |
|---|---:|---:|---:|---:|---:|---|
| warm | 32 | 0 | 1 | 297.9 | 2.79 | `5dd272b4f316b776` |
| 512 | 512 | 0 | 7 | 1071.6 | 38.38 | `904921ff3dceef45` |
| 1024 | 1024 | 0 | 6 | 1021.4 | 79.36 | `99729c665dd2d3cb` |
| cpp | 54 | 0 | 128 | 333.7 | 87.3 | `4d7dca4a1ebd0766` |
| arm | 46 | 0 | 128 | 305.7 | 100.77 | `dd5f2530ba293382` |
| repeat | 46 | 45 | 128 | 19.1 | 107.57 | `adf8310594cf7a6c` |

Calibration requests excluded. The three coding responses hit the token cap; hashes identify text, not token-ID parity. This was one candidate run, not an A/B comparison. The first chunk marker is not a per-request trace. The isolated MoE benchmark's final fixed-scale GO label compares a different baseline and is not a release decision for uniform loads.

### Next checks

1. Count actual GDN chunk sizes and recurrent fallback calls per request. Compare against the active chunked path, not only the recurrent reference.
2. Record whether each expert batch uses host descriptors, resident Q8, Aurex or Level Zero replay before changing a kernel. Preserve the existing four-thread affinity and direct staging.
3. Establish repeatability on the unchanged worker before measuring candidate token drift. Reject any optimisation that changes the required arithmetic or cache semantics.
