# Glimmer performance work on Intel Arc A770

Start with the **[next A770 kernel experiment](A770-kernel-plan.md)**. It includes a reproducible 4K timing breakdown, the W4A8 arithmetic and a test for speculative rejection across a physical cache wrap.

The [native graph results](Native-graph-results.md) cover the implementation at [dc39b97](https://github.com/aslater3/Aila/commit/dc39b979f27cd662e54b49f4cccde61368b4d18c). The [original plan](Muse-A770-Level-Zero.md) contains the bandwidth calculations and the [probe](Muse-A770-Level-Zero.md#appendix-benchmark-probe). The single-request goals remain 40 useful generated tokens/s and 1,000 fresh prompt tokens/s.

## What carries over to Qwen4?

Use the [Qwen4Exp reference](../docs/Qwen4Exp_A770.md) for architecture and performance numbers. The comparison below reflects the native graph at `dc39b97`.

| Area | Recommended action |
|---|---|
| Level Zero replay | Glimmer now replays the body and optional head in one submission. Compare Qwen4's [resident control buffers and pinned staging](../src/models/Qwen4ExpL0Decode.cpp#L389-L420). Retain Qwen4's expert routing and CPU completion events. |
| Output head | Glimmer now selects on the GPU. Preserve its FP32 tie-breaking and non-finite handling when comparing with [Qwen4's implementation](../src/models/Qwen4ExpL0Decode.cpp#L1014-L1025). |
| Weight layout and XMX | Share measurement techniques. Benchmark dense affine Q4 and routed NF4 separately. The storage formats and active weights differ. |
| Speculation | Qwen4 already supports MTP and DFlash2. Reuse test cases for acceptance, rejection and rollback. Keep draft weights and cache logic specific to each model. |
| Sliding attention | Glimmer now guards the 2,048-token logical window with extra physical slots. Check Qwen4's own QSA and GDN traces before proposing any similar change. |

## First Qwen4 experiment

Run one request at a time on the same warmed runner with a fixed context and prompt set. Compare elapsed time with profiling disabled against a separate diagnostic run with `AILA_Q4E_WORK_SUMMARY=1`. See the [variable registry](../docs/Environment_Variables.md). Some [profiling flags disable Level Zero replay](../src/models/Qwen4ExpL0Decode.cpp#L1055-L1073), including `AILA_PROFILE_Q4E_DECODE`. Check which path ran before comparing results.

Read the [AdaptiveWork log fields](../src/models/Qwen4ExpL0Decode.cpp#L1756-L1778) together. CPU worker time and GPU execution can overlap.

- Compare `hits`, `misses`, `staged` and `h2d_mb` against `bank_wait_ms` and `cpu_join_ms`. Check device idle time in a trace before blaming host transfers.
- The [queue-wide wait](../src/models/Qwen4ExpL0Decode.cpp#L1594-L1613) is conditional on the staging fallback. If it occurs frequently and delays the next layer, test per-buffer completion events. Prevent buffer reuse until its last GPU consumer completes. Check both single-row decode and batched verification.
- If staging is rare, profile expert execution and router waits before modifying cache policy. Compare serial, MTP and DFlash2 using useful output tokens per second and peak memory. Report the CPU and host memory with each result.

No runtime defaults or kernels change in this documentation update.
