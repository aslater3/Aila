# Glimmer A770 local engineering screen

Working tree on 7de8cd3, DG2 16 GB, Linux, Intel compute 26.05.37020.3, Level Zero loader 1.28.2. Same Q4 export as [original benchmarks](../docs/Muse-A770.md), index SHA256 `ec041db7c84b63fa05b53110795a020adacf07eab635d8eddd9160c11b47370b`, 8192 context, one sequence, greedy, no prefix reuse. These are short screens, **not** release numbers. No thermal, migration or hardware bandwidth trace. Models were not co-resident.

## Run

Use the [Linux guide](../docs/Muse-Linux.md) with a separate `build-glimmer` build directory; run `ninja -C build-glimmer -j3 AilaMuse AilaMuseOpsTests AilaMuseMatvecTests AilaMusePPTests`. Follow the [plan](Muse-A770-Level-Zero.md) to extract the probe. Run only with exclusive GPU access and oneAPI initialised:

```sh
export ONEAPI_DEVICE_SELECTOR=level_zero:0 AILA_MUSE_REPLAY=1
python3 tmp/muse_a770_probe.py --engine build-glimmer/AilaMuse --model "$MUSE_TOKENIZER_DIR" --lengths 168 512 --repeat 1 --decode-prompt 168 --decode 8 --timeout 85
```

`AILA_MUSE_REPLAY=1` with `AILA_MUSE_XMX=1` (probe default) records the 52-layer body in one regular native list per 32-row tile. Pinned control/input staging, explicit barriers and a fence protect each reuse. Online attention streams 128 keys per chunk. Padded rows cannot enter KV. A physical 32-slot guard retains a 2048-row logical sliding mask. Final norm/head, short tails of 1–2 rows and ordinary decode remain on SYCL; GPU FP32 selection returns a single ID. `AILA_MUSE_PAIR=1` selects the alternate paired-block single-row dense projection. `AILA_MUSE_LOOKUP=1` selects 8-row prompt-lookup verification, **not** compatible with paired arithmetic. All three experiments default off. Use the unchanged build-muse binary for original reference runs.

## Measurements by build

| Synthetic input | Original XMX TTFT | Native replay TTFT | Replay effective tok/s |
|---|---:|---:|---:|
|168|1.21072 s|1.03473 s|162.36|
|512|3.52639 s|3.03401 s|168.75|
|4096|not run|41.114 s|99.63|

First two lengths used workload hash `1b7c8c95a494bb0e2caa96f864986f0ae5a970dbdb4283dd80e75a7c4dd337e6`; both output streams hashed to `b804be52f46c8903963e9e75281c88a1b4de64d1e932589828fb50420418c66e`. The 4096 run used `--lengths 4096` and the same other arguments. This misses the 4.096 s target. Reference runner `e1449cc5b0cbff1cf9d8b4e546b11cbb90fa70a0c7cdb818bb2824490ecde72e`; first replay runner `6f625cb9c18d73b95b925472401d472f3abb00944186269c8d6594dd1c61cf93`.

Paired projection build `ed35d704bbbb0bb2b433ef074ff7581212aa04e055caa67ba4f005f5bf63f349`: same four recorded prompt ID lists from original XMX final. 678 tokens / 4.19598 s = 161.58 effective prompt tok/s. 326 subsequent steps including EOS / 27.246 s = 11.97 steps/s. All four complete outputs identical to original XMX. First replay without paired loads also matched. These are not 128 useful-token generation acceptance runs.

GPU tests compare guarded attention to a separate unpadded serial cache at positions 2047, 2048, 2049, 2079 and 4159. Argmax covers ties, infinities and NaN. `AILA_MUSE_MATVEC_BENCH=1 build-glimmer/AilaMuseMatvecTests` times alternating single-row kernels using device events with three synthetic device allocations. Effective GB/s is weight bytes per elapsed time, not a DRAM counter.

Final candidate: `552101d222eb1b936f11b7e00c32e0d1013cfe7b52874d7962c30564564a536e`; all replay experiments used `MusePP.bin` SHA256 `5eec76644370dfb6096da308e78c4ac3ce3b40402e28bad6f5bd22ae57fbc26b`. Release gates, Aurex extraction and sustained profiling remain outstanding. No default promotion.
## Prompt lookup: synthetic best case, not conversational speed

With native replay, paired arithmetic disabled, compare `AILA_MUSE_LOOKUP=0` and `1`. Let `S = [1234,2345,3456,4567,5678,6789,7890,8901] * 20` in Python notation. The output cap includes the first ID. All three complete output streams matched between serial and lookup modes.

| Input | Subsequent IDs | Serial seconds | Lookup seconds | Accepted draft IDs / proposed | Zero-accept rounds |
|---|---:|---:|---:|---:|---:|
|`S`|128|12.7597|3.23585|112/112|0|
|`S + [1234,2345,3456,4567,5678,6789,1111,2222,3333,4444] + S[:3]`|24|2.36263|1.09386|16/21|0|
|`(S*13)[:2032] + [1234,2345,3456,4567,1111,2222,3333,4444] + S[:3]`|24|3.73279|1.95193|14/21|1|

The first case achieved 39.56 useful tokens/s, short of 40 even with full acceptance. The last starts at position 2043 and spans the logical sliding window. A zero-accept round occurred on that workload. No claim of general speedup, exact per-logit parity, or learned draft support.
