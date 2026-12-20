# Glimmer 1.5 native striped graph — A770 engineering screen

Local working tree based on `7de8cd3d24a2ca1476f453dfcaa1a31e7e63cf32`. [Setup](../docs/Muse-Linux.md) · [prior replay results](A770-replay-results.md). Not a release or a Qwen configuration change. Linux, Arc A770 16 GB, Intel compute 26.05.37020.3, Level Zero loader 1.28.2. Original OpenUncensored Q4 export, context 8192, greedy, single sequence. Model load and tokenization excluded. Index SHA-256 `ec041db7c84b63fa05b53110795a020adacf07eab635d8eddd9160c11b47370b`.

- Runner: `07611c6b1e5c1cfe1d37dd8847f34992a057589fcceba550245fd381bb36fcc0`
- Native module: `5880c5218e9f0fc30033bf3112bc98c46e01475f19a1c8c6e537644ef0a7301f`
- `AILA_MUSE_XMX=1 AILA_MUSE_REPLAY=1 AILA_MUSE_NATIVE=1 AILA_MUSE_PAIR=0 AILA_MUSE_TILE=64 AILA_MUSE_SPLIT=4 AILA_MUSE_COLD=1`. No timing trace except in the diagnostic run. `AILA_MUSE_ABI=1` prints one-time kernel properties on graph construction.

## What changed

The host stripes each eight output channels together during upload. The device holds one representation of the weights. Adjacent workgroups over 32-row strips reuse the same weight region; 64 and 128 are effective scheduling tiles, not single 128-row DPAS instructions. Four query heads share each K/V read during prefill. Verification and serial decode use FP32 vector loads with a common accumulation order. One submission executes the 52-layer body and, when requested, the final norm, head and two-pass FP32 selection. The CPU still reads embeddings and chooses proposals. The sliding ring guard equals the maximum configured prompt tile.

## Short measurements

The appendix probe with `--lengths 168 512 --repeat 5 --decode-prompt 168 --decode 8` was run with prefix reuse disabled. Five observations per row, alternating prompt order. Rates use real tokens divided by median time. No independent conversations batched together.

| Phase | Min / median / max seconds | Rate |
|---|---|---:|
| 168 prompt | 0.657109 / 0.658659 / 0.660470 | 255.06 tok/s |
| 512 prompt | 1.827970 / 1.830000 / 1.861050 | 279.78 tok/s |
| 8 serial steps, after first ID | 0.521721 / 0.522116 / 0.522557 | 15.32 steps/s |

Four previously recorded coding and conversion prompts (170/168/172/168 input IDs) generated the same complete ID sequences as the original DG2 XMX build. Effective prompt rate 252.57 tok/s. 326 subsequent steps including EOS at 15.01 steps/s. The final candidate also completed 1/2/3, 7/8/9, 31/32/33, 63/64/65, 127/128/129 input-length smoke tests. These are not general quality or perplexity results.

## Diagnostic run only

`AILA_MUSE_TRACE=1`, one 168/512 probe. GPU global timestamps with barriers, timer frequency and valid-bit masking. Means in milliseconds for 12 full prefill tiles and 9 single rows. The final head runs only when needed. Submit-to-fence is an overlapping host interval; do not add to the GPU time. The copy column excludes CPU embedding preparation.

| Rows | Copy | Input norm + QKVG | Attention | Output + residual | MLP | Head | GPU total | Submit to fence |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.106 | 25.755 | 13.162 | 16.574 | 167.601 | 0.226 | 223.424 | 223.548 |
| 1 | 0.008 | 7.569 | 5.353 | 5.645 | 43.785 | 2.501 | 64.861 | 64.945 |

## Draft capacity and limits

The public `meta-models/Muse-Glimmer-1.5-30B-GGUF` assistant `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` is not loaded. A partial range read of the GGUF v3 directory reports 81 tensors, five blocks, width 16 and taps 2/14/26/38/50. Tensor payload occupies 1,870,902,272 bytes (1784.23 MiB including alignment). Sampled available 15418 MiB minus 14484 MiB target estimate and 384 MiB reserve leaves 550 MiB, before assistant KV and scratch. Not a fit for the selected all-resident export. No alternate quantization, learned draft, or silent host fallback was used.

This is an opt-in model-specific experiment. Aurex upstream extraction, full quality evaluation, clock/migration trace and full repeated 4K and 128-token acceptance suite remain outstanding. The 1,000/40 performance goals are not met.
## Full-size screen and verification

[Raw timings](Native-graph-results.csv) include warmup requests. `five` is the five-repeat probe, `real` the four recorded prompts then input-length smoke tests, `lookupfinal` the four repetition tests followed by the fresh 4K probe, `lookupsmall` the 17-ID smoke. Counts are emitted IDs, not additional steps. The 4K input took 19.5132 s (209.91 tok/s, first ID 198) with the eight-row verifier enabled but no proposals. One observation only. The previous replay took 41.114 s. Neither reaches 4.096 s.

The repeated input S and the partial and wrap cases are defined in the prior report. The third case was `S + [1234,2345,3456,4567,1111,2222,3333,4444] + S[:3]`. All four complete output sequences matched the serial comparison run (`a240890727589fc78c7e51f9d1c839f871df47eec834304fb33404cb7b3a039b`, native module `2a89ddb4e879d7bf784fe919d399e8fe954096ee344cd190e70f97924d0cbcf2` before vectorizing the activation reads).

| Eight-row workload | Accepted / proposed | Additional useful IDs | Seconds | Useful tok/s |
|---|---:|---:|---:|---:|
| Repetition |112/112|128|3.24623|39.43|
| Partial |16/21|24|0.936947|25.62|
| Rejection |14/21|24|1.06542|22.53|
| Crossing window |14/21|24|1.64847|14.56|

Widths 2, 4 and 16 also matched the initial 17 serial IDs on S. They were not timed as acceptance workloads. The full-acceptance case still missed the 3.2 s threshold. Do not extrapolate from repetition to ordinary code or chat.
