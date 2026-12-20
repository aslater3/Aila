# Muse Glimmer 1.5 — Intel Arc A770 short benchmarks

OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored, revision `c3dfca9ffb812d77a89ea5976565de8da79242dc`, native Q4 text runner, Linux, 16 GB Arc A770, Ryzen 7 3800X. One sequence, context 8192, greedy, low reasoning. [Per-request measurements](Muse-A770.csv) include the SHA-256 of each runner. Historical binaries are not distributed.

| Run | Effective prompt tok/s | Mean first token (s) | Decode steps/s | Max sampled VRAM (MiB) |
|---|---:|---:|---:|---:|
| original | 29.46 | 5.753 | 10.09 | 14481.2 |
| batched-profile | 38.28 | 4.428 | 10.08 | 14487.2 |
| sycl-cold | 41.71 | 4.064 | 10.06 | 14487.0 |
| sycl-prefix-profile | 103.97 | 1.630 | 10.03 | 14487.2 |
| xmx-first | 16.46 | 10.300 | 10.05 | 14780.0 |
| xmx-final | 140.56 | 1.206 | 10.06 | 14768.2 |
| xmx-short-screen | 130.23 | 1.299 | 10.19 | 14766.2 |

Compare **sycl-cold** vs **xmx-final**: identical inputs, no prefix reuse, 3.37× effective prompt throughput. First XMX regressed; splitting the reduction across subgroups and packing activations for subgroup block reads improved it. Final native module SHA-256: `6599c89d487f3098b43ef205449270538632cadc7d4a2785f6402e9b0ebd8302`. Decode remains SYCL.

Effective rate = total input tokens / total seconds through first native token, excluding load and tokenization. Decode = subsequent steps (including EOS if reached) / subsequent seconds. `busy` is Xe compute cycle utilisation in percent; VRAM sampled via DRM fdinfo, not peak allocation. Prefix-profile includes 149 reused tokens on three follow-ups, so its apparent rate is not cold throughput. Profile runs include instrumentation. Short-screen used only two output tokens and repeated Python once; do not use it to judge decode or answers.

## Repeating the workload

Follow [the build and export guide](Muse-Linux.md). Start a fresh runner per mode, setting `AILA_MUSE_COLD=1` and `AILA_MUSE_XMX=0` (SYCL) or `1` (DG2). Use the same model and `tools/muse_chat.py` tokenizer with low effort; submit each prompt independently, not as conversation history. Read native `prompt`, `first_s`, `emitted`, `subsequent_s` from stderr. Token counts may change with template date. Use 96 output tokens except C++ (192 for prefix-profile and both full XMX runs).

- **cpp**: Give a single C++ expression to test if unsigned n is odd. Only the expression.
- **python**: Write a one-line Python function square(x) returning x squared. Code only.
- **arm**: In AArch64 assembly write one instruction to add 1 to x0. Only the instruction.
- **hex**: Convert hexadecimal 0xA5 to eight binary digits. Only the digits.

The first three runs exhausted 96 tokens on C++ before a final answer. With the higher cap, final XMX matched the full SYCL prefix-profile token sequences on all four prompts and matched the cold SYCL tokens through its limit. Answers: `n & 1`, `def square(x): return x**2`, `add x0, x0, #1`, `10100101`. These are smoke tests, not a general equivalence guarantee.

Five additional uncached Python launcher probes (two output tokens each, 168 input tokens) gave first-token times of 1.28250, 1.18378, 1.18354, 1.18182 and 1.18490 seconds, or 139.76 ± 4.90 tok/s (mean ± sample SD).
