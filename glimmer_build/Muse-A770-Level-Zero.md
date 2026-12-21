# Muse Glimmer 1.5 on Arc A770 16 GB
## Engineering plan for 40 generated and 1,000 prompt tokens per second

> This is the original plan for 20bee94. For the implemented native graph, see the [measurements](Native-graph-results.md) and [next kernel experiment](A770-kernel-plan.md). The appendix probe remains usable.

**Scope** — Single interactive sequence, DG2, 32 GB host RAM, Linux. Reviewed [aslater3/Aila, 20bee94](https://github.com/aslater3/Aila/tree/20bee9422ab2277b1b37c4cc8d3dfb8a90cb5c2a) on 20 December 2026. All figures are from the linked commits, published specifications or calculations. No A770 was available for fresh measurements. Proposed files and changes below are design suggestions.

**Decision** — Keep the existing SYCL path as the reference. Use direct Level Zero to replay complete computation with a small number of submissions. Prioritise rewriting the weight kernels and sliding attention. Plan on multi-token verification for 40 useful tokens/s. A second GPU, extra system RAM and a runtime switch are unnecessary for the first experiments.

### 1. Establish comparable numbers

[Published results](https://github.com/aslater3/Aila/blob/20bee9422ab2277b1b37c4cc8d3dfb8a90cb5c2a/docs/Muse-A770.md) and [per-request data](https://github.com/aslater3/Aila/blob/20bee9422ab2277b1b37c4cc8d3dfb8a90cb5c2a/docs/Muse-A770.csv) use a custom affine Q4 export of OpenUncensored revision c3dfca9, 8,192 context, one sequence and greedy selection. Four 168–172 token prompts deliver 140.56 effective prompt tokens/s and 10.06 decode steps/s. The XMX run improved prefill by 3.37× over cold SYCL. The total sampled GPU busy figure around 99.5% spans the workload. It cannot identify DRAM bandwidth or the fraction of XMX capacity used.

Define two separate acceptance tests.

- **Prefill** — 4,096 fresh input tokens to the first generated ID in at most 4.096 seconds, excluding model load and tokenisation. Time 168 and 512 separately. A 168-token prompt needs 168 ms to meet the same rate. The current loop pads 168 to 192. Count only real input tokens.
- **Generation** — For a single request, 128 additional useful, non-EOS output tokens in at most 3.2 seconds after the first. Count all draft, verification, rejection and sampling time. Report serial steps/s and useful tokens/s separately. A batch of independent chats does not meet this latency target. The native timing includes an EOS step for early stops. Use a long-answer workload that reaches the cap for acceptance.

For the final comparison collect at least five repeats per prompt, median and range, separately for real coding, chat and repetitive editing. Record the code revision, model export, runner and native module hashes, GPU, clocks, driver, context, peak residency and any migration. Keep the model warm and the prefix cache cold. Never time profiling builds as final results.

### 2. Reproduce and isolate the slowdown

Use the existing [build instructions](https://github.com/aslater3/Aila/blob/20bee9422ab2277b1b37c4cc8d3dfb8a90cb5c2a/docs/Muse-Linux.md). Copy the [Python probe in the appendix](#appendix-benchmark-probe) into the gitignored `tmp/` directory. The first two commands below extract it automatically. With oneAPI initialised, a release build and the native Q4 directory already exported, run the following from the repository root. Change the device selector if the A770 has another ordinal.

```bash
mkdir -p tmp
sed -n '/^```python$/,/^```$/p' glimmer_build/Muse-A770-Level-Zero.md | sed '1d;$d' > tmp/muse_a770_probe.py
export ONEAPI_DEVICE_SELECTOR=level_zero:0
export MUSE_TOKENIZER_DIR=/path/to/Muse/q4
python3 tmp/muse_a770_probe.py --model "$MUSE_TOKENIZER_DIR" 2>tmp/native.log
python3 tmp/muse_a770_probe.py --model "$MUSE_TOKENIZER_DIR" \
  --lengths 512 1536 2048 2560 4096 --repeat 5 --ids-file ids.txt
```

The first Python command uses deterministic synthetic IDs. The second requires a whitespace-separated list of at least 4,096 real Muse token IDs with no leading length or output budget. Omit that option for synthetic testing. The probe reuses one runner, sets AILA_MUSE_COLD=1, defaults to XMX, removes internal profiling, excludes its warm-up and uses native first_s and subsequent_s. It hashes the complete workload and stdout so identical runs can be compared. An output hash match is only a smoke test. The before/after ratio compares paired TTFT differences on equal intervals around 2,048. This includes attention growth and noise. It is not a pure kernel timer. Try --lengths 2016 2048 2080 for one tile on each side and increase repeats if noisy.

For a separate short diagnostic trace install [Intel unitrace](https://github.com/intel/pti-gpu/blob/master/tools/unitrace/README.md). Use a new output directory per trace. The command below invokes the native runner directly so timing output cannot corrupt the Python frontend protocol.

```bash
export AILA_MUSE_XMX=1 AILA_MUSE_COLD=1
unset AILA_MUSE_PROFILE
python3 tmp/muse_a770_probe.py --emit --lengths 32 64 --repeat 1 \
  --decode-prompt 32 --decode 8 > tmp/muse-input.txt
unitrace --host-timing --device-timing --kernel-submission \
  --chrome-call-logging --chrome-kernel-logging \
  ./build-muse/AilaMuse "$MUSE_TOKENIZER_DIR" 8192 < tmp/muse-input.txt
```

Inspect after the model load. Check that replays are visible on the installed driver and tracer. If tracing alters replay or misses kernels, use diagnostic lists with Level Zero timestamp events per phase, query timestamps after completion and reset events only after consuming the results. Use device timestamp resolution and valid bits. Distinguish host wait duration from intervals with an idle device. A blocked CPU may be waiting for useful GPU work. If the GPU timeline has only 5% removable gaps, eliminating those alone gives at most 1/0.95 = 1.053× speedup. The layer-24 profiler in [MuseMain.cpp](https://github.com/aslater3/Aila/blob/20bee9422ab2277b1b37c4cc8d3dfb8a90cb5c2a/src/models/MuseMain.cpp#L117-L145) skips the 32-row native path.

### 3. The performance budget

[Model dimensions](https://github.com/aslater3/Aila/blob/20bee9422ab2277b1b37c4cc8d3dfb8a90cb5c2a/src/models/MuseMain.cpp#L19-L19) and [block layout](https://github.com/aslater3/Aila/blob/20bee9422ab2277b1b37c4cc8d3dfb8a90cb5c2a/src/models/MuseMatvec.hpp#L5-L6) give 32 bytes of nibbles and two FP16 parameters per 64 weights. Use decimal GB for bandwidth.

```text
Layers   = 52 × 6656 × (3 × 4096 + 2 × 256 + 3 × 19968)
         = 25,163,726,848 weights
Head     = 202048 × 6656 = 1,344,831,488 weights
Decode   = (layers + head) × 36 / 64 = 14,911,064,064 bytes per sweep
Prefill  = layers × 36 / 64 = 14,154,596,352 bytes per ideal tile
```

Only the selected input embedding row is read. The head normally runs once at the end of the prompt. [Intel rates the A770 16 GB at 560 GB/s](https://www.intel.com/content/www/us/en/products/sku/229151/intel-arc-a770-graphics-16gb/specifications.html). A full streamed sweep at that peak takes 26.63 ms, while 40 tokens/s permits 25 ms. At 10.06 steps/s the effective weight rate is 150 GB/s. This is a model, not a counter. Serial 20, 25 and 30 tokens/s require 298, 373 and 447 GB/s respectively before additional traffic. Measure a large device-memory read kernel to calibrate achievable sustained bandwidth.

| Rows that share a weight read | Target tile time | Ideal weight bandwidth at 1,000 tokens/s | Mean ceiling per MLP matrix if all else were free |
|---:|---:|---:|---:|
| 32 | 32 ms | 442 GB/s | 205 μs |
| 64 | 64 ms | 221 GB/s | 410 μs |
| 128 | 128 ms | 111 GB/s | 821 μs |

The dense layers alone require 50.33 TFLOP/s at 1,000 tokens/s, counting multiply and add separately. [Intel's Xe-HPG architecture table](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-0/intel-xe-gpu-architecture.html) gives 65,536 FP16 matrix operations per clock. At 2.1 GHz the nominal arithmetic peak is 137.6 TFLOP/s. The target needs about 37% of that peak before unpacking, attention, normalisation, padding and submission. Extra rows only help if the weights really are reused. For 168 inputs padded to 192, six 32-row sweeps plus one head would require 510 GB/s at the requested effective rate.

### 4. Implementation order

Follow the [repository engineering guide](../AGENTS.md). Put reusable GPU kernels and graph nodes in Aurex. Keep the scheduling, memory budget and model-specific orchestration in Aila. See the [Qwen4 comparison](README.md) for the parts that already exist.

**A. Measure and build a full-tile replay prototype.** [MuseNativePP.hpp](https://github.com/aslater3/Aila/blob/20bee9422ab2277b1b37c4cc8d3dfb8a90cb5c2a/src/models/MuseNativePP.hpp#L33-L80) already adopts the SYCL context/device, loads a native DG2 module and caches closed lists. Every group runs a SYCL activation pack, waits on SYCL, executes one list and synchronises the native queue. Four groups in 52 layers give 208 host hand-offs per tile, 1,248 for the 168-token example. Decode takes another route. Removing the waits without replacing dependencies will race the shared packing buffer.

- Add a Muse-specific execution plan. Reuse regular-list construction, resident control buffers and pinned staging patterns from [Qwen4ExpL0Decode.cpp](https://github.com/aslater3/Aila/blob/20bee9422ab2277b1b37c4cc8d3dfb8a90cb5c2a/src/models/Qwen4ExpL0Decode.cpp#L389-L420). The Qwen NF4 operators and BF16 argmax have different numerical semantics. Leave the existing runner selectable for comparison.
- Record a complete one-layer prototype first. Port the SYCL pack, normalisation, gating and attention operations to callable native kernels or use compatible native kernel handles with explicit argument lifetimes. Keep the device and context consistent. Use stable device pointers and a small per-replay control block containing position, valid rows and offsets. Precompute capacity and layer kind. Use bounded dispatch variants for context ranges to avoid launching an entire maximum context on every step.
- Build regular command lists with zeCommandListCreate, append the control and input copies, kernels and dependency barriers, then zeCommandListClose. Submit a closed list or a small fixed group with zeCommandQueueExecuteCommandLists on an asynchronous compute queue. Use zeFenceHostSynchronize and zeFenceReset at completion before reusing that slot. Set correct execution and memory dependencies between producers and consumers, including shared scratch. Independent Q, K, V and gate operations can share a common completion barrier. Do not reset a recorded list on every replay. See the [Level Zero command list](https://oneapi-src.github.io/level-zero-spec/level-zero/latest/core/api/apis/command_list.html) and [queue](https://oneapi-src.github.io/level-zero-spec/level-zero/latest/core/api/apis/command_queue.html) APIs.
- Scale to one host submission per full prefill tile and per decode or verification round. Separate final tiles with the output head. Use an ordered queue for successive tiles sharing KV. Avoid modifying the control block while work still reads it. Keep a pinned host row or tile buffer for the existing input embeddings. Moving the entire input embedding table to VRAM costs roughly 721 MiB and competes with draft storage.
- For greedy selection replace the 202,048-float readback with an FP32 GPU reduction returning ID and a non-finite flag. Break ties towards the lowest ID. Check against [the CPU selection loop](https://github.com/aslater3/Aila/blob/20bee9422ab2277b1b37c4cc8d3dfb8a90cb5c2a/src/models/MuseMain.cpp#L155-L163). This saves traffic and CPU work, but each token still depends on its predecessor.

**B. Fix the 2,048-token boundary before interpreting long-prompt results.** [MuseMain.cpp](https://github.com/aslater3/Aila/blob/20bee9422ab2277b1b37c4cc8d3dfb8a90cb5c2a/src/models/MuseMain.cpp#L121-L137) loops over individual rows after the sliding cache fills. [MuseOps.cpp](https://github.com/aslater3/Aila/blob/20bee9422ab2277b1b37c4cc8d3dfb8a90cb5c2a/src/models/MuseOps.cpp#L43-L126) launches five kernels per attention call. The 39 sliding layers therefore add 39 × 31 × 5 = 6,045 kernel launches per 32-token tile beyond the window. These are dispatches, not necessarily CPU waits. The published short prompts never hit this branch.

Keep a logical window of 2,048 and allocate physical capacity 2,048 + maximum tile or verification length per sliding layer. At 128 extra positions the cost is 39 × 128 × 1,024 bytes = 4.875 MiB. For row r use absolute query position p = pos + r and keys max(0, p − 2047) through p inclusive. Map every absolute key and write position modulo physical capacity. Handle split writes across physical wrap. A larger allocation alone is incorrect because today's code uses capacity for both masking and storage. Keep full-attention layers linear and preserve their no-RoPE behaviour. Commit only valid rows. A guard region also makes provisional verification writes reversible. See [Xe-Serve's rollback logic](https://github.com/SergiioB/xe-serve/blob/5a5bd36bd7cb054cd75202739087688c68cbca01/src/muse_glimmer_model.cpp#L3273-L3285).

Next, tile the 16 query heads sharing each KV head, use stable online softmax and accumulate values without materialising a full FP32 score matrix. The current scratch allocation scales as rows × 32 × context × 4 bytes. At 8K, 32 rows need 32 MiB and 128 need 128 MiB. At 32K that larger buffer would be 512 MiB. Preserve sliding-only split-half rotation and the original Q/K scaling.

**C. Optimise the three feed-forward matrices first.** They account for 82.39% of layer projection weights and 78.21% of the decode sweep including the head. Test real device-resident shapes N×K = 19,968×6,656 and 6,656×19,968. Rotate through multiple layers and report kernel time, effective bytes/s, spills and numerical error. Also test QKVG, O and the output head. Keep one GPU layout or repack layer by layer, never two full GPU copies.

- **One row** — [MuseMatvec.hpp](https://github.com/aslater3/Aila/blob/20bee9422ab2277b1b37c4cc8d3dfb8a90cb5c2a/src/models/MuseMatvec.hpp#L14-L51) already fuses QKVG dispatch. Try aligned contiguous code loads, separate scale/bias streams, and 2–4 independent FP32 accumulators. Keep one output row per subgroup as specified in the [DG2 guidance](../AGENTS.md). Test the affine identity sum(x × (s × code + b)) = s × dot(x, code) + b × sum(x) for each 64-element group. Compute activation sums once and share them across output channels. Check rounding changes before enabling it.
- **Large prompt tiles** — [MusePP.cl](https://github.com/aslater3/Aila/blob/20bee9422ab2277b1b37c4cc8d3dfb8a90cb5c2a/src/models/MusePP.cl#L4-L35) assigns adjacent lanes to strided rows and uses eight subgroups to split the reduction. Interleave codes across 8 or 16 output channels at pack time. Try reading each packed word once for both nibbles and sweep 2/4/8 reduction subgroups. Inspect generated code and spills before choosing. Strip-mine output channels so a packed weight strip can feed several prompt blocks from cache. Test 64 then 128 effective rows, retaining small per-subgroup accumulators. Increasing the batch constant requires changes to scratch, shape checks, packing, attention, final-row selection and tails.
- **Optional INT8 activations** — [Xe-Serve's dispatcher](https://github.com/SergiioB/xe-serve/blob/5a5bd36bd7cb054cd75202739087688c68cbca01/src/muse_glimmer_model.cpp#L1413-L1447) separates single-row integer dot products, small XMX verification and large strip GEMM. Adapt that split to DG2. Its Meta QAT group-256 path differs from the current group-64 export. Quantising activations changes the numerical contract. Treat this as a separate experiment with real quality checks.

**D. Verify several candidates in a single target pass.** First build a 2/4/8/16-row verifier. The current runner applies the head only to the final valid row. Verification requires a target prediction at every relevant position, batched output-head projection, GPU argmax and safe commit of the matching prefix plus the correction or bonus token as appropriate. Ensure the cached position corresponds to inputs actually processed. Start with prompt lookup using earlier matching strings of token IDs. This costs little memory and is especially worth testing on repeated code. Disable it when no useful continuation exists. Keep greedy outputs identical to the same serial target and count accepted tokens, corrections, EOS and all round costs. An oracle replay of known continuations measures a ceiling only.

| Total time per round | Mean useful tokens needed for 40/s |
|---:|---:|
| 50 ms | 2 |
| 75 ms | 3 |
| 100 ms | 4 |
| 150 ms | 6 |

Use total committed tokens divided by total elapsed time. If a four-token round takes 110 ms even at perfect acceptance, four committed tokens cannot meet the target. Measure before integrating a draft.

[Meta's DFlash2 documentation](https://dev.meta.ai/docs/muse-glimmer/spec-decode) calls for a matching 1.5 assistant. The [1.88 GB draft file](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/main) is roughly 1,793 MiB on disk. The sampled run leaves only about 1,616 MiB of nominal VRAM before extra cache, workspace and driver margin. File size is a screening estimate. Check actual allocations. The custom export requires an adapter and measurements of acceptance on the edited checkpoint. Increasing the group size from 64 to 256 with two FP16 parameters would save 1,185 MiB over the streamed matrices. This requires fresh quantisation, has quality risk and still needs roughly 547 GB/s for 40 serial tokens/s. Do not assume exact parity with the original Meta weights. The 8K FP16 KV allocation is only 182 MiB, so KV compression alone provides limited headroom.

[Xe-Serve's reported 4K figures](https://github.com/SergiioB/xe-serve/blob/5a5bd36bd7cb054cd75202739087688c68cbca01/docs/BENCHMARKS.md#L289-L301) on one B70 are 2,810.8 prompt, 33.92 serial and 58.53 DFlash2 tokens/s. Its short coding result is 855.5 prompt tokens/s. Those results use Xe2, a different quantisation and sampling. Use them for design ideas only.

### 5. Release checks

1. Log clean baseline and trace separately. Report time for the MLP, attention, head, input and host gaps. Do not add overlapping CPU and GPU durations together.
2. Keep original tests and compare layer outputs and complete generated sequences. Test 1/2/3, 7/8/9, 31/32/33, 63/64/65, 127/128/129, 2,047/2,048/2,049, physical ring wrap, second wrap and final context tails. Include ties, non-finite values, early EOS and prompt reuse.
3. Test speculative zero, partial and full acceptance, including rejection across the ring boundary. Compare next-step logits and token sequences against serial greedy with the same precision. Distinguish true verification from a misleading speed gain due to extra proposals or skipped work.
4. Keep layout changes separate from new quantisation. For changed arithmetic report held-out perplexity and coding task results alongside performance and memory. If the 16 GB budget is exceeded, reduce scratch and draft storage before considering host offload of dense weights.

### Appendix. Benchmark probe

This reference example uses the native runner protocol at `20bee94`. It was checked with a mock runner. GPU timings remain to be collected on DG2. See section 2 for the extraction and invocation commands.

```python
#!/usr/bin/env python3
"""Cold-prefix performance probe for AilaMuse 20bee94. Python 3.9+, stdlib only.

Quick run from the Aila checkout with oneAPI initialised:
    python3 tmp/muse_a770_probe.py --model /path/to/Muse/q4
Optional: --ids-file ids.txt (whitespace-separated token IDs, no length prefix).
--emit prints the exact stdin workload for use with unitrace. No model needed.
Times are the runner's own times. Loading and tokenisation are excluded.
Synthetic input tests kernel speed, not model quality or speculative acceptance.
"""
import argparse
import hashlib
import os
from pathlib import Path
import random
import re
from statistics import median
import subprocess
import sys

TIMING = re.compile(r"cached=(\d+) prompt=(\d+) first_s=(\S+) emitted=(\d+) subsequent_s=(\S+)")

def require(ok, message):
    if not ok:
        raise ValueError(message)

def workload(a):
    sizes = sorted(set(a.lengths))
    require(a.repeat > 0 and 1 <= a.ctx <= 32768, "Invalid context or repeat count")
    require(a.decode > 0 and a.decode_prompt > 0, "Decode count and prompt must be positive")
    require(min(sizes) > 0 and max(max(sizes)+1, a.decode_prompt+a.decode+1, 34) <= a.ctx,
            "Use positive lengths and allow room for generation in --ctx")
    longest = max(max(sizes), a.decode_prompt, 32)
    if a.ids_file:
        tokens = list(map(int, a.ids_file.read_text().split()))
        require(len(tokens) >= longest, f"Need at least {longest} token IDs")
        require(all(0 <= x < 202048 for x in tokens), "Token ID outside Muse vocabulary")
    else:
        rng = random.Random(770)
        tokens = [rng.randrange(1000, 16000) for _ in range(longest)]
    requests = [('warmup', 32, 2)]
    for i in range(a.repeat):
        for n in (sizes if i % 2 == 0 else sizes[::-1]):
            requests.append(('prefill', n, 1))
        requests.append(('decode', a.decode_prompt, a.decode+1))
    data = ''.join(f"{limit} " + ' '.join(map(str, tokens[:n])) + '\n'
                   for _, n, limit in requests)
    return requests, data

def report(requests, stderr):
    rows = TIMING.findall(stderr)
    require(len(rows) == len(requests), "Missing timing records. Check native stderr and runner revision")
    times, decode = {}, []
    for (kind, n, limit), row in zip(requests, rows):
        cached, prompt, first, emitted, subsequent = row
        first, subsequent, emitted = float(first), float(subsequent), int(emitted)
        require(int(cached) == 0 and int(prompt) == n and first > 0,
                "Cache reuse or invalid prompt timing")
        require(0 <= emitted <= limit, "Invalid generated token count")
        if kind == 'prefill':
            times.setdefault(n, []).append(first)
        if kind == 'decode':
            # Runner predicts the first token inside first_s. Early stop includes a final EOS step.
            steps = emitted - 1 if emitted == limit else emitted
            if steps and subsequent > 0:
                decode.append(steps / subsequent)
            print(f"Decode {n} prompt tokens, {steps} subsequent steps in {subsequent:.5f} s"
                  + (" (early stop)" if emitted < limit else ""))
    print("  Prompt     Median TTFT    Effective tok/s    vs 1,000 tok/s")
    for n, samples in sorted(times.items()):
        seconds = median(samples)
        print(f"{n:8} {seconds:13.5f} s {n/seconds:17.2f} {seconds*1000/n:15.2f}x time")
    if decode:
        print(f"Median decode {median(decode):.2f} steps/s, {1000/median(decode):.2f} ms/step (goal 25 ms)")
    else:
        print("No decode steps measured. Supply a different prompt via --ids-file.")
    for n in sorted(times):
        if n >= 2048 or 2048 not in times or 4096-n not in times:
            continue
        mid, end = times[2048], times[4096-n]
        before = median((m-b)*1000/(2048-n) for b,m in zip(times[n],mid))
        after = median((e-m)*1000/(2048-n) for e,m in zip(end,mid))
        print(f"Paired TTFT differences for {2048-n} tokens on each side of 2048"
              f" (ms/token)  before {before:.3f}  after {after:.3f}")
        if before > 0 and after > 0:
            print(f"Post/pre time ratio {after/before:.2f}x (includes context growth and timing noise)")
        else:
            print("Noisy difference. Increase --repeat or widen the interval.")

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--engine', type=Path, default=Path('build-muse/AilaMuse'))
    p.add_argument('--model', type=Path)
    p.add_argument('--ctx', type=int, default=8192)
    p.add_argument('--lengths', type=int, nargs='+', default=[168,512,1536,2048,2560])
    p.add_argument('--repeat', type=int, default=3)
    p.add_argument('--decode-prompt', type=int, default=512)
    p.add_argument('--decode', type=int, default=128, help='Subsequent steps, subject to EOS')
    p.add_argument('--ids-file', type=Path)
    p.add_argument('--xmx', choices=['0','1'], default='1')
    p.add_argument('--emit', action='store_true', help='Only write the raw input stream to stdout')
    p.add_argument('--timeout', type=int, default=3600)
    a = p.parse_args()
    requests, data = workload(a)
    if a.emit:
        sys.stdout.write(data)
        return
    if a.model is None:
        p.error('--model is required unless using --emit')
    env = os.environ.copy()
    env.setdefault('ONEAPI_DEVICE_SELECTOR','level_zero:0')
    env.update(AILA_MUSE_COLD='1', AILA_MUSE_XMX=a.xmx)
    env.pop('AILA_MUSE_PROFILE', None)
    print(f"XMX={a.xmx}, ctx={a.ctx}, repeats={a.repeat}, device={env['ONEAPI_DEVICE_SELECTOR']}"
          f", workload sha256={hashlib.sha256(data.encode()).hexdigest()}", flush=True)
    engine = a.engine.resolve()
    print(f"Runner sha256={hashlib.sha256(engine.read_bytes()).hexdigest()}", flush=True)
    r = subprocess.run([str(engine), str(a.model), str(a.ctx)], env=env,
                       input=data, text=True, capture_output=True, timeout=a.timeout)
    sys.stderr.write(r.stderr)
    require(r.returncode == 0 and r.stdout.splitlines().count('DONE') == len(requests),
            f"Runner failed or rejected input, exit {r.returncode}. {r.stdout[-160:]}")
    require(a.xmx == '0' or 'Native Level Zero DG2 XMX prefill' in r.stderr,
            "Runner did not confirm XMX prefill. Check binary and MusePP.bin")
    print(f"Native stdout sha256={hashlib.sha256(r.stdout.encode()).hexdigest()} (compare identical inputs)")
    report(requests, r.stderr)

if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
        sys.exit(str(exc))
```
