# Optimising Glimmer feed-forward kernels on the A770

**Measure gate, up and down projections first.** Capture a 4K trace on the existing native graph, then compare one candidate at a time without changing the model export. Keep lookups disabled while testing matrix speed.

This guide follows [dc39b97](https://github.com/aslater3/Aila/commit/dc39b979f27cd662e54b49f4cccde61368b4d18c). It supplements the [original plan](Muse-A770-Level-Zero.md). All proposed experiments below are unmeasured. The native graph, striped weights, GPU selection and guarded attention are already available behind opt-in settings.

## 1. Use the right baseline

[Measurements](Native-graph-results.md) and [raw observations](Native-graph-results.csv) on one 16 GB A770, Linux, 8,192 context, custom group-64 affine Q4, single sequence.

| Workload | Reference | What to compare |
|---|---:|---|
| Four recorded prompts | 252.57 prompt tokens/s, 15.01 serial steps/s | Same 678 input IDs and 326 subsequent steps including EOS, identical output sequences |
| 512 synthetic input IDs | 1.830 s median across five trials | Effective prompt rate 279.78 tokens/s |
| 4,096 fresh input IDs | 19.5132 s in **one** run | Repeat with lookup off. Earlier run enabled lookup but made no proposals |
| 128 additional IDs on repeated text | 3.24623 s with 112/112 proposals accepted | Best-case prompt lookup only. Report general coding separately |

The diagnostic GPU measurements include timestamp barriers. The 64-row tile took 223.424 ms, including 167.601 ms in the MLP (75%). One serial row took 64.861 ms, including 43.785 ms in the MLP (67.5%). The enclosing submit-to-fence intervals exceeded GPU times by only 0.124 and 0.084 ms respectively. Focus on time inside the graph. The trace does not isolate individual projections yet.

| Short-trace model | 64 prompt rows | One serial row |
|---|---:|---:|
| Current GPU time outside MLP | 55.823 ms | 21.076 ms |
| Total budget at 1,000 prompt or 40 generated tokens/s | 64 ms | 25 ms |
| Remaining MLP budget if everything else stays fixed | 8.177 ms | 3.924 ms |
| If MLP time halves, all else fixed | 458 tokens/s | 23.3 steps/s |

These are arithmetic bounds for the short trace. A single ideal read of all three MLP matrices across 52 layers costs 11.663 GB, or 20.83 ms at the [rated 560 GB/s](https://www.intel.com/content/www/us/en/products/sku/229151/intel-arc-a770-graphics-16gb/specifications.html). Both remaining budgets are smaller than this. For prefill, share the weight reads across more real rows and reduce non-MLP cost. For decode, aim to commit several useful IDs per target sweep. W4A8 uses 4-bit weights and 8-bit activations. It preserves the Q4 weight bytes.

## 2. Reproduce, then trace 4K separately

Run these Bash blocks in order from the checkout root after the [Linux build and export](../docs/Muse-Linux.md). Initialise oneAPI, set `MUSE_TOKENIZER_DIR` to the exported Q4 directory, and check the device ordinal. Keep the runner and its matching `MusePP.bin` together. Use one model at a time and leave warm-up enabled.

```bash
set -euo pipefail
: "${MUSE_TOKENIZER_DIR:?Set this to your Glimmer Q4 directory}"
mkdir -p tmp
run=$(mktemp -d tmp/glimmer.XXXXXX)
echo "Results in $run"
sed -n '/^```python$/,/^```$/p' glimmer_build/Muse-A770-Level-Zero.md |
  sed '1d;$d' > "$run/probe.py"
export ONEAPI_DEVICE_SELECTOR=level_zero:0
export AILA_MUSE_XMX=1 AILA_MUSE_REPLAY=1 AILA_MUSE_NATIVE=1 AILA_MUSE_PAIR=0
export AILA_MUSE_TILE=64 AILA_MUSE_SPLIT=4 AILA_MUSE_COLD=1
export AILA_MUSE_LOOKUP=0 AILA_MUSE_VERIFY=8
unset AILA_MUSE_TRACE AILA_MUSE_ABI AILA_MUSE_PROFILE
engine=./build-glimmer/AilaMuse
probe=(python3 "$run/probe.py" --engine "$engine" --model "$MUSE_TOKENIZER_DIR" --ctx 8192)
git rev-parse HEAD > "$run/revision"
sha256sum "$engine" build-glimmer/MusePP.bin "$MUSE_TOKENIZER_DIR/index.json" > "$run/hashes"
"${probe[@]}" --lengths 168 512 --repeat 5 --decode-prompt 168 --decode 8 \
  2>"$run/short.log" | tee "$run/short.txt"
"${probe[@]}" --lengths 1536 2048 2560 4096 --repeat 5 --decode-prompt 512 --decode 128 \
  2>"$run/long.log" | tee "$run/long.txt"
grep -F 'Native striped graph tile=64 split=4' "$run/long.log"
```

The probe reports **steps** and counts a final EOS step on early stop. For acceptance, require 129 emitted IDs including the first, then time the 128 subsequent non-EOS IDs. Repeat the long command with `--ids-file` and at least 4,096 actual Muse IDs from a fixed workload. Use a separate output filename. Keep token lists local. A short completion cannot establish sustained generation speed.

The next run enables diagnostic barriers. The probe also requests two short prompts. Filtering to valid 64-row tiles excludes them. The summary shows how each phase changes between the two halves of one fresh 4K input. Only the final tile incurs the output head.

```bash
AILA_MUSE_TRACE=1 "${probe[@]}" --lengths 4096 --repeat 1 --decode-prompt 32 --decode 1 \
  >"$run/diagnostic.txt" 2>"$run/trace.log"
awk '
/^trace / {
  for (i=2; i<=NF; ++i) { split($i,a,"="); v[a[1]]=a[2]+0 }
  if (v["rows"]!=64 || v["valid"]!=64) next
  p=v["pos"]
  if (p!=64*count) { bad=1; exit 1 }
  ++count
  h=(p>=2048)
  ++n[h]
  for (k in v) if (k ~ /_us$/) sum[h,k]+=v[k]
}
END {
  if (bad || count!=64 || n[0]!=32 || n[1]!=32) {
    print "Expected 64 ordered full tiles. Check trace settings." > "/dev/stderr"
    exit 1
  }
  print "Mean milliseconds per tile       first 2K  second 2K"
  for (k in v) if (k ~ /_us$/)
    printf "%-30s %9.3f %9.3f\n",substr(k,1,length(k)-3),sum[0,k]/32000,sum[1,k]/32000
}' "$run/trace.log" | tee "$run/phases.txt"
```

Read `graph` and `submit_fence` as overlapping intervals. If attention explains most of the second-half increase, split the next attention trace by the 39 sliding and 13 global layers. Inspect [glimmer_att4](../src/models/MusePP.cl#L212) for repeated K/V reads and reductions. If projection times grow as well, check sustained clocks, residency and memory migration before blaming attention. Use clean runs for throughput.

## 3. First kernel change

1. **Measure the existing chain.** In a diagnostic build, split [the MLP phase](../src/models/MuseNativePP.hpp#L211-L217) into input packing, gate/up, SiLU, repacking, down and residual normalisation. Collect per-phase and whole-tile timings. Keep the existing uninstrumented binary as the timing control.
2. **Benchmark the real dimensions.** Use the existing [matrix](../tests/models/MuseMatvecTests.cpp) and [prefill](../tests/models/MusePPTest.cpp) test targets. Rotate device-resident weights through several layers. Gate and up each use N×K = 19,968×6,656. Down uses 6,656×19,968. Test M=1 for serial, 2/4/8/16 for verification, and 32/64/128 for prefill. Keep one device copy of the model.
3. **Isolate scheduling.** Compare tile widths 32/64/128 at split 4, then splits 2/4/8 at the best width. Record each configuration and use matched prompt IDs. [glimmer_strip](../src/models/MusePP.cl#L113-L152) assigns neighbouring workgroups to separate 32-row strips. For a 64-row tile these workgroups still issue separate weight loads. Measure effective reuse with device counters when available. Report weight bytes divided by time as effective bandwidth.
4. **Prototype W4A8 for gate and up together.** Quantise their shared input once and reuse the per-group sums. First compare against the existing floating-point path with the same weights and scheduling. Include conversion, correction, packing and extra launches in the comparison. Only then try the down projection with its own post-SiLU activation scales. Do not change the weight group size in this experiment.

### Numerical contract for the prototype

For each input row and group of 64, let the existing weight be `w = s*c + b`, where `c` is an unsigned nibble, `s` is the FP16 scale and `b` is the FP16 bias. Preserve the [striped upload](../src/models/MuseMain.cpp#L79-L92) and the [code ordering](../src/models/MusePP.cl#L154-L179). Low nibbles map to positions 0–31 and high nibbles to 32–63. A 36-byte stride guarantees only four-byte alignment.

- Reject non-finite inputs. Compute `a = max(abs(x))/127` in FP32. Return zero partials for an all-zero group and handle a scale that underflows to zero explicitly. Otherwise use `u = clamp(roundEven(x/a), -127, 127)`.
- Accumulate `S = sum(u)` and `D = sum(c*u)` in signed INT32. Apply the FP32 group contribution `a * (s*D + b*S)` before accumulating the next group. Omitting the bias correction changes the model.
- For a signed × signed dot, use `d = c - 8` and `a * (s*sum(d*u) + (b + 8*s)*S)`. Sign-extending a nibble gives different values. Check the bounds `abs(S) <= 8128`, `abs(D) <= 121920` and `abs(sum(d*u)) <= 65024`.
- Compare integer partials exactly with a scalar implementation. Cover zeros, extrema, ties, negative biases and isolated low/high nibbles. Compare final values with the same quantised reference, then measure error against the existing target separately. A8 introduces rounding. Report held-out perplexity, task outcomes and greedy divergence before making any quality claim.

Follow [Aila's DG2 constraints and verification tiers](../AGENTS.md). Keep one output row per subgroup for decode, use 32-bit weight loads and avoid GEMV input caching in shared local memory. Put reusable kernels and graph nodes in Aurex, with graph scheduling and memory ownership in Aila. Check the sibling project's instructions before editing it. Verify spill and private memory, argument counts and subgroup barriers. Preserve consistent serial and batched verification arithmetic.

## 4. Protect speculative correctness

**Test physical wrap before tuning proposal width.** The [2,043-token case](Native-graph-results.md#full-size-screen-and-verification) crosses the logical 2,048-token mask. At tile 64 the actual ring has 2,112 slots. The existing [attention test](../tests/models/MusePPTest.cpp#L65-L81) compares reads on prepared caches. Extend coverage to writes, rejection and subsequent decode.

- For each tile width T, set R = 2,048 + T. At T=64 test 2,111/2,112/2,113 and 4,223/4,224/4,225. Add a proposal that starts before each wrap and ends after it.
- Use the same runner and native module with lookup on and off. Force zero, partial and full acceptance at widths 2/4/8/16 with deterministic fixtures. Check the actual proposal position and acceptance count. Compare committed IDs, next-step logits and the next serial continuation. Test early EOS, output caps, logical masks, partial tiles and a second request with prefix reuse.
- [The lookup policy](../src/models/MuseMain.cpp#L277-L303) stops proposing after four cumulative zero-accept rounds. Measure sequences with isolated rejections as well as bursts. Log proposals, accepted IDs, serial fallbacks and complete round time. Select widths by useful IDs divided by total wall time, including failed rounds. Retain serial fallback where matching is poor.

Defer a learned assistant until the measured memory budget closes. The [draft estimate](Native-graph-results.md#draft-capacity-and-limits) leaves a 1,234 MiB shortfall before draft KV and scratch. The earlier group-256 estimate saves only 1,185 MiB and would change quantisation.

## 5. Decide what ships

| Decision | Evidence to bring back |
|---|---|
| Advance the prototype | Paired warmed A/B runs in one session, five or more samples per case, median and range, same inputs, hashes, driver, GPU clocks and free VRAM. Show an end-to-end gain beyond run variation. |
| Reject or revise | Isolated speedup disappears after packing, output mismatch in an exact path, unacceptable A8 quality loss, VRAM migration or regression on the other workload. Remove losing variants. |
| Claim either goal | 4,096 fresh inputs to first ID in ≤4.096 s, or 128 additional useful IDs in ≤3.2 s on a single sequence. Report coding, chat and synthetic repetition separately. |

Use the repository verification tiers before code commits and default changes. Keep temporary logs under `tmp/`. Summarise paired results alongside [the current measurements](Native-graph-results.md), including any failures. This guide introduces no new switches or runtime defaults.
