# Muse Glimmer 1.5 30B — experimental Linux text target

AilaMuse is a separate opt-in Aila SYCL executable, not an AilaWorker backend. It uses AilaSyclOptions, the Linux VRAM check and simdjson. No llama.cpp. No changes to normal server selection. Requires a dedicated Arc GPU during inference. The Python frontend handles tokenization, templating and loopback HTTP, not neural inference.

```bash
source /opt/intel/oneapi/setvars.sh --force
cmake -S . -B build-muse -G Ninja -DCMAKE_CXX_COMPILER=icpx -DCMAKE_C_COMPILER=icx -DCMAKE_BUILD_TYPE=Release -DAILA_SYCL_AOT_DG2=ON -DAILA_SYCL_DEVICE_CODE_SPLIT=per_source
ninja -C build-muse -j3 AilaMuse AilaMuseMatvecTests AilaMuseOpsTests
export ONEAPI_DEVICE_SELECTOR=level_zero:0
build-muse/AilaMuseMatvecTests
build-muse/AilaMuseOpsTests
# In a venv with numpy requests tokenizers==0.23.3 Jinja2 pytest:
python tools/muse_pack.py --root /path/to/Muse
export MUSE_TOKENIZER_DIR=/path/to/Muse/q4
python -m pytest -q tests/models/test_muse_chat.py
python tools/muse_chat.py --model "$MUSE_TOKENIZER_DIR" --engine ./build-muse/AilaMuse --ctx 8192 --max-tokens 96 --prompt 'What is the capital of France?'
```

Substitute `--port 8101` for `--prompt ...` to expose `/v1/chat/completions` locally. Specify `reasoning_effort: low` for short requests. Model data includes source BF16 plus packed Q4; do not pass raw BF16 or GGUF to AilaMuse. Input embeddings are fetched by row from disk. Matrix projections use groups of 64 with affine FP16 metadata and FP32 accumulation. Prefill uses groups of eight and single-token tail. Sliding layers use a 2048-token KV ring, full layers retain the context. Greedy only, single request, buffered SSE, no tools, no vision/video. In a single trusted process, consecutive prompts can reuse the exact common input prefix (except the final token) only while previous KV writes have not wrapped the 2048-token sliding cache. Set `AILA_MUSE_COLD=1` to disable reuse. Never share this single-user loopback runner across untrusted clients. Set `AILA_MUSE_PROFILE=1` for a sampled layer 24 event trace; do not time release performance with this enabled. Context capped at 32768 subject to memory. No quality parity or production performance claims.
## DG2 native prefill

See [A770 benchmark results and methodology](Muse-A770.md).

Build with `ocloc` on PATH and Level Zero development files installed. `ninja -C build-muse AilaMuse AilaMusePPTests AilaMuseOpsTests` generates `MusePP.bin` beside the executables. Keep this trusted module paired with the runner. With oneAPI initialized and `ONEAPI_DEVICE_SELECTOR=level_zero:0`, run `build-muse/AilaMusePPTests` and `build-muse/AilaMuseOpsTests` on DG2. Use `AILA_MUSE_XMX=1` for the native runner; `0` selects the SYCL reference. For cold prompt tests also set `AILA_MUSE_COLD=1`.

32-token Q4 projections use FP16 DPAS and FP32 accumulation. Each model records projection groups once into Level Zero lists; the in-order SYCL queue packs activations and explicitly hands off to the native compute queue. This is not whole-model graph capture. Attention, norms and single-token decode remain SYCL. Short final tiles may be padded inside unused KV capacity only. Rounding differs from reference; test generated outputs as well as relative projection error. Layer event tracing excludes the native blocks.
## Experimental striped Level Zero runner (A770)

Use the same release configuration above, substituting `build-glimmer` for `build-muse`. Keep the matching native module beside the executable. Do not run another model on the GPU concurrently.

```bash
ninja -C build-glimmer -j3 AilaMuse AilaMusePPTests AilaMuseOpsTests AilaMuseMatvecTests
export ONEAPI_DEVICE_SELECTOR=level_zero:0
AILA_MUSE_ABI=1 build-glimmer/AilaMusePPTests
build-glimmer/AilaMuseOpsTests
build-glimmer/AilaMuseMatvecTests
export AILA_MUSE_XMX=1 AILA_MUSE_REPLAY=1 AILA_MUSE_NATIVE=1 AILA_MUSE_PAIR=0
export AILA_MUSE_TILE=64 AILA_MUSE_SPLIT=4
python tools/muse_chat.py --model "$MUSE_TOKENIZER_DIR" --engine ./build-glimmer/AilaMuse --ctx 8192 --max-tokens 192 --prompt 'What is the capital of France?'
```

The native option stripes the existing Q4 export across eight channels during upload, not on disk. Do not bind row-major operators to striped weights. `AILA_MUSE_TILE` selects 32/64/128 logical rows, processed as neighboring 32-row XMX strips. `AILA_MUSE_SPLIT` selects 2/4/8 K partitions. The guarded ring is larger than the 2048-token logical window by one tile. A submission chains the body list with an output list when needed. Host embedding lookup and greedy input assembly remain outside the graph.

`AILA_MUSE_LOOKUP=1` optionally uses earlier three-token matches to propose continuations. `AILA_MUSE_VERIFY=2|4|8|16` sets total verification rows, including the current token. If few matches exist leave lookup off. There is no learned draft in this path. Omit `AILA_MUSE_TRACE` in benchmarks; setting it emits per-submission diagnostic GPU phase timestamps, which include extra barriers. `submit_fence_us` overlaps `graph_us`; never sum them. `AILA_MUSE_ABI=1` prints Level Zero argument and memory properties. `AILA_MUSE_COLD=1` bypasses prefix reuse. These experimental settings do not alter AilaServer or Qwen.
