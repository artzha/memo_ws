# TensorRT Edge-LLM Benchmarks

Runs the same workload as [`benchmark/vllm`](../vllm/README.md) (40 COCO
images at 336×224, 10 batches × 4 images, 512 max tokens, greedy, thinking off)
through NVIDIA's [TensorRT Edge-LLM](https://github.com/NVIDIA/TensorRT-Edge-LLM)
C++ runtime so the two runtimes can be compared row for row.

Only Jetson Thor (JetPack 7.0/7.1, CUDA 13.0) is covered. Edge-LLM supports
Orin only from JetPack 7.2, which the Orin vLLM image (JetPack 6) does not match.

## Run the container

```bash
# Jetson Thor
./container build --name edgellm-thor --dockerfile docker/Dockerfile.thor_edgellm
./container shell --name edgellm-thor --dockerfile docker/Dockerfile.thor_edgellm
```

The image starts from `nvcr.io/nvidia/tensorrt:25.11-py3` (CUDA 13.0.2,
TensorRT 10.14.1), compiles Edge-LLM `v0.10.1` for `jetson-thor` under
`/opt/TensorRT-Edge-LLM`, and installs the CPU-only ONNX export environment in
`/opt/edgellm-venv`. Both are on `PATH`.

## Run the benchmark

```bash
cd /home/ros/memo_ws

python3 -m benchmark.edgellm.benchmark
```

Leave `HF_HUB_OFFLINE` unset for the first export of each model. The exporter
uses `snapshot_download`, which in offline mode insists on a complete snapshot,
and the vLLM runs only ever fetched the weights and configs (`.gitattributes`,
`LICENSE`, and `README.md` are missing). Once the ONNX export is cached the
benchmark no longer touches the Hub, so `HF_HUB_OFFLINE=1` is safe afterwards.

With no `--models` argument, the benchmark runs the same four models as the
vLLM benchmark, all in FP16:

- `Qwen/Qwen3.5-0.8B`
- `Qwen/Qwen3.5-2B`
- `google/gemma-4-E2B-it` (exported with `--skip-audio`)
- `ut-amrl/foresight-qwen3vl-2b-sft` (Qwen3-VL family)

For each model the worker:

1. exports the checkpoint to ONNX (`tensorrt-edgellm-export`, CPU),
2. builds the LLM and visual TensorRT engines (`llm_build`, `visual_build`),
3. runs one `llm_inference` invocation per image batch with `--warmup` and
   `--profileOutputFile`, and maps the profile onto the vLLM result schema.

ONNX exports and engines are cached under `data/edgellm/<model-slug>/{onnx,engines}`
and reused on later runs. Engines are rebuilt automatically when the build
parameters change (they are recorded in `engines/foresight_build_params.json`).
Pass `--rebuild-engines` to force both steps, or `--skip-export` to fail
instead of exporting when a cache is missing (for example when ONNX files were
produced on another machine).

Exports and engine builds land in a staging directory and are renamed into
place only when complete, and each model's workspace is locked (`.foresight.lock`)
for the duration of its export, build, and measurement. A second benchmark
process that targets the same model — for example from another container —
waits for the first to finish instead of rebuilding engines underneath it.
Even so, do not run two benchmarks at once: they share the GPU and both sets
of timings would be contaminated.

Per-family settings live in `MODEL_FAMILY_PROFILES` in `config.py`. Gemma 4
pins `--maxImageTokensPerImage 70` because the Edge-LLM runner takes its
per-image soft-token cap from the visual engine rather than from the
processor's `max_soft_tokens`. 70 matches the ~70 tokens per image the Qwen
models produce at 336×224 and the `max_soft_tokens` the vLLM benchmark uses.

Results are written to `data/benchmarks/edgellm/<timestamp>/` with the same
`results.json`, `results.csv`, and `summary.md` layout as the vLLM benchmark,
plus per-model `build.log`, `inference.log`, and the raw request/output/profile
JSON under `models/<model-slug>/requests/`.

### Configuration

```bash
python3 -m benchmark.edgellm.benchmark \
  --models Qwen/Qwen3.5-0.8B \
  --batches 1 \
  --images-per-batch 4 \
  --runs 1
```

`--max-model-len` (default 2560) becomes the engine's `--maxKVCacheCapacity`
and `--max-input-len` (default 2048) its `--maxInputLen`; the visual engine is
built for `images-per-batch × --max-image-tokens-per-image` (default 512)
image tokens. Use `--help` to list all options.

## NVFP4

```bash
python3 -m benchmark.edgellm.benchmark --precision nvfp4
```

- `--precision nvfp4` first runs `tensorrt-edgellm-quantize llm --quantization nvfp4`, which calibrates on
  cnn_dailymail. Qwen3.5 models also get `--fuse_gdn_qkvzba_scales`.
- Only the LLM's linears are quantized; the vision tower, embeddings and lm_head stay FP16.
- The quantized checkpoint, ONNX export and engines are cached in `data/edgellm/<model-slug>/{hf,onnx,engines}_nvfp4`.
  FP16 artifacts keep their existing names.

**Do not trust NVFP4 engines on Thor with Edge-LLM 0.10.1, on TensorRT 10.14.1 or 10.13.3.** Measured
2026-10-17 on 10.14.1 (`nvcr.io/nvidia/tensorrt:25.11`), and repeated on 10.13.3.9 (`25.10`, the version Edge-LLM
recommends for NVFP4). Both versions give the same picture:
- Every NVFP4 engine that built generates garbage, for example "4. 4. 4. …".
- On MMBench (below), FP16 scores 70.7% / 82.5% / 82.7% (Qwen3.5-0.8B / Qwen3.5-2B / foresight-qwen3vl-2b-sft).
  NVFP4 scores 1.9% / 12.5% / 0.8%, mostly because the output contains no option letter.
- Their speed is still the speed of the FP4 GEMMs: decode 131 → 221, 63 → 116 and 69 → 140 tok/s, and TTFT 1.2–1.4×
  lower. But the outputs are wrong, and end-to-end latency follows the broken output length.
- gemma-4-E2B-it's NVFP4 `llm_build` fails every time with an autotuner `CUDA error 700`.
- On 10.13.3 the numbers barely move: MMBench 0.9% / 12.4% / 1.1% NVFP4 against 70.9% / 82.6% / 82.6% FP16, and
  Gemma's build fails with the same `CUDA error 700`.

What has been ruled out (scripts in `benchmark/edgellm/diagnostics/`):
- **The quantized checkpoint.** Its dequantized weights match the BF16 originals at cosine 0.996, and its scales
  are finite and sensible.
- **The ONNX graph.** Each linear is `TRT_FP4DynamicQuantize` → `DequantizeLinear`, with FP4 weights going through
  `DequantizeLinear` into `MatMul`. The static activation scale and the dequantize scale agree.
- **TensorRT's FP4 GEMM.** One NVFP4 linear cut from that ONNX and built alone matches the NVFP4 reference at
  cosine 1.0000. `fp4_layer_test.py <onnx_nvfp4/llm/model.onnx> <dir>` cuts the layer, and `fp4_layer_run.py <dir>`
  builds and checks it.

So the fault is in building or running the whole model in NVFP4. Candidates are Myelin's cross-layer fusion around
the FP4 layers, the Edge-LLM plugins (attention, gated delta net) next to them, or the runtime. Pinning it down
needs a layer-by-layer bisection of the full engine.

Raw results are in `data/benchmarks/vla_nvfp4/base_models/` (10.14.1) and `data/benchmarks/trt10.13/` (10.13.3).

## Accuracy

```bash
python3 -m benchmark.edgellm.accuracy [--models ...] [--precisions fp16 nvfp4] [--num-questions 1000]
```

- Scores the engines the benchmark built on a seeded subset of MMBench-EN dev (lmms-lab/MMBench, four-choice; images
  resized to at most 512 px).
- Uses one `llm_inference` call per model and precision: greedy decoding, thinking off, the lmms-eval prompt. The
  first standalone option letter counts as the answer.
- Every precision gets the same questions. The summary pairs them: same answer, and questions lost or gained against
  FP16.
- Results go to `data/benchmarks/edgellm_accuracy/<UTC time>/`.

## Comparing with vLLM

See the [top-level README](../README.md) for `python3 -m benchmark.compare`.

## Metric mapping

| Result field | vLLM source | Edge-LLM source (`--profileOutputFile`) |
|---|---|---|
| `e2e_latency_ms` | wall time around `llm.generate` | `wall_clock.total_time_ms` (post-warmup, excludes engine load) |
| `ttft_ms` | `first_token_latency` | vision-encoder stage GPU ms + `prefill.average_time_per_run_ms` (estimate) |
| `output_tokens` | completion token count | `wall_clock.generated_tokens` |
| `decode_throughput_tokens_s` | decode timestamps | `generation.tokens_per_second` |
| `tpot_ms` | decode timestamps | `generation.average_time_per_token_ms` |
| `torch_peak_*_mb` | torch allocator | n/a (`runtime_peak_gpu_memory_mb` from `memory`) |
| power / thermal | tegrastats during the request | tegrastats from the `Processing … batched requests` log line onward |

## Known differences

- Edge-LLM runs FP16 engines (or NVFP4 with `--precision nvfp4`); the vLLM runs use the checkpoints' native BF16.
- Edge-LLM has no JSON Schema constrained decoding, so `--structured-output`
  does not exist here (vLLM's default is disabled, so default runs match).
- Each Edge-LLM batch is a separate process; engine load time is excluded from
  every metric, whereas vLLM keeps one engine resident per model.
- The runtime's encoder-embedding cache is disabled (`--encoderCacheBudgetBytes 0`)
  so the warmup pass cannot serve the measured pass's vision embeddings,
  mirroring vLLM's `mm_processor_cache_gb=0` and disabled prefix caching.
- Edge-LLM TTFT is a GPU-stage estimate, not a first-token timestamp. Treat
  E2E latency and decode tokens/s as the primary comparison metrics.
