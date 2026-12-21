# inference

A from-scratch LLM serving engine for Qwen2.5, built as a
learning project. It uses Triton attention, paged KV caching, continuous batching,
chunked prefill, and CUDA graphs. Generation uses greedy decoding. The serving
benchmark defaults to Qwen2.5-0.5B-Instruct, and recent graph experiments also use
Qwen2.5-1.5B-Instruct.

GPU experiments have been run on an RTX 4070 Laptop GPU (8 GiB) under WSL2.

## Quick start

### Terminal chat

Run `python chat.py` to chat with the custom engine. Add `--fp8` to use fp8 projections
or `--max-new-tokens` to change the response limit (128 by default). The model and CUDA graphs
are prepared at startup. Each turn reuses the conversation history as part of the next prompt.
Type `/reset` to clear it or `/exit` to quit.

### Serving benchmark

The serving benchmark uses the separately installed `benchmark-framework` package for reports.
Install the tested framework revision into the benchmark environment:

```bash
uv pip install --python ~/vllm-venv/bin/python "git+https://github.com/eteboun/benchmark-framework.git@358adcf7a951cc2fda57011317071581179232ef"
```

Run from the repository root. The benchmark runs each engine in its own process.

```bash
"$HOME/vllm-venv/bin/python" -m benchmark \
  --short-title serving-comparison --note "Compare both engines on the same workload."
bash benchmark/smoke_test.sh    # short check of the whole path
```

Each command creates an experiment by default. Use `--experiment-dir` to add measurements to an
existing experiment or create one at a specific path.

```text
results/<short-title>-<timestamp>/
  config.json        # experiment metadata
  contracts/         # settings.json and record.json schemas
  benchmarks/
    <engine-workload-rate-run>/
      config.json    # settings, note, Git revision, and environment
      result.json    # metrics and per-request records for every completed repeat
      report.html    # tables by repeat, generated when the run finishes
  report.html        # comparison of completed runs
  artifacts/
    gpu-<timestamp>.csv  # GPU telemetry for this invocation
```

Use `--model`, `--engines`, `--kinds`, and `--rates` to select the comparison.
The engine choices include `ours-fp8` and `vllm-fp8`. Use
`python -m benchmark --help` in the benchmark environment for all flags.

**Protocol**:

- Workloads: `short` (30-50 token prompts), `long` (500-1000 tokens), `mixed` (half of each,
  shuffled). Long prompts are questions with a context built from a fixed set of paragraphs.
- Arrivals are open-loop Poisson. Prompts are fixed by the seed; arrivals change with each
  repeat. At `rate=inf` all requests arrive at once, so repeats see identical arrivals.
- Each engine is built once, warmed up once, and then serves every configuration in the same
  seeded random order.
- Latency and throughput skip the first and last 5% of requests by planned arrival time,
  except at `rate=inf`.
- Latency is measured from the planned arrival. `send_lag` shows how late the client sent a
  request, and `ttft_engine` excludes it.
  The vLLM adapter submits requests through `AsyncLLM` and reads streamed token outputs.

**Accuracy**: before serving, each prompt is generated once with HF (batch 1, greedy,
`repetition_penalty=1.0`) and cached in `${XDG_CACHE_HOME:-$HOME/.cache}/inference/references/`.
Reports give the number of
requests identical to the reference (`exact`) and the mean share of tokens matching up to the
first difference (`match ratio`), using every request; trailing EOS tokens are ignored. The
reference also runs in fp16.

The custom engine's **Mixed steps by real token count** table shows how many mixed steps
processed each token count before bucket padding.

## Architecture

- **Paged KV cache** ([storage](kv_cache/storage.py)). Each layer stores K/V in
  a page pool. A per-slot block table maps logical pages to physical pages.
  Slot 0 and page 0 serve as padding targets.
- **Triton attention** ([implementation](attn/)). Decode uses split-KV attention
  with one query per sequence. Mixed attention uses variable-length inputs so
  chunked prefill and decode can share a forward. Both paths write new K/V
  before attention and use merged Q/K/V projections.
- **CUDA graph execution** ([executor](scheduler/executor.py),
  [backends](scheduler/graph_backend.py)). Pure decode uses a full graph per
  batch bucket. Mixed steps up to 128 tokens use full graphs indexed by batch
  size and token count. Larger mixed steps use piecewise graphs indexed by
  token count, with attention running outside capture.
- **Graph setup** ([piecewise compiler](piecewise/backend.py)). Graphs share a
  memory pool and replay serially. Captures run largest first to reuse pool
  blocks. Setup warms both single-sequence and multi-sequence piecewise
  variants before the scheduler loop begins.

### Scheduler (`scheduler/scheduler.py`)

`Scheduler.call(prompt)` takes one tokenized prompt and returns a `Future`. `loop()` runs
in a separate thread. `GeneralStats` groups scheduler and executor counters for the report.

Each step budgets tokens and KV pages for active requests, admits queued work
when space is available, and passes the batch to the executor. Requests that
finish return their pages to the pool. If the pool runs short, the scheduler
preempts recently admitted requests and later recomputes their KV from the
prompt and generated tokens.

## Feature benchmarks

Feature benchmarks write reports to each feature's `results/` folder by default.

```bash
python -m feature_bench.piecewise.piecewise_vs_full \
  --title "<what this run tests>" --pages-per-slot 64 --token-counts 32 64 96 128 160
python -m feature_bench.token_threshold.step_time \
  --experiment-name step-time-no-padding \
  --title "Qwen2.5-1.5B FP16: full vs piecewise mixed graphs" \
  --model Qwen/Qwen2.5-1.5B-Instruct --token-counts 64 80 96 --batch-sizes 1 2
```

`step_time` compares replay latency, setup time, and starting, ending, and peak
PyTorch allocator memory. Each token count has its own worker and shares one
piecewise capture across batch sizes. The experiment contains one run per token
count and batch size. Use `--experiment-dir` to extend an experiment. Both
buckets match the real token count by default. Use `--full-bucket` or
`--piecewise-bucket-step` to test padding.

## Results

### Serving benchmark against vLLM

The [Qwen2.5-1.5B serving report](results/qwen15b-mixed-four-engines-20261221-072456-190989Z/report.html)
compares the custom engine and async vLLM in FP16 and FP8. Each engine ran
128 mixed requests at 8 and 16 requests/s, with two repeats per rate. The runs
used four active request slots, a 256-token budget, and up to 64 generated
tokens per request. The custom engine used piecewise graphs for all mixed
steps. vLLM ran with `gpu_memory_utilization=0.5`.

| Engine | Throughput at 8 req/s | Throughput at 16 req/s | Exact matches out of 128 |
|---|---:|---:|---:|
| Ours FP16 | 215–218 tok/s | 212–215 tok/s | 119–122 |
| Ours FP8 | 316–326 tok/s | 319–331 tok/s | 29–33 |
| vLLM FP16 | 202–207 tok/s | 201 tok/s | 117–119 |
| vLLM FP8 | 241–254 tok/s | 237–251 tok/s | 31–34 |

Throughput excludes the first and last six arrivals in each repeat. Exact
matches cover all 128 requests and compare generated token sequences against
the Hugging Face FP16 reference. FP8 increased throughput and reduced exact
agreement with that reference for both engines.

### CUDA graph token threshold

The default 128-token cutoff comes from earlier Qwen2.5-0.5B replay
measurements. In Qwen2.5-1.5B FP16 replay tests, piecewise was about 2%
slower at 64 tokens without padding and about 3% faster at 32 real tokens
when the full graph padded to 64.

A serving A/B on Qwen2.5-1.5B-Instruct FP16 compared the default cutoff with
`--full-graph-threshold 0`, which routes all mixed steps through piecewise
graphs. Both settings used the same model snapshot, mixed workload of 128
requests, warmup prompts, and arrival schedule for each pair. The run used
four active request slots, a 256-token budget, and a piecewise step of 32.

| Metric | Threshold 128 | Threshold 0 |
|---|---:|---:|
| Median throughput at 8 requests/s | 218.27 tok/s | 217.93 tok/s |
| Median throughput at 16 requests/s | 215.06 tok/s | 217.62 tok/s |
| Engine startup with an empty compile cache | 600.1 s | 265.1 s |
| Engine startup with a reused compile cache | 147.9 s | 125.2 s |

Engine p99 TTFT differed by less than 3% in each matched pair. With an empty
compile cache, peak PyTorch reserved memory was 5,326 MiB at threshold 128
and 5,302 MiB at threshold 0. These results favor threshold 0 for this 1.5B
serving workload, primarily because startup is faster.

Measured at commit `2676603`. The local experiment report is under
`results/qwen15b-mixed-ab-20261218-130540Z/report.html`.

### FP8 projections

The serving path can replace merged Q/K/V, output, and MLP projections with
`Fp8Linear`. It calibrates fixed input scales on a separate prompt set.
Attention, KV storage, and `lm_head` use FP16.

## Known gaps

- Compiling and capturing graph buckets makes startup slow.
- Serving benchmarks run the custom engine before vLLM, so run order effects
  remain unmeasured.
- Concurrency is capped at 32 active requests. Generation uses greedy
  sampling, and prefix KV reuse is unavailable.
