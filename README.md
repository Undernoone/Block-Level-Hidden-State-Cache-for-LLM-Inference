# Block-Level Hidden State Cache for LLM Inference

Can an inference engine sample the first output token of a repeated prompt without running the final prefill block again?

This project extends native prefix caching in **vLLM** and **SGLang**. It saves the final hidden state and the occupied KV slots of the last page. On an eligible repeat, the engine restores those slots and passes the saved state to the LM head. Each request still gets its own sampling step.

> **Single-GPU research prototype.** On an RTX 5090 with Qwen3-8B, SGLang's median time to first text fell from **71.79 ms to 22.98 ms** at concurrency 32 with a fully prewarmed prompt pool. Under the same workload, vLLM throughput fell by **3.69%**. Output differences remain unresolved. Use this prototype for offline evaluation only.

## Who should try it?

| Audience | Useful workload |
|---|---|
| Inference engine developers | Study residual prefill work, KV restoration, and batches with both hits and misses. |
| Evaluation teams | Run the same input repeatedly while retaining independent sampling. |
| Single-tenant serving teams | Evaluate a small set of recurring prompts against a local traffic replay. |

Start by measuring how often the **entire token sequence** repeats after applying the chat template. A shared system message followed by different questions can benefit from native prefix caching, but it does not qualify for this additional cache. Appending a conversation turn also changes the key.

## How much faster is it?

These results compare native and adaptive execution at concurrency 32. All requests came from a pool of 32 prewarmed prompts.

| Engine | First text P50 (ms) | First text P95 (ms) | Throughput (requests/s) |
|---|---:|---:|---:|
| SGLang | 71.79 → **22.98** | 73.68 → **42.10** | 96.91 → **106.85** |
| vLLM | 74.27 → 74.18 | 75.41 → 78.80 | 96.01 → 92.47 |

### How repetition affects latency

The table shows the percentage reduction in median time to first text relative to native execution. **Positive means faster. Negative means slower.** C denotes client concurrency.

| Hot request share | vLLM C=8 | vLLM C=32 | SGLang C=8 | SGLang C=32 |
|---:|---:|---:|---:|---:|
| 0% | −14.65% | −6.22% | −2.15% | +1.11% |
| 25% | −11.50% | −2.52% | −0.98% | −2.34% |
| 50% | −13.83% | −1.45% | −3.99% | +1.11% |
| 75% | +14.61% | +12.78% | +23.61% | +7.56% |
| 100% | +18.63% | +0.13% | +50.99% | +67.99% |

Hot request share is the fraction of requests drawn from the prewarmed pool. Actual hits depend on admission, native KV availability, and scheduling. The client measures elapsed time until the first nonempty streamed text fragment, including queueing and transport. This can differ from server-side time to first token.

## What changes compared with native prefix caching?

| Stage | Native engine | Additional behavior |
|---|---|---|
| Storage | Retains reusable prefix KV pages | Saves the final normalized hidden state and occupied KV slots of the last page |
| Repeated prompt | May still run the tail forward pass | Restores eligible tails and sends saved states to the LM head |
| Mixed batch | Runs the scheduled rows | Compacts rows that still need computation and restores the original order |
| Sampling and decode | Uses the engine's sampler and decode path | Keeps both paths unchanged |
| Eviction | Manages physical KV blocks | Maintains a separate 64-entry LRU cache |

The **always-on** variant stores every eligible prompt. The **adaptive** variant tracks up to 512 recent keys and admits a prompt on its second occurrence. SGLang enables restoration when at least 75% of actual batch rows hit. vLLM requires a full hit and at most eight rows. Client concurrency of 32 can still produce small engine batches. These thresholds are experimental.

At concurrency 32 with 100% hot requests, always-on SGLang measured 26.66 ms P50, 41.86 ms P95, and 106.69 requests/s. The adaptive policy reduced P50 further, increased P95 slightly, and delivered similar throughput.

## Experiments

The two main sweeps covered **120 configuration runs and 9,600 timed requests**, excluding warmup and [earlier pilot experiments](pilot/RESULTS.md). Some configurations appear in both sweeps.

| Sweep | Design | Runs | Timed requests |
|---|---|---:|---:|
| [Mixed batches](mixed/) | 2 engines × 2 variants × 2 concurrency levels × 5 hot shares | 40 | 3,200 |
| [Adaptive policy](adaptive/) | 2 engines × 4 runs × 2 concurrency levels × 5 hot shares | 80 | 6,400 |

Each configuration used four rounds of 8 or 32 requests, temperature 0, and at most 16 generated tokens. Inputs came from filtered first-turn questions in [LMSYS Chatbot Arena Conversations](https://huggingface.co/datasets/lmsys/chatbot_arena_conversations). The hot pool deliberately uses prompts aligned to 16-token pages. The traffic mix does not reproduce production arrival times.

### Test environment

| Component | Configuration |
|---|---|
| Serving | One NVIDIA GeForce RTX 5090, 32 GB, driver 580.142, Linux |
| Local checks | RTX 4060 Laptop GPU for KV layout and mixed-batch reordering tests |
| Model | Qwen3-8B, BF16, tensor parallel size 1, context limit 4,608 tokens |
| Engines | vLLM 0.21.0 and SGLang 0.5.12 in separate Python 3.12 environments, PyTorch 2.11.0 |
| Execution | Triton attention, 16-token pages, CUDA graphs disabled, GPU memory fraction 0.82 |

### Output agreement

Each cell counts responses whose generated text differed from the first native run, out of 800 requests per engine and variant.

| Engine | Native repeat | Always-on | Adaptive |
|---|---:|---:|---:|
| vLLM | 5 | 47 | 47 |
| SGLang | 8 | 53 | 34 |

Both modified paths produced more differences than the native repeat. Text hashes detect output changes but cannot identify their cause. The next checks will compare KV tensors, hidden states, logits, and sampled tokens under identical batching.

## Quick start

### Choose hardware and weights

The policy test requires only Python 3. Layout tests require a CUDA-capable GPU and compatible PyTorch. Neither test downloads weights. For the full benchmark, use the tested 32 GB configuration. Minimum VRAM for that benchmark has not been established.

| Example GPU | Suggested weights | Hidden size | Approx. BF16 weights | Status |
|---|---|---:|---:|---|
| RTX 4060, 8 GB | [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | 1,024 | 1.2 GB | Suggested for debugging |
| RTX 4070 / 4080, 12–16 GB | [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | 2,048 | 3.4 GB | Untested |
| RTX 3090 / 4090, 24 GB | [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | 2,560 | 8 GB | Untested |
| RTX 5090, 32 GB | [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | 4,096 | 16 GB | Full benchmark |

Weight estimates exclude KV storage, temporary tensors, and runtime allocations. The cache reads the hidden dimension from model output. For another model, change the launch arguments and tokenizer paths, regenerate the inputs, and verify the model interface and KV layout.

### 1. Run local checks

Run from the repository root. The last two commands require CUDA-enabled PyTorch.

~~~bash
python adaptive/test_policy.py
python mixed/test_mix.py
python pilot/test_restore.py
~~~

### 2. Prepare a Linux host

We recommend a dedicated GPU, at least 32 GB of system RAM, and 100 GB of free disk space. The example uses uv and Python 3.12. Choose CUDA packages compatible with your driver.

~~~bash
for env in vllm-env sglang-env tools; do
    uv venv --python 3.12 "$env"
done
uv pip install --python vllm-env/bin/python vllm==0.21.0 transformers==4.57.6
uv pip install --python sglang-env/bin/python 'sglang[all]==0.5.12' transformers==5.6.0
uv pip install --python tools/bin/python pyarrow huggingface_hub
tools/bin/hf download Qwen/Qwen3-8B --local-dir models/Qwen3-8B
~~~

Download the training Parquet file from the dataset linked above. Follow the [dataset notes](arena/README.md) to verify the checksum. Save it as `arena.32401.parquet` in the repository root and keep only one file matching `arena.*.parquet`. Raw conversations and weights are excluded.

~~~bash
vllm-env/bin/python arena/prep.py
vllm-env/bin/python arena/trace512.py
~~~

### 3. Run the comparison

Ensure that `python`, `curl`, and `timeout` are available and ports 18001 and 18002 are free. The script starts each server on localhost and stops it after the run. Back up previous results before rerunning because the scripts overwrite logs and output files.

~~~bash
bash adaptive/run.sh > adaptive/job.log 2>&1
python adaptive/report.py > adaptive/report.txt
~~~

Report columns are engine, variant, concurrency, hot share, percentage changes in P50, P95 and throughput, then output mismatch count. The script reports raw changes, so **negative latency changes mean faster execution**. The table above uses the opposite sign to show reductions. Run `bash mixed/run.sh` separately for the earlier sweep.

## How restoration works

Consider a 32-token prompt with 16-token pages. The engine retains the first page and schedules tokens 17–32 for prefill. If the complete prompt matches a saved entry and the slots are compatible, the cache restores the KV values for tokens 17–32 into the newly assigned slots. The LM head uses the saved hidden state of token 32 to compute the next-token distribution. Decode steps can then attend to the full history.

The implementation stores one tail record per complete prompt. It does not independently cache the hidden state of every intermediate block.

## Limitations

- **Memory overhead.** Each Qwen3-8B final hidden state takes about 8 KiB. At 64 entries, hidden states occupy about 0.5 MiB and tail KV can occupy up to 144 MiB. Batch assembly, indexing, and allocator overhead add to the peak.
- **Low repetition.** Key construction, lookup, and history tracking cost time even when the policy falls back to native execution. Individual costs have yet to be profiled.
- **Compatibility.** The hooks depend on specific framework versions. Tests covered one trusted tenant and one text model on a single GPU. Tenant isolation, LoRA, quantization, CUDA graphs, multi-GPU execution, and long outputs remain untested.
- **Evidence.** Runs used a fixed order without randomized repetitions or confidence intervals. Output divergence remains unexplained. The measurements do not establish numerical equivalence or production performance.

## Future work

- [ ] Reproduce output differences with fixed batches and sampling settings, then locate the first divergent tensor.
- [ ] Add a circuit breaker that bypasses cache management during sustained low benefit and periodically probes for recovery.
- [ ] Evaluate tensor parallelism across GPUs. Compare local hidden-state reads with cross-device gathers and verify that cache indexing and invalidation remain consistent.
- [ ] Review architectural differences and cache reuse assumptions in protein language models. No experiments have been conducted in this area.


