# Benchmark: Qwen3.6-35B-A3B — FreeToken on 1× RTX 3080 vs llama.cpp on 2× RTX 3080

*Same model, same prompts (32K → 64K tokens), same host. One card with FreeToken's expert offload versus two cards with llama.cpp and everything in VRAM.*

---

## Setup

| | FreeToken · 1× RTX 3080 | llama.cpp · 2× RTX 3080 |
|---|---|---|
| Model | `Qwen/Qwen3.6-35B-A3B-FP8` (HF safetensors, 37.5 GB) | `unsloth/Qwen3.6-35B-A3B-GGUF` `UD-IQ4_XS` (16.5 GiB) |
| Where the weights live | 31.4 GB of routed experts in **host RAM**, ~3 GB dense part on the GPU, LRU expert cache fills the rest | all layers on the two GPUs, layer-split (`--tensor-split 1,1`) |
| Engine | FreeToken 0.1.2 in `nvidia/cuda:13.0.2-devel-ubuntu24.04` (see [FreeToken guide](Guide-FreeToken-Qwen3.8-27B-and-MoE-Offload-on-RTX-3080)) | `ghcr.io/ggml-org/llama.cpp:server-cuda` b10615 |
| Flags | `--num-tokens 70000 --kv-reserve-tokens 70000 --max-prefill-length 2048 --memory-ratio 0.8 --max-running-requests 1` | `-c 65536 --parallel 1 -fa on -ctk q8_0 -ctv q8_0 -ngl 99 -t 16` |
| Host | AMD EPYC 7402 (24c/48t), 1 TB RAM, PCIe 4.0 x16 (26 GB/s H2D), Ubuntu 20.04, driver 580 | same |
| Thinking | off (`enable_thinking: false`) | off |

**Method.** Five prompts of random words at 32K, 40K, 48K, 56K and 64K tokens (token counts taken from the server's `usage`), each followed by a 128-token generation with `temperature 0`, streamed. Time-to-first-token (TTFT) is measured client-side and equals prefill time; decode tok/s is `(chunks − 1) / (last − first)`. Host CPU, host RAM, VRAM and GPU utilization were sampled once per second during each request. Every server was warmed with a short request first. Script: [`images/bench_ctx.py`](https://raw.githubusercontent.com/wiki/swanchain/computing-provider/images/bench_ctx.py) — `python3 bench_ctx.py <url> <model> <label> out.json`.

---

## Results

![Qwen3.6-35B-A3B: FreeToken 1×3080 vs llama.cpp 2×3080](images/qwen36-35b-a3b-freetoken-vs-llamacpp.svg)

| Prompt | Prefill tok/s<br>FT / llama | Decode tok/s<br>FT / llama | TTFT s<br>FT / llama | End-to-end tok/s<br>FT / llama | VRAM GB<br>FT / llama | Host CPU %<br>FT / llama |
|---|---|---|---|---|---|---|
| 32K | 1588 / **4860** | 41.9 / **101.2** | 20.6 / **6.7** | 1390 / **4109** | **8.4** / 18.2 | **9.7** / 15.0 |
| 40K | 1577 / **4710** | 40.9 / **97.5** | 25.7 / **8.6** | 1413 / **4106** | **8.4** / 18.2 | **9.7** / 14.3 |
| 48K | 1579 / **4564** | 40.2 / **93.1** | 31.0 / **10.7** | 1437 / **4058** | **8.4** / 18.2 | **9.9** / 12.9 |
| 56K | 1565 / **4415** | 40.0 / **86.1** | 36.3 / **12.9** | 1443 / **3968** | **8.4** / 18.2 | 9.9 / **9.3** |
| 64K | 1552 / **4266** | 39.6 / **83.8** | 41.8 / **15.2** | 1445 / **3886** | **8.4** / 18.2 | 10.0 / **9.6** |

*End-to-end = (prompt + 128 generated tokens) / total wall time. Bold = better.*

### Resource and cost parameters

| | FreeToken · 1× RTX 3080 | llama.cpp · 2× RTX 3080 |
|---|---|---|
| GPUs | **1** | 2 |
| Peak VRAM (all GPUs) | **8.4 GB** | 18.2 GB |
| Extra host RAM | ~35 GB (experts + banks) | **~0** (mmap'd weights, page cache only) |
| Host CPU during requests | ~10 % of 48 threads | ~10–15 % of 48 threads |
| GPU utilization during requests | 96–100 % | 65–75 % per card |
| KV capacity as configured | 70,000 tokens (1.34 GiB; could go higher by shrinking the expert cache) | 65,536 tokens (q8_0; the model's KV is tiny — 10 attention layers × 2 KV heads — so 256K would also fit) |
| Cold start to "ready" | **~9 min** (05:29:47 → 05:38:37: 31 GB expert load from NFS + CUDA-graph capture) | **37 s** (17.7 GB GGUF from NFS) |
| First request after start | ~100 s (Triton JIT), 2 s once cached | 0.3 s |
| Decode scaling with context | flat: 41.9 → 39.6 tok/s (−5 %) | 101 → 84 tok/s (−17 %) |
| GPU-seconds per 64K request (prefill + 128 tok) | 45.0 | 33.5 (16.7 s × 2 GPUs) |
| GPU-hours per 1M generated tokens | 6.9 | **6.0** |
| Cost per 1M generated tokens @ $0.20 / GPU-hour | $1.37 | **$1.20** |
| Energy per 1M generated tokens @ 320 W / GPU | 2.2 kWh | **1.9 kWh** |
| Hardware to buy | 1 GPU + 40 GB RAM headroom | 2 GPUs |

*Cost rows assume single-stream decode at the measured average rate and a $0.20/GPU-hour rental price for an RTX 3080; scale to your own price. Neither engine gained aggregate throughput from a second concurrent request in earlier tests, so single-stream is the realistic figure for both.*

---

## Reading the numbers

- **Two cards with everything in VRAM is 2.3–2.5× faster** on every latency metric: ~3× the prefill rate, ~2.3× the decode rate, and a 64K prompt reaches its first token in 15 s instead of 42 s. This is a 3B-active MoE, so even a 10 GB card is compute-rich for it once the weights are local; FreeToken's decode is bounded by streaming ~6 experts × 40 layers over PCIe per token.
- **FreeToken's numbers are flat across context** because attention is a small part of this hybrid model (10 of 40 layers) and the expert traffic per token doesn't change with prompt length. llama.cpp's decode drops 17 % from 32K to 64K as the growing KV read starts to matter.
- **Per-GPU efficiency is closer than the raw speed suggests**: 45 vs 33.5 GPU-seconds for a 64K request, $1.37 vs $1.20 per million generated tokens. FreeToken spends one GPU, llama.cpp spends two, and llama.cpp only drives each of its cards to ~70 %.
- **FreeToken costs host resources instead**: ~35 GB of RAM and a 9-minute cold start (plus a 100-second first-request JIT). llama.cpp is ready in under a minute with no RAM footprint beyond the page cache.
- **Quantization differs**: FreeToken serves the official FP8 checkpoint; llama.cpp serves a 4-bit dynamic quant. If output quality matters more than speed, that favours FreeToken at this VRAM budget.

## When to pick which

| Choose | If |
|---|---|
| **llama.cpp on 2 GPUs** | you have two cards to spare for this model, want the lowest latency and highest throughput, need fast restarts, or have little free host RAM |
| **FreeToken on 1 GPU** | you have one spare card and plenty of RAM, want to serve the FP8 weights, can tolerate ~40 tok/s and a slow cold start, or want the second card for a different model |

On our 4× RTX 3080 box the second option is what makes a third model possible: Cydonia on GPUs 0–1, Qwen3.8-27B on GPUs 2–3, and a FreeToken MoE on… nothing, because there is no fifth card — which is exactly the trade: FreeToken frees a GPU at the cost of ~2.4× latency.

---

## Raw data

<details><summary>bench_freetoken.json / bench_llamacpp.json (per-prompt records)</summary>

```
freetoken-1gpu   32k ptok 32659 ttft 20.57 prefill 1587.7 decode 41.88 vram 8.36 cpu 9.7  gpu% 99.6
freetoken-1gpu   40k ptok 40600 ttft 25.74 prefill 1577.3 decode 40.86 vram 8.36 cpu 9.7  gpu% 96.1
freetoken-1gpu   48k ptok 48971 ttft 31.02 prefill 1578.7 decode 40.15 vram 8.36 cpu 9.9  gpu% 99.7
freetoken-1gpu   56k ptok 56818 ttft 36.31 prefill 1564.8 decode 39.98 vram 8.36 cpu 9.9  gpu% 97.1
freetoken-1gpu   64k ptok 64889 ttft 41.81 prefill 1552.0 decode 39.62 vram 8.36 cpu 10.0 gpu% 99.9
llamacpp-2gpu    32k ptok 32659 ttft  6.72 prefill 4860.0 decode 101.15 vram 18.17 cpu 15.0 gpu% 67.6
llamacpp-2gpu    40k ptok 40600 ttft  8.62 prefill 4710.0 decode  97.47 vram 18.17 cpu 14.3 gpu% 65.5
llamacpp-2gpu    48k ptok 48971 ttft 10.73 prefill 4563.9 decode  93.09 vram 18.17 cpu 12.9 gpu% 68.3
llamacpp-2gpu    56k ptok 56818 ttft 12.87 prefill 4414.8 decode  86.12 vram 18.17 cpu  9.3 gpu% 70.1
llamacpp-2gpu    64k ptok 64889 ttft 15.21 prefill 4266.2 decode  83.76 vram 18.17 cpu  9.6 gpu% 74.9
```
</details>

---

## See also

- [FreeToken — Qwen3.8-27B and MoE expert offload on RTX 3080](Guide-FreeToken-Qwen3.8-27B-and-MoE-Offload-on-RTX-3080) — how the FreeToken side was set up
- [Qwen3.8-27B (GGUF) on 2× RTX 3080 with llama.cpp](Guide-Qwen3.8-27B-llama.cpp-on-2x-RTX-3080) — the llama.cpp flags and gotchas (KV-cache types, CPU starvation)
