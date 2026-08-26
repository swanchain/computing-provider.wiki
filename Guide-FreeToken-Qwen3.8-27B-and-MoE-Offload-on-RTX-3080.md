# Guide: FreeToken — Qwen3.8-27B and MoE expert offload on RTX 3080

*What happened when we tried to serve Qwen3.8-27B with [FreeToken](https://github.com/FlashML-org/FreeToken) on 10 GB consumer GPUs, why it can't, and the MoE model it does serve at ~40 tok/s on a single card — with the container setup and provider config that make it work.*

---

## TL;DR

| Model | FreeToken on 1× RTX 3080 (10 GB) | Why |
|---|---|---|
| `Qwen/Qwen3.8-27B` (dense) | **No** | Dense models are never offloaded; needs the whole model in VRAM (BF16 54 GB / FP8 27 GB / NVFP4 23 GB). Serve it with llama.cpp instead — [guide](Guide-Qwen3.8-27B-llama.cpp-on-2x-RTX-3080). |
| `deepseek-ai/DeepSeek-V4-Flash-0731` (MoE) | **No** | 166 GB of experts offload fine, but the 9.4 GB of attention + embeddings + shared expert must live on the GPU. Sized for 24 GB cards. |
| `Qwen/Qwen3.6-35B-A3B-FP8` (MoE) | **Yes** — ~40 tok/s decode, ~500 tok/s prefill | 31 GB of experts in host RAM, ~3 GB dense part on the GPU. |

---

## What FreeToken is

FreeToken 0.1.2 (Apache-2.0, FlashML, paper arXiv:2608.16157) is an inference engine for **Mixture-of-Experts** models on consumer GPUs. It keeps routed experts in host RAM and streams the ones each token needs over PCIe into an LRU cache on the GPU, so a model far larger than VRAM can run on one card. It exposes OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) APIs.

What it does **not** do, and what decides whether a model fits:

- **Dense models are not offloaded.** `--moe-backend auto` resolves dense architectures to `fused` = all weights on the GPU. Qwen3.8-27B is dense.
- **Only routed experts are offloaded.** A MoE model's attention layers, embeddings, LM head and shared experts are GPU-resident. Sum those from the safetensors headers before downloading a checkpoint.
- **Single GPU.** `ft serve` runs on one device (selected via `CUDA_VISIBLE_DEVICES`); a second 10 GB card doesn't add capacity.
- **HF safetensors only** (BF16 / FP8 / NVFP4 / MXFP4); GGUF only for Gemma-4. NVFP4 kernels need Blackwell.
- `hybrid` / `cpu` MoE backends (compute misses on the CPU instead of fetching) are **unavailable for FP8 checkpoints** — offload only.

---

## Why Qwen3.8-27B specifically doesn't work

We wanted Qwen3.8-27B on two RTX 3080s. FreeToken's docs list "Qwen3.6 dense 27B" as supported, which looked promising, but:

1. It's dense → `fused` → the whole checkpoint must fit in 10 GB. The smallest formats FreeToken loads are `unsloth/Qwen3.8-27B-NVFP4` at 23.4 GB (mixed precision — `lm_head` and several layers stay FP8, vision tower BF16) and the official FP8 at 27 GB. NVFP4 wouldn't run on Ampere anyway.
2. No multi-GPU, so 2 × 10 GB doesn't help.
3. Multimodal checkpoints are served text-only, so even if it fit we'd lose vision.

The only engine that serves this model on this hardware is llama.cpp with a GGUF quant, which quantizes the embeddings and LM head that vLLM-style checkpoints keep in bf16 — see [Qwen3.8-27B on 2× RTX 3080](Guide-Qwen3.8-27B-llama.cpp-on-2x-RTX-3080).

## Why DeepSeek-V4-Flash doesn't either

Downloaded (167 GB, 74 files, not gated) and checked the tensor headers before serving:

| Part | Size | Lives on |
|---|---|---|
| Routed experts (256/layer × 43 layers, packed 4-bit + E8M0 scales) | 166.7 GB | host RAM |
| Attention / dense layers (FP8) | 6.03 GB | GPU |
| Embeddings + LM head (129k vocab) | 2.25 GB | GPU |
| Shared expert | 1.16 GB | GPU |

9.4 GB GPU-resident on a 10 GB card leaves nothing for the CUDA context, expert cache or KV. This model needs a 24 GB card.

---

## What works: Qwen3.6-35B-A3B-FP8 on one RTX 3080

### Hardware & prerequisites

- 1× RTX 3080 (10 GB) — GPU index 2 on our 4-GPU box
- Host RAM ≥ 40 GB free for the experts (we have 1 TB); PCIe 4.0 x16 (measured 26 GB/s H2D)
- NVIDIA driver ≥ 580 (CUDA 13 wheels), NVIDIA Container Toolkit, Docker
- 38 GB disk for the checkpoint — put it on a big volume, not a 99 %-full root disk

### 1. Run it in a container, not on the host

FreeToken JIT-compiles its own kernels and FlashInfer's on first run. That needs an `nvcc` matching torch's CUDA (13.0) **and** a C++20 compiler (`<source_location>`). On our Ubuntu 20.04 host: gcc 9 fails on C++20, and the pip `nvidia-cuda-nvcc` wheel is 13.3, which the 13.0 headers reject ("CUDA compiler and CUDA toolkit headers are incompatible"). Every bare-metal launch died at CUDA-graph capture. The CUDA devel image has both:

```bash
docker run -d --name freetoken --restart unless-stopped \
  --gpus '"device=2"' --ipc=host --cpu-shares 262144 \
  -p 30002:1919 \
  -v /mnt/data/ccao/models:/models:ro \
  -v /mnt/data/ccao/freetoken/ft-cache:/root/.cache \
  nvidia/cuda:13.0.2-devel-ubuntu24.04 sleep infinity

docker exec freetoken bash -c '
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq && apt-get install -y -qq python3 python3-venv python3-pip curl ninja-build
  python3 -m venv /opt/ft && /opt/ft/bin/pip install -q --upgrade pip
  /opt/ft/bin/pip install -q "freetoken[accel]" ninja
  /opt/ft/bin/ft --version'
```

- `--cpu-shares 262144` — the expert loader and CPU-side scheduling starve on a busy host; give the container scheduler priority.
- `/root/.cache` mount — persists FlashInfer's compiled kernels and the `ft bench bw` profile across container rebuilds.
- Installing to the container's overlay (local disk) took minutes; the same `pip install` into a venv on NFS took 70 minutes.

### 2. Download the checkpoint

```bash
python3 -m venv ~/dlvenv && ~/dlvenv/bin/pip install -q "huggingface_hub[hf_transfer]"
HF_HUB_ENABLE_HF_TRANSFER=1 ~/dlvenv/bin/hf download Qwen/Qwen3.6-35B-A3B-FP8 \
  --local-dir /mnt/data/ccao/models/Qwen/Qwen3.6-35B-A3B-FP8 --max-workers 8
```

37.5 GB. If `huggingface-cli` on the host errors with `X509_V_FLAG_NOTIFY_POLICY`, it's the system Python 3.8 / OpenSSL mismatch — use a 3.12 venv as above.

### 3. Calibrate (optional) and serve

```bash
# One-time bandwidth profile; auto backend selection reads it
docker exec freetoken /opt/ft/bin/ft bench bw --dtype fp8,bf16 --device 0 --cpu-threads 16

docker exec -d freetoken bash -c '/opt/ft/bin/ft serve \
  --model-path /models/Qwen/Qwen3.6-35B-A3B-FP8 \
  --served-model-name Qwen/Qwen3.6-35B-A3B \
  --host 0.0.0.0 --port 1919 \
  --max-running-requests 2 --moe-cpu-threads 16 \
  > /root/serve.log 2>&1'

docker exec freetoken tail -f /root/serve.log
```

> **CLI note (0.1.2):** the flag is `--model-path`, not `--model`, and there is no `--gpu` — pick the GPU with `--gpus` on the container (or `CUDA_VISIBLE_DEVICES`). The docs describe a newer CLI than the released wheel.

Startup takes ~10 minutes: ~8 min to build expert banks (31.4 GB read at 65 MB/s from NFS), then KV allocation and CUDA-graph capture (~2 min, compiles FlashInfer kernels on first run). Ready when the log says:

```
Allocating 8296 tokens for KV cache, K + V = 0.16 GiB
Free memory after initialization: 0.63 GiB
API server is ready to serve on 0.0.0.0:1919
```

The **first request** after startup takes another ~100 s (Triton JIT). After that it's fast.

### 4. Verify

```bash
curl -s http://localhost:30002/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model":"Qwen/Qwen3.6-35B-A3B",
  "messages":[{"role":"user","content":"Write a 300 word essay about the ocean."}],
  "max_tokens":200, "chat_template_kwargs":{"enable_thinking":false}
}' | python3 -c "import json,sys;d=json.load(sys.stdin);print(d['choices'][0]['message']['content'][:200]);print(d['usage'])"
docker exec freetoken grep -o 'gen throughput[^,]*' /root/serve.log | tail -3
```

### 5. Register with the computing-provider

```json
{
  "Qwen/Qwen3.6-35B-A3B": {
    "endpoint": "http://localhost:30002",
    "category": "text-generation",
    "gpu_memory": 9500
  }
}
```

The provider hot-reloads `models.json`, health-checks `GET /v1/models`, and re-registers with Swan Inference. Set the model's concurrency limit to 2 (`--max-running-requests`); more requests queue without adding throughput (see results).

---

## Measured results (warm, RTX 3080, GPU 2)

| Test | Result |
|---|---|
| Decode, single request, 200 tokens | **40 tok/s** wall-clock (engine log: 55–60 tok/s inside the decode loop) |
| Decode, 2 concurrent requests | 38 tok/s aggregate — no scaling; every token's expert fetch shares the same PCIe link |
| Prefill, 1.9k-token prompt | ~500 tok/s (244 tok/s cold) |
| KV cache | 8,296 tokens total — 9 GB of the card is dense weights + expert cache |
| GPU memory | 9.28 GB used, 0.59 GiB free after graph capture |
| Host RAM | +31 GB for the expert banks |
| Cold start / first request | ~10 min / ~100 s |

For comparison, Qwen3.8-27B (dense, llama.cpp, two 3080s) does 35 tok/s. FreeToken gives a 35B MoE on **one** card at the same speed, but with a tiny context window.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ft serve: error: unrecognized arguments: --gpu` | Use `--model-path` and select the GPU with `CUDA_VISIBLE_DEVICES` / `--gpus`. |
| `FileNotFoundError: 'ninja'` at CUDA-graph capture | `pip install ninja` in the same venv (and `apt install ninja-build`). |
| `nvcc: not found` under `site-packages/nvidia/cu13/bin` | No CUDA toolkit. Use the `nvidia/cuda:13.0.2-devel` container rather than pip `nvidia-cuda-nvcc` (version mismatch). |
| `#error "CUDA compiler and CUDA toolkit headers are incompatible"` | `nvcc` minor version ≠ torch's CUDA headers. Same fix. |
| `fatal error: source_location: No such file or directory` | Host gcc < 11. Same fix. |
| `PCIe gather bench failed … CUDA_HOME` in `ft bench bw` | Set `CUDA_HOME` to the toolkit dir (in the container: `/usr/local/cuda`). |
| First request takes minutes | Expected once per start (Triton JIT). Warm it with a throwaway request before enabling the model. |
| 2 concurrent requests no faster than 1 | Expected — PCIe-bound expert streaming. Use `--max-running-requests 1–2`. |

---

## See also

- [Qwen3.8-27B (GGUF) on 2× RTX 3080 with llama.cpp](Guide-Qwen3.8-27B-llama.cpp-on-2x-RTX-3080) — how we actually serve Qwen3.8-27B
- [Cydonia 24B v4.3 (AWQ) on 4× RTX 3080](Guide-Cydonia-24B-AWQ-on-4x-RTX-3080)
- [Configuration](Configuration) — `models.json` / `config.toml` reference
