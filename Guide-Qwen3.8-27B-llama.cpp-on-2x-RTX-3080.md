# Guide: Qwen3.8-27B (GGUF) on 2× RTX 3080 with llama.cpp

*Serve a 27B dense vision-language model on two consumer 10 GB GPUs with llama.cpp and Unsloth's dynamic 4-bit GGUF — 64K context, image input, ~35 tok/s — alongside another model on the remaining GPUs.*

---

## What you get

| | |
|---|---|
| Model (marketplace ID) | `Qwen/Qwen3.8-27B` |
| Weights served | [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) — `UD-Q4_K_S` (14.3 GiB) + `mmproj-BF16.gguf` (0.9 GiB) |
| Base model | `Qwen/Qwen3.8-27B` — dense hybrid (48 Gated-DeltaNet + 16 attention layers), native vision, thinking mode |
| Serving engine | llama.cpp `llama-server` (`ghcr.io/ggml-org/llama.cpp:server-cuda`), OpenAI-compatible on `:30001` |
| Context window | **65536** tokens (q8_0 KV cache), single slot |
| Speed | ~35 tok/s decode, ~1.2–1.7k tok/s prefill, ~15 s per 1280×960 image (CPU encoder) |

> **Why llama.cpp and not vLLM/SGLang?** Every vLLM-compatible 4-bit checkpoint of this model is **17.6–21 GB** — the 248k-token vocabulary keeps embeddings + `lm_head` in bf16 and the vision tower is unquantized. That does not fit two 10 GB cards even at TP=2. NVFP4 builds need Blackwell. GGUF quantizes everything, so `UD-Q4_K_S` at 14.3 GiB fits with room for KV cache. The cost is llama.cpp's layer-split (not tensor-parallel): you get single-card speed and one request at a time.

---

## Hardware & prerequisites

- **2× NVIDIA RTX 3080 (10 GB)** dedicated to this model. On our 4-GPU box the other two cards run Cydonia — see [the 2-GPU variant](Guide-Cydonia-24B-AWQ-on-4x-RTX-3080#variant-2-gpus-tp2-44k-context).
- NVIDIA driver + **NVIDIA Container Toolkit** + Docker
- ~16 GB free disk for the weights (check `df -h ~` first — a 99 % full root disk will bite you)
- Idle CPU cores: llama.cpp drives the GPUs from CPU threads and the vision encoder runs on the CPU here (see gotchas)

---

## 1. Download the weights

```bash
mkdir -p ~/.swan/models/unsloth/Qwen3.8-27B-GGUF
cd ~/.swan/models/unsloth/Qwen3.8-27B-GGUF
curl -L -C - -O https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-Q4_K_S.gguf
curl -L -C - -O https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/mmproj-BF16.gguf
```

Quant options from the same repo, if you need to trade size for quality: `UD-IQ4_XS` 13.3 GiB, `UD-Q4_K_S` 14.3 GiB (used here), `UD-Q4_K_M` 15.3 GiB, `UD-Q4_K_XL` 16.4 GiB. Anything ≥ Q4_K_M leaves too little KV room on 20 GB.

---

## 2. Start llama-server on the two GPUs

```bash
docker pull ghcr.io/ggml-org/llama.cpp:server-cuda

docker run -d --init --name llama-qwen38 --restart unless-stopped \
  --gpus '"device=2,3"' --cpu-shares 262144 \
  -p 30001:8080 \
  -v ~/.swan/models/unsloth/Qwen3.8-27B-GGUF:/models \
  ghcr.io/ggml-org/llama.cpp:server-cuda \
  -m /models/Qwen3.8-27B-UD-Q4_K_S.gguf \
  --mmproj /models/mmproj-BF16.gguf --no-mmproj-offload \
  --alias Qwen/Qwen3.8-27B \
  --host 0.0.0.0 --port 8080 \
  -ngl 99 --tensor-split 11,9 \
  -c 65536 --parallel 1 \
  -t 16 -tb 16 \
  -fa on -ctk q8_0 -ctv q8_0 \
  --jinja --chat-template-kwargs '{"enable_thinking":false}' \
  --temp 0.7 --top-p 0.8 --top-k 20 --presence-penalty 1.5
```

Why each flag matters on this box:

- **`--gpus '"device=2,3"'`** — pin to the two cards reserved for this model. Change the indices to match `nvidia-smi`.
- **`-ngl 99 --tensor-split 11,9`** — all layers on GPU, split 55/45. The first card also holds the compute buffers, so giving it slightly more layers balances the two cards to ~9.3 / 8.7 GB.
- **`-c 65536 --parallel 1`** — one 64K slot. `--parallel N` divides the context between slots (`-c 32768 --parallel 2` = two 16K slots), so keep it at 1 unless you want short-context concurrency. 96K starts but OOMs on compute buffers; 128K OOMs on load.
- **`-fa on -ctk q8_0 -ctv q8_0`** — flash attention with a q8_0 KV cache. **Both K and V must be the same type, and not q4_0** — see gotchas.
- **`--mmproj … --no-mmproj-offload`** — enables image input; the 0.9 GB vision projector does not fit on the GPU next to a 64K cache, so it runs on the CPU (`-t 16` threads). Drop both flags for a text-only server and reclaim the CPU.
- **`--jinja --chat-template-kwargs '{"enable_thinking":false}'`** — thinking **off by default**. Swan Inference strips `reasoning_content` from responses ([swan-inference#454](https://github.com/swanchain/swan-inference/issues/454)) but still bills the tokens, so leaving thinking on charges customers for text they never see. Clients can opt in per request with `"chat_template_kwargs": {"enable_thinking": true}`.
- **`--temp 0.7 --top-p 0.8 --top-k 20 --presence-penalty 1.5`** — Qwen's recommended non-thinking sampling defaults.
- **`--cpu-shares 262144` and `-t 16 -tb 16`** — see the CPU gotcha below.
- **`--init`** — reaps the process cleanly. Without it a hung `llama-server` became an unkillable zombie that pinned its GPU memory.

Wait for the model to load (~1 min from local disk):

```bash
docker logs -f llama-qwen38 2>&1 | grep -E "n_ctx_slot|listening on|out of memory"
```

You should see `n_slots = 1, n_ctx_slot = 65536` and `listening on http://0.0.0.0:8080`, and no `out of memory` / `failed to allocate` lines. A server can print `listening on` **after** an allocation failure and then crash on the first request, so grep for both.

---

## 3. Gotchas that cost us hours

### Quantized KV cache silently moves attention to the CPU

With `-ctk q8_0 -ctv q4_0` (the mixed setting many guides recommend) llama.cpp's CUDA flash-attention has no kernel for the combination and falls back to the CPU. Decode looked normal (~25 tok/s) but **prefill ran at 50 tok/s** — a 17K-token prompt took 6 minutes — with the GPUs at 0 %. Uniform `q8_0`/`q8_0` or `f16` gives 1,200–1,700 tok/s. Always measure prefill, not just decode.

### A busy host CPU starves llama.cpp completely

llama.cpp launches every GPU kernel from CPU threads. On a host whose cores were saturated by other containers (load average ~110 on 48 cores) the server produced **0.5 tok/s**; vLLM on the same box dropped to ~3 tok/s. Fixes, in order:

1. Find and stop the CPU hogs (`docker stats`, `top`). In our case it was ~90 leaked sandbox containers.
2. Give the inference containers a much larger scheduler weight: `--cpu-shares 262144` (default is 1024). This alone took llama.cpp from 0.5 to ~22 tok/s under load and vLLM from 3 to 20 tok/s.
3. Cap llama.cpp's thread count (`-t`/`-tb`) — 24 spinning threads on a starved host is worse than 4.

### The vision projector needs ~1 GB of VRAM or a CPU

`--mmproj` on the GPU OOMs at 64K context on a 10 GB card (`GGML_ASSERT(buffer) failed` in `clip_init`). Either lower `-c` to ≈ 40K, or keep the context and use `--no-mmproj-offload`. On the CPU a 1280×960 image encodes in ~15 s with 16 threads (23 s with 8).

### `docker rm -f` can take minutes

Stopping the container while the GPU is busy can hang `docker rm -f` past 90 s. Loop until it succeeds before re-running with the same name:

```bash
until timeout 120 docker rm -f llama-qwen38; do sleep 5; done
```

---

## 4. Verify it works

```bash
# Text
curl -s http://localhost:30001/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model":"Qwen/Qwen3.8-27B",
  "messages":[{"role":"user","content":"Count from 1 to 40 separated by commas."}],
  "max_tokens":80
}' | python3 -c "import json,sys;d=json.load(sys.stdin);t=d['timings'];print(round(t['prompt_per_second']),'prompt tok/s',round(t['predicted_per_second'],1),'gen tok/s')"

# Thinking opt-in (reasoning comes back in message.reasoning_content)
curl -s http://localhost:30001/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model":"Qwen/Qwen3.8-27B",
  "messages":[{"role":"user","content":"What is 17*23?"}],
  "max_tokens":300, "chat_template_kwargs":{"enable_thinking":true}
}' | python3 -c "import json,sys;m=json.load(sys.stdin)['choices'][0]['message'];print(m['content']);print('reasoning:',m.get('reasoning_content','')[:80])"
```

For an image test send a `data:image/png;base64,…` URL in an `image_url` content part; a 64×64 solid colour should come back with the colour name in ~1 s.

Expected: ~1,200+ prompt tok/s and ~35 gen tok/s on an idle host. If prompt speed is two digits, re-read the KV-cache gotcha.

---

## 5. Register it with the computing-provider

Add an entry to `models.json` — the provider watches the file and hot-reloads:

```json
{
  "Qwen/Qwen3.8-27B": {
    "endpoint": "http://localhost:30001",
    "category": "text-generation",
    "gpu_memory": 16000
  }
}
```

The provider health-checks `GET /v1/models`, marks the model healthy, and re-registers with Swan Inference including the new model. Confirm:

```bash
curl -s http://localhost:<API.Port>/api/v1/computing/inference/health | python3 -m json.tool | grep -A3 '"Qwen/Qwen3.8-27B"'
```

Set the model's concurrency limit to 1 in the provider (`POST /api/v1/computing/inference/concurrency/model/Qwen%2FQwen3.8-27B`) — llama.cpp has a single slot, so a second request queues rather than runs.

---

## Sharing the box: our 4× RTX 3080 layout

| GPUs | Model | Engine | Context | Speed | Port |
|---|---|---|---|---|---|
| 0–1 | `TheDrummer/Cydonia-24B-v4.3` | vLLM, AWQ, TP=2 | 44K | ~30 tok/s | 30000 |
| 2–3 | `Qwen/Qwen3.8-27B` | llama.cpp, UD-Q4_K_S | 64K | ~35 tok/s | 30001 |

Cydonia moved from four cards (131K) to two: its 14 GB of AWQ weights leave ~1.8 GB of KV per card, which is 48K tokens of fp8 cache — 44K is the safe `--max-model-len`. Both containers carry `--cpu-shares 262144` for the reason above.

---

## Alternative for MoE models: FreeToken

For **MoE** models (not this one) [FreeToken](https://github.com/FlashML-org/FreeToken) can serve a model far larger than VRAM by keeping routed experts in host RAM and streaming them over PCIe: `Qwen/Qwen3.6-35B-A3B-FP8` ran on **one** RTX 3080 at ~40 tok/s decode, ~500 tok/s prefill (8K KV only). Two things to know:

- Dense models are never offloaded, and neither are a MoE model's attention/embeddings/shared expert — DeepSeek-V4-Flash's 9.4 GB of non-expert weights do not fit a 10 GB card.
- Its kernels JIT-compile on first run and need `nvcc` matching torch's CUDA plus a C++20 compiler. On Ubuntu 20.04 hosts run it in a container:

```bash
docker run -d --name freetoken --restart unless-stopped --gpus '"device=2"' --ipc=host \
  --cpu-shares 262144 -p 30002:1919 -v /path/to/models:/models:ro \
  nvidia/cuda:13.0.2-devel-ubuntu24.04 sleep infinity
docker exec freetoken bash -c 'apt-get update -qq && apt-get install -y -qq python3-venv ninja-build \
  && python3 -m venv /opt/ft && /opt/ft/bin/pip install -q "freetoken[accel]" ninja'
docker exec -d freetoken /opt/ft/bin/ft serve --model-path /models/Qwen/Qwen3.6-35B-A3B-FP8 \
  --served-model-name Qwen/Qwen3.6-35B-A3B --host 0.0.0.0 --port 1919 --max-running-requests 2
```

First start takes ~10 min (expert load + CUDA-graph capture) and the first request another ~100 s (Triton JIT). `ft serve` 0.1.2 selects the GPU via `CUDA_VISIBLE_DEVICES` / `--gpus`, not a `--gpu` flag.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| Prompt processing at 20–60 tok/s, GPUs idle | Mixed or `q4_0` KV cache → CPU fallback. Use `-ctk q8_0 -ctv q8_0` (or `f16`). |
| Generation at < 2 tok/s, GPUs idle | Host CPU saturated. Stop the hogs, add `--cpu-shares 262144`, lower `-t`. |
| `GGML_ASSERT(buffer) failed` in `clip_init` | Vision projector doesn't fit. Add `--no-mmproj-offload` or lower `-c`. |
| `failed to allocate compute buffers` / `out of memory` at start | Context too large for the split. Lower `-c`, or shift `--tensor-split` toward the card that OOMed's neighbour. |
| Image requests return an error, text works | Server started without `--mmproj`. |
| Customers billed for tokens they can't see | Thinking is on. Add `--chat-template-kwargs '{"enable_thinking":false}'`. |
| `docker rm -f` hangs / "container is zombie" | Wait and retry in a loop; start new containers with `--init`. |

---

## See also

- [Cydonia 24B v4.3 (AWQ) on 4× RTX 3080](Guide-Cydonia-24B-AWQ-on-4x-RTX-3080) — the vLLM half of this box
- [Inference Mode](Inference-Mode) — running the provider
- [Configuration](Configuration) — `models.json` / `config.toml` reference
- [Troubleshooting](Troubleshooting)
