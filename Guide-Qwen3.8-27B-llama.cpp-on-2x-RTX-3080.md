# Guide: Qwen3.8-27B (GGUF) on 2× RTX 3080 with llama.cpp

*Serve a 27B dense vision-language model on two consumer 10 GB GPUs with llama.cpp and Unsloth's dynamic 4-bit GGUF — two 32K slots, image input, ~31 tok/s and up to ~200 tok/s on text it can draft from — alongside another model on the remaining GPUs.*

---

## What you get

| | |
|---|---|
| Model (marketplace ID) | `Qwen/Qwen3.8-27B` |
| Weights served | [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) — `UD-Q4_K_S` (14.3 GiB) + `mmproj-BF16.gguf` (0.9 GiB) |
| Base model | `Qwen/Qwen3.8-27B` — dense hybrid (48 Gated-DeltaNet + 16 attention layers), native vision, thinking mode |
| Serving engine | llama.cpp `llama-server` (`ghcr.io/ggml-org/llama.cpp:server-cuda`), OpenAI-compatible on `:30001` |
| Context window | **65536** tokens (q8_0 KV cache) split into **two 32K slots**; **32768 declared** — a slot, not the total. See [why](#one-slot-plus-long-prompts--a-deregistration-loop) |
| Speed | ~31 tok/s decode, ~200 tok/s where n-gram drafting hits ([speculative decoding](#speculative-decoding-free-throughput-on-repeated-text)), ~1.2–1.7k tok/s prefill, ~15 s per 1280×960 image (CPU encoder) |

> **Why llama.cpp and not vLLM/SGLang?** Every vLLM-compatible 4-bit checkpoint of this model is **17.6–21 GB** — the 248k-token vocabulary keeps embeddings + `lm_head` in bf16 and the vision tower is unquantized. That does not fit two 10 GB cards even at TP=2. NVFP4 builds need Blackwell. GGUF quantizes everything, so `UD-Q4_K_S` at 14.3 GiB fits with room for KV cache. The cost is llama.cpp's layer-split (not tensor-parallel): you get single-card speed, and only as many concurrent requests as you give it slots.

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
  -c 65536 --parallel 2 \
  -t 16 -tb 16 \
  -fa on -ctk q8_0 -ctv q8_0 \
  --jinja --chat-template-kwargs '{"enable_thinking":false}' \
  --temp 0.7 --top-p 0.8 --top-k 20 --presence-penalty 1.5 \
  --spec-type ngram-mod
```

Why each flag matters on this box:

- **`--gpus '"device=2,3"'`** — pin to the two cards reserved for this model. Change the indices to match `nvidia-smi`.
- **`-ngl 99 --tensor-split 11,9`** — all layers on GPU, split 55/45. The first card also holds the compute buffers, so giving it slightly more layers balances the two cards to ~9.3 / 8.7 GB.
- **`-c 65536 --parallel 2`** — `-c` is the *total* context, divided between slots, so this is two 32K slots rather than one 64K one. Two is the minimum that keeps a health check answerable while a long request is generating; see the deregistration gotcha below. 96K total starts but OOMs on compute buffers; 128K OOMs on load.
- **`-fa on -ctk q8_0 -ctv q8_0`** — flash attention with a q8_0 KV cache. **Both K and V must be the same type, and not q4_0** — see gotchas.
- **`--mmproj … --no-mmproj-offload`** — enables image input; the 0.9 GB vision projector does not fit on the GPU next to a 64K cache, so it runs on the CPU (`-t 16` threads). Drop both flags for a text-only server and reclaim the CPU.
- **`--jinja --chat-template-kwargs '{"enable_thinking":false}'`** — thinking **off by default**. Reasoning tokens are billed but are stripped from the response before the customer sees them, so leaving thinking on charges them for text they never receive. Clients can opt in per request with `"chat_template_kwargs": {"enable_thinking": true}`. Keep the single quotes: if you move this command into a shell script, unquoted `{"enable_thinking":false}` loses its quotes to the shell and the server exits on a usage error.
- **`--temp 0.7 --top-p 0.8 --top-k 20 --presence-penalty 1.5`** — Qwen's recommended non-thinking sampling defaults.
- **`--cpu-shares 262144` and `-t 16 -tb 16`** — see the CPU gotcha below.
- **`--spec-type ngram-mod`** — n-gram speculative decoding. Free throughput on any answer that quotes its input; see [below](#speculative-decoding-free-throughput-on-repeated-text).
- **`--init`** — reaps the process cleanly. Without it a hung `llama-server` became an unkillable zombie that pinned its GPU memory.

Wait for the model to load (~1 min from local disk):

```bash
docker logs -f llama-qwen38 2>&1 | grep -E "n_ctx_slot|listening on|out of memory"
```

You should see `n_slots = 2, n_ctx_slot = 32768` and `listening on http://0.0.0.0:8080`, and no `out of memory` / `failed to allocate` lines. A server can print `listening on` **after** an allocation failure and then crash on the first request, so grep for both.

---

## 3. Gotchas that cost us hours

### One slot plus long prompts = a deregistration loop

This is the failure that cost the most, because it looked like a network problem.
The model kept dropping out of routing and coming back a few minutes later, with
`context deadline exceeded` on the provider's health check each time.

The cause was entirely local. The provider health-checks each model on a timer,
and `llama-server` answers that check out of the same slot pool it serves traffic
from. With `--parallel 1` and a 64K window advertised, one 30K-token request held
the only slot for around three minutes. The health check queued behind it, hit its
30 s timeout, and after three consecutive failures the provider deregistered the
model. Traffic then stopped, the slot freed, the model went healthy and
re-registered — and the next long prompt started the cycle over.

Two changes fix it:

- **`--parallel 2`** so a health check has a slot to answer from while a long
  request is still generating. Check latency went from a 30 s timeout to under
  5 ms alongside a running 30K-token request. This is the fix that matters.
- **Declare a window that matches one slot, not `-c`.** `-c 65536 --parallel 2`
  means *no single request can ever have 64K* — the server rejects anything over
  32768 with a 400. Advertising the `-c` total is a straightforward
  misdeclaration, so `models.json` carries `"context_length": 32768`.

Prefill is not the problem it looks like: a 30,021-token prompt prefills at
~1,750 tok/s and completes in 17 s. What took three minutes in the original
incident was *generation*, and generation no longer blocks the health check now
that there is a second slot.

Going further (`--parallel 4`, 16K slots) trades long-context capability for
concurrency this box has no spare compute to use — layer-split llama.cpp serves a
second request at roughly half speed rather than truly in parallel.

### Speculative decoding: free throughput on repeated text

`--spec-type ngram-mod` drafts continuations from n-grams already present in the
context and verifies them in a single batch. No draft model, no extra VRAM, and
output is unchanged — drafting only accepts tokens the full model would have
produced anyway (we diffed them; byte-identical).

Measured here, same prompts before and after:

| Workload | Baseline | `--spec-type ngram-mod` |
|---|---|---|
| Reproduce a document already in context (warm cache) | 31.7 tok/s | **198.9 tok/s** |
| Same, cold cache | 16.8 tok/s | 26.4 tok/s |
| Ordinary chat (nothing to draft from) | 31.5 tok/s | 31.7 tok/s |

Chat is unchanged because there is nothing to draft from; the win lands on
summarising, editing, RAG and code review — anything whose answer quotes its
input. `--spec-type` also accepts `ngram-simple` and `ngram-map-k4v`; `ngram-mod`
was the fastest of the three on this box. Confirm it is live:

```bash
docker logs llama-qwen38 2>&1 | grep 'draft acceptance'
```

> **`-lcd` / `--lookup-cache-dynamic` does nothing on this build.** The flag is
> accepted without complaint, but the server binary contains no lookup-cache code
> at all (`strings … | grep -c ngram_cache` returns 0), so a run with it looks
> configured and performs exactly like a run without it. `--spec-type` is the
> switch that works.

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

Expected: ~1,200+ prompt tok/s and ~31 gen tok/s on an idle host — far higher on a prompt whose answer repeats the input, where n-gram drafting takes over. If prompt speed is two digits, re-read the KV-cache gotcha.

---

## 5. Register it with the computing-provider

Add an entry to `models.json` — the provider watches the file and hot-reloads:

```json
{
  "Qwen/Qwen3.8-27B": {
    "endpoint": "http://localhost:30001",
    "category": "text-generation",
    "gpu_memory": 16000,
    "context_length": 32768
  }
}
```

The provider health-checks `GET /v1/models`, marks the model healthy, and re-registers with Swan Inference including the new model. Confirm:

```bash
curl -s http://localhost:<API.Port>/api/v1/computing/inference/health | python3 -m json.tool | grep -A3 '"Qwen/Qwen3.8-27B"'
```

`context_length` is the window declared to the marketplace. Set it to one **slot** (`-c` ÷ `--parallel`), not to `-c` — see the deregistration gotcha above. Match the provider's per-model concurrency limit to your slot count (`POST /api/v1/computing/inference/concurrency/model/Qwen%2FQwen3.8-27B` with `2`); beyond that, requests queue rather than run.

---

## Sharing the box: our 4× RTX 3080 layout

| GPUs | Model | Engine | Context | Speed | Port |
|---|---|---|---|---|---|
| 0–1 | `zai-org/GLM-4.7-Flash` | llama.cpp, IQ4_XS | 2 × 32K | ~120 tok/s | 30000 |
| 2–3 | `Qwen/Qwen3.8-27B` | llama.cpp, UD-Q4_K_S | 2 × 32K | ~31 tok/s | 30001 |

GPUs 0–1 previously ran `TheDrummer/Cydonia-24B-v4.3` under vLLM (AWQ, TP=2, 44K — its 14 GB of AWQ weights leave ~1.8 GB of KV per card, so 44K is the safe `--max-model-len`). It was displaced by [GLM-4.7-Flash](Guide-GLM-4.7-Flash-llama.cpp-on-2x-RTX-3080); all three do not fit, needing ~45 GiB of weights against 40 GB of VRAM. Both containers carry `--cpu-shares 262144` for the reason above.

---

## Alternative for MoE models: FreeToken

FreeToken cannot serve this (dense) model, but for MoE models it runs a 35B-A3B on a single RTX 3080 at ~40 tok/s by streaming experts from host RAM. See [FreeToken — Qwen3.8-27B and MoE expert offload on RTX 3080](Guide-FreeToken-Qwen3.8-27B-and-MoE-Offload-on-RTX-3080).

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
| Model repeatedly deregisters and recovers; health check logs `context deadline exceeded` | A long request is holding the only slot. Use `--parallel 2`. |
| `request (N tokens) exceeds the available context size` | You declared `-c` rather than one slot. Declared `context_length` must be `-c` ÷ `--parallel`. |
| Container restart-loops, logs end at `to show complete usage, run with -h` | A malformed argument. If you moved the command into a shell script, single-quote the chat-template JSON — bare `{"enable_thinking":false}` loses its quotes to the shell. |

---

## See also

- [Cydonia 24B v4.3 (AWQ) on 4× RTX 3080](Guide-Cydonia-24B-AWQ-on-4x-RTX-3080) — the vLLM half of this box
- [Inference Mode](Inference-Mode) — running the provider
- [Configuration](Configuration) — `models.json` / `config.toml` reference
- [Troubleshooting](Troubleshooting)
