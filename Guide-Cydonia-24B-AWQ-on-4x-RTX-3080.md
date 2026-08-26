# Guide: Cydonia 24B v4.3 (AWQ) on 4× RTX 3080

*Serve a 24B model on four consumer 10 GB GPUs with vLLM tensor parallelism, AWQ 4-bit weights, and an fp8 KV cache — including the full 131K context window.*

---

## What you get

| | |
|---|---|
| Model (marketplace ID) | `TheDrummer/Cydonia-24B-v4.3` |
| Weights served | [`meganovaai/Cydonia-24B-v4.3-AWQ`](https://huggingface.co/meganovaai/Cydonia-24B-v4.3-AWQ) — AWQ 4-bit, ~14 GB |
| Base model | `TheDrummer/Cydonia-24B-v4.3` (Mistral Small 24B fine-tune — creative-writing / roleplay) |
| Serving engine | vLLM (`vllm/vllm-openai:latest`), OpenAI-compatible on `:30000` |
| Context window | up to **131072** tokens (fp8 KV cache) |

> **Note:** these are **our own** AWQ 4-bit weights (`meganovaai/Cydonia-24B-v4.3-AWQ`), quantized from `TheDrummer/Cydonia-24B-v4.3` and served under the base model's ID. AWQ is lossy (4-bit) versus fp16 — that's the tradeoff for fitting a 24B model on 40 GB of VRAM.

---

## Hardware & prerequisites

- **4× NVIDIA RTX 3080 (10 GB each = 40 GB total)** — the 24B model won't fit in fp16 (~48 GB) on this box, which is why AWQ 4-bit + tensor parallelism is required.
- NVIDIA driver + **NVIDIA Container Toolkit** + Docker
- ~15 GB free disk for the weights

Verify the GPUs are visible to Docker:

```bash
docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi
```

---

## 1. Download the AWQ weights

```bash
pip install "huggingface_hub[cli]"
huggingface-cli download meganovaai/Cydonia-24B-v4.3-AWQ \
  --local-dir ~/.swan/models/meganovaai/Cydonia-24B-v4.3-AWQ
```

This pulls 3 safetensors shards (~14 GB total) plus `config.json` and the chat template.

---

## 2. Start vLLM across the 4 GPUs

```bash
docker run -d --name vllm-cydonia \
  --gpus all --ipc=host --restart unless-stopped \
  -p 30000:8000 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v ~/.swan/models/meganovaai/Cydonia-24B-v4.3-AWQ:/models \
  vllm/vllm-openai:latest \
  --model /models \
  --served-model-name TheDrummer/Cydonia-24B-v4.3 \
  --tensor-parallel-size 4 \
  --quantization awq_marlin \
  --max-model-len 131072 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.85 \
  --kv-cache-dtype fp8 \
  --enforce-eager \
  --enable-auto-tool-choice --tool-call-parser mistral
```

Why each flag matters on this box:

- **`--tensor-parallel-size 4`** — shards the model across all four GPUs; no single 10 GB card can hold it alone.
- **`--quantization awq_marlin`** — uses the Marlin AWQ kernels (fast 4-bit).
- **`--kv-cache-dtype fp8`** — **required for 131K.** A single 131K sequence needs ~20 GB of KV cache in fp16; fp8 halves it to ~10 GB so it fits alongside the weights.
- **`--gpu-memory-utilization 0.85`** — leaves headroom. At `0.92` the KV cache profiles fine but a small post-allocation OOMs on GPU 0 (which carries extra NCCL overhead). `0.85` is stable and still leaves a large KV pool.
- **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`** — reduces fragmentation-related OOMs.
- **`--enforce-eager`** — skips CUDA-graph capture to save memory (small latency cost).
- **`--served-model-name`** — must equal the Swan Inference marketplace model ID so requests route correctly.

> **Gotcha — do not pass `serve`.** The `vllm/vllm-openai` image ENTRYPOINT is already `vllm serve`, so pass flags directly. Adding `serve` yourself produces `vllm serve serve …` → `error: unrecognized arguments: serve`.

Wait for `Application startup complete` (a 24B AWQ load on tp4 takes ~1–2 min):

```bash
docker logs -f vllm-cydonia | grep -E "KV cache|Maximum concurrency|startup complete"
```

You should see something like:
```
GPU KV cache size: 244,688 tokens
Maximum concurrency for 131,072 tokens per request: 1.87x
Application startup complete.
```

---

## 3. Pick your context length (the real tradeoff)

131K works, but **context length trades directly against concurrency** on 40 GB. Full KV cache per request and the resulting parallelism:

| `--max-model-len` | KV per full request | ~concurrent requests | Notes |
|---|---|---|---|
| 8192 | ~1.3 GB | ~12–16 | Max throughput on short prompts; **rejects prompts > 8K with HTTP 400** |
| 32768 | ~5 GB | ~3 | Good middle ground for most chat/RAG |
| 131072 | ~20 GB (fp16) / ~10 GB (fp8) | ~1–2 | Full context; needs `--kv-cache-dtype fp8` + `util 0.85` to fit |

Rule of thumb (fp16 KV): **~160 KiB/token** across all layers (40 layers × 8 KV heads × 128 head-dim × 2). fp8 KV halves that. If you serve at 8K, prompts longer than 8192 tokens will 400 — and if the marketplace advertises the model's full 131K, clients *will* send longer prompts, so serve the context you advertise (see step 5).

---

## 4. Verify it works

```bash
# Reported context window (should be 131072)
curl -s http://localhost:30000/v1/models | python3 -c "import json,sys;print(json.load(sys.stdin)['data'][0]['max_model_len'])"

# Health
curl -s -o /dev/null -w "%{http_code}\n" http://localhost:30000/health

# A completion
curl -s http://localhost:30000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model":"TheDrummer/Cydonia-24B-v4.3",
  "messages":[{"role":"user","content":"Say hi in 3 words."}],
  "max_tokens":16
}' | python3 -c "import json,sys;d=json.load(sys.stdin);print(d['choices'][0]['message']['content'],'| usage:',d['usage'])"
```

To prove long context works, send a prompt over 8K tokens and confirm it returns `200` (not the `maximum context length is 8192` 400).

---

## 5. Register it with the computing-provider

Add an entry to your `models.json` pointing at the vLLM endpoint:

```json
{
  "TheDrummer/Cydonia-24B-v4.3": {
    "endpoint": "http://localhost:30000",
    "category": "text-generation"
  }
}
```

And list the model in `config.toml`:

```toml
[Inference]
  Models = ["TheDrummer/Cydonia-24B-v4.3"]
```

The provider health-checks `GET /v1/models`, marks the model healthy, and registers it with Swan Inference. It also auto-detects the backend's real `max_model_len` and reports it, so the marketplace advertises the context you actually serve. To pin a value explicitly, set `context_length` in the `models.json` entry.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `error: unrecognized arguments: serve` | Don't pass `serve` — the image entrypoint is already `vllm serve`. |
| `CUDA out of memory` right after `GPU KV cache size` line | `--gpu-memory-utilization` too high. Drop to `0.85` (or lower) and keep `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. |
| `max seq len is larger than KV cache` at startup | KV pool can't hold one full sequence. Add `--kv-cache-dtype fp8`, and/or lower `--max-model-len`, and/or raise `--gpu-memory-utilization`. |
| Requests 400 with `maximum context length is 8192` | The backend is serving less context than the prompt (or than the marketplace advertises). Raise `--max-model-len`. |
| Slow first token | Expected with `--enforce-eager`. Remove it only if you have spare VRAM for CUDA graphs. |

---

## Variant: 2 GPUs (TP=2, 44K context)

When two of the four cards are needed for another model (see [Qwen3.8-27B on 2× RTX 3080](Guide-Qwen3.8-27B-llama.cpp-on-2x-RTX-3080)), Cydonia runs on GPUs 0–1 with a smaller context:

```bash
docker run -d --name vllm-cydonia --restart unless-stopped \
  --gpus '"device=0,1"' --ipc=host --cpu-shares 262144 \
  -p 30000:8000 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v ~/.swan/models/meganovaai/Cydonia-24B-v4.3-AWQ:/models \
  vllm/vllm-openai:latest \
  --model /models --served-model-name TheDrummer/Cydonia-24B-v4.3 \
  --tensor-parallel-size 2 --quantization awq_marlin \
  --max-model-len 45056 --max-num-seqs 8 --gpu-memory-utilization 0.91 \
  --kv-cache-dtype fp8 --enforce-eager \
  --enable-auto-tool-choice --tool-call-parser mistral
```

The math: 14 GB of AWQ weights over two cards is ~6.9 GB each, leaving ~1.8 GB per card for KV — **48,176 tokens** of fp8 cache, so 44K (`45056`) is the safe ceiling and 64K does not fit. `0.91` utilization was the highest that started on our box (another process holds ~600 MB on GPU 0; `0.93` OOMed, `0.95` was refused). `--cpu-shares 262144` matters on a shared host — with the default weight and a saturated CPU this same server fell to ~3 tok/s; with it, ~30 tok/s.

---

## See also

- [Inference Mode](Inference-Mode) — running the provider
- [Configuration](Configuration) — `models.json` / `config.toml` reference
- [Troubleshooting](Troubleshooting)
