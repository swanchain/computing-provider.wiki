# Guides

Step-by-step guides for specific computing-provider use cases.

## Available guides

### [CLIProxyAPI — Serve GPT-5.x as a Computing Provider](Guide-CLIProxyAPI-Computing-Provider)

Turn a ChatGPT account into a Swan Chain computing provider — no GPU, no model weights, no code changes. Just two config files.

**Use when:** you want frontier GPT-5.x models available in the marketplace for development, benchmarking, or low-volume production without GPU infrastructure.

### [Cydonia 24B v4.3 (AWQ) on 4× RTX 3080](Guide-Cydonia-24B-AWQ-on-4x-RTX-3080)

Serve a 24B model on four consumer 10 GB GPUs with vLLM tensor parallelism, AWQ 4-bit weights, and an fp8 KV cache — including the full 131K context window.

**Use when:** you have modest multi-GPU consumer hardware and want to serve a large model that won't fit in fp16, with the real VRAM/context/concurrency tuning worked out.
