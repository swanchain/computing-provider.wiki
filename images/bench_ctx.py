#!/usr/bin/env python3
"""Sweep prompt lengths against an OpenAI-compatible endpoint; measure prefill (TTFT) and decode rate via streaming."""
import json, sys, time, urllib.request, random, threading, subprocess, os

url, model, label, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
targets = [int(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "32768,40960,49152,57344,65536").split(",")]
GEN = 128
WORDS = ("river mountain quiet silver engine lantern harbor meadow copper thunder orchard velvet "
         "compass marble ember canyon willow saffron granite tundra falcon prism nectar quartz").split()
random.seed(7)

def prompt_text(n_words):
    body = " ".join(random.choice(WORDS) for _ in range(n_words))
    return body + "\n\nThe text above is random words. Reply with a 200 word story about a lighthouse."

def count_tokens(text):
    # both servers report prompt_tokens in usage; do a cheap non-stream probe with max_tokens=1
    req = {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": 1,
           "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.urlopen(urllib.request.Request(url, json.dumps(req).encode(), {"Content-Type": "application/json"}), timeout=3600)
    return json.loads(r.read())["usage"]["prompt_tokens"]

def sample_sys(stop, acc):
    """Sample host CPU busy %, RSS-free RAM used (GB) and GPU mem/util until stop is set."""
    def cpu():
        f=open('/proc/stat').readline().split(); v=list(map(int,f[1:8])); return sum(v), v[3]+v[4]
    t0,i0=cpu()
    while not stop.is_set():
        time.sleep(1)
        t1,i1=cpu(); busy=100*(1-(i1-i0)/max(1,t1-t0)); t0,i0=t1,i1
        mem={l.split()[0].rstrip(':'):l.split()[1] for l in open('/proc/meminfo') if l.startswith(('MemTotal','MemAvailable'))}
        used=(int(mem['MemTotal'])-int(mem['MemAvailable']))/1e6
        g=subprocess.run(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.strip().splitlines()
        acc.append({'cpu':busy,'ram_gb':used,'gpu':[list(map(float,x.split(','))) for x in g]})

def run(text):
    req = {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": GEN, "stream": True,
           "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0}
    stop=threading.Event(); acc=[]; th=threading.Thread(target=sample_sys,args=(stop,acc),daemon=True); th.start()
    t0 = time.time(); first = None; n = 0; usage = None
    with urllib.request.urlopen(urllib.request.Request(url, json.dumps(req).encode(), {"Content-Type": "application/json"}), timeout=7200) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            ch = d.get("choices") or []
            if ch and (ch[0].get("delta") or {}).get("content"):
                n += 1
                if first is None:
                    first = time.time()
    t1 = time.time(); stop.set(); th.join()
    gpus=[int(x) for x in os.environ.get('BENCH_GPUS','2').split(',')]
    dec=[a for a in acc if True]
    cpu=round(sum(a['cpu'] for a in acc)/max(1,len(acc)),1)
    vram=round(max(sum(a['gpu'][g][0] for g in gpus) for a in acc)/1024,2) if acc else None
    gutil=round(sum(sum(a['gpu'][g][1] for g in gpus)/len(gpus) for a in acc)/max(1,len(acc)),1) if acc else None
    ram=round(max(a['ram_gb'] for a in acc),1) if acc else None
    return {"cpu_pct": cpu, "vram_gb": vram, "gpu_util_pct": gutil, "host_ram_used_gb": ram,"ttft_s": round(first - t0, 2), "decode_tps": round((n - 1) / (t1 - first), 2) if n > 1 else None,
            "chunks": n, "usage": usage, "total_s": round(t1 - t0, 2)}

results = []
# calibrate words->tokens on a 2000-word sample
ratio = count_tokens(prompt_text(2000)) / 2000
print(f"[{label}] tokens/word ≈ {ratio:.3f}", flush=True)
for tgt in targets:
    text = prompt_text(int(tgt / ratio) - 40)
    run(text[:200])  # keep the server warm
    r = run(text)
    ptok = r["usage"]["prompt_tokens"] if r["usage"] else None
    r.update({"target": tgt, "prompt_tokens": ptok, "prefill_tps": round(ptok / r["ttft_s"], 1) if ptok else None, "label": label})
    print(json.dumps(r), flush=True)
    results.append(r)
json.dump(results, open(out, "w"), indent=1)
