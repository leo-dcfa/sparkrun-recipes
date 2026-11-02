#!/usr/bin/env python3
"""Quick output probe for the GLM FP4 lane: one short request, prints the text and timing.
   python3 probe.py <variant> [thinking:0|1] [max_tokens]"""
import json, os, sys, time, urllib.request
here = os.path.dirname(os.path.abspath(__file__))
def env(path):
    out = {}
    for line in open(path):
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            k, v = line.split("=", 1); out[k] = v.strip().strip('"')
    return out
site = env(os.path.join(here, "site.env")); import subprocess; var = {"SERVED": subprocess.check_output(["bash", "-c", '. "$1"; printf %s "$SERVED"', "-",
       os.path.join(here, "variants", sys.argv[1] + ".env")], text=True)}   # variants may source another
key = env(os.path.expanduser("~/.config/glm53-fp4/api.env"))["VLLM_API_KEY"]
think = len(sys.argv) > 2 and sys.argv[2] == "1"; mt = int(sys.argv[3]) if len(sys.argv) > 3 else 60
body = {"model": var["SERVED"], "temperature": 0, "max_tokens": mt,
        "messages": [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}],
        "chat_template_kwargs": {"enable_thinking": think}}
req = urllib.request.Request(f"http://{site['API_HOST']}:{site['API_PORT']}/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
t = time.time(); r = json.load(urllib.request.urlopen(req, timeout=300)); s = time.time() - t
m = r["choices"][0]["message"]
print("content:", repr(m.get("content"))[:500]); print("reasoning:", repr(m.get("reasoning_content") or m.get("reasoning"))[:300])
print("usage:", r["usage"], "finish:", r["choices"][0]["finish_reason"], f"{s:.1f}s", f"{r['usage']['completion_tokens']/s:.1f} tok/s")
