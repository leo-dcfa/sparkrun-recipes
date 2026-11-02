#!/usr/bin/env bash
# On the head, once /health answers: correctness smoke, then the homelab's decode, concurrency and prefill benches
# (the ds41x4 / glm-tf-tp4 protocol: a discarded warm-up sbench pass, sbench, 4-stream prose and code, cold prefill).
#   bash bench-run.sh <redhat|nvidia>        log: ~/bench/glm53fp4-<variant>-<time>.log
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
V="${1:?usage: bench-run.sh <redhat|nvidia>}"
. "$HERE/site.env"; . "$HERE/variants/$V.env"
BASE="http://$API_HOST:$API_PORT"; MODEL="$SERVED"
set -a; . "$API_KEY_ENV"; set +a
export API_KEY="$VLLM_API_KEY" BASE MODEL
LOG="$HOME/bench/glm53fp4-$V-$(date +%Y%m%d-%H%M).log"
mkdir -p "$HOME/bench"
exec > >(tee "$LOG") 2>&1
echo "== $(date -Is) $MODEL ($V) at $BASE"
spec() { curl -s -H "Authorization: Bearer $API_KEY" "$BASE/metrics" | awk '/^vllm:spec_decode_num_(accepted|draft)_tokens_total/{print $1"="$2}' | tr '\n' ' '; echo; }

echo "== 1. correctness"
python3 - <<'PY'
import json, os, time, urllib.request
BASE, KEY, MODEL = os.environ["BASE"], os.environ["API_KEY"], os.environ["MODEL"]
def chat(body):
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r), time.time() - t
for label, kw in (("thinking on", {}), ("thinking off", {"chat_template_kwargs": {"enable_thinking": False}})):
    out, s = chat({"model": MODEL, "temperature": 0, "max_tokens": 4096, **kw,
                   "messages": [{"role": "user", "content": "What is 19 + 23? Answer with the number only."}]})
    m = out["choices"][0]["message"]
    print(f"arithmetic ({label}): content={m.get('content')!r} reasoning_chars={len(m.get('reasoning_content') or m.get('reasoning') or '')} "
          f"finish={out['choices'][0]['finish_reason']} usage={out['usage']} {s:.1f}s")
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather forecast for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"},
          "days": {"type": "array", "items": {"type": "integer"}}}, "required": ["city", "days"]}}}]
out, s = chat({"model": MODEL, "temperature": 0, "max_tokens": 4096, "tools": tools,
               "messages": [{"role": "user", "content": "What's the weather in Brisbane today and tomorrow? Use the tool."}]})
c = out["choices"][0]
calls = [(t["function"]["name"], t["function"]["arguments"]) for t in (c["message"].get("tool_calls") or [])]
print(f"tool call: {calls} finish={c['finish_reason']} {s:.1f}s")
PY

echo "== 2. warm-up (discarded)"; python3 "$HOME/bench/sbench.py" "$BASE" "$MODEL" > /dev/null 2>&1
echo "spec before: $(spec)"
echo "== 3. decode, 1 stream (sbench: temp 0, thinking off, median of 5 x 400 tokens)"
python3 "$HOME/bench/sbench.py" "$BASE" "$MODEL"
echo "spec after sbench: $(spec)"
echo "== 4. concurrency, 4 streams"
python3 "$HOME/bench/ppbench.py" cc "$BASE" "$MODEL" 4 prose
python3 "$HOME/bench/ppbench.py" cc "$BASE" "$MODEL" 4 coding
echo "== 5. cold prefill"
python3 "$HOME/bench/ppbench.py" pp "$BASE" "$MODEL" 8000 16000 32000 64000 128000
echo "== done $(date -Is)"
