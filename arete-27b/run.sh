#!/usr/bin/env bash
# Serve NousResearch/Arete-27B on THIS node alone as the detached container arete-27b.
#   bash run.sh            preflight, then start
#   DRY_RUN=1 bash run.sh  print the docker command and stop (no preflight)
# Knobs, one change per boot: CTX (default 262144), SEQS (default 4), GMU (default 0.75), EXTRA_ARGS (plain flags).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/site.env"
NAME=arete-27b
IMAGE=vllm/vllm-openai:v0.32.0-arm64
MODEL_DIR="$HOME/models/Arete-27B"

# The checkpoint has no MTP head (mtp_num_hidden_layers 0), so there is no --speculative-config.
# Tool and reasoning parsers are the Qwen3.8 ones: same architecture, same chat template.
cmd=(docker run -d --name "$NAME"
  --gpus all --network host --shm-size 16g
  -v "$MODEL_DIR":/model:ro
  -v arete27b-cache:/root/.cache
  -e TRITON_CACHE_DIR=/root/.cache/triton
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1
  --env-file "$API_KEY_ENV"
  --entrypoint vllm "$IMAGE" serve /model --served-model-name "$NAME"
  --host "$API_HOST" --port "$API_PORT"
  --max-model-len "${CTX:-262144}" --max-num-seqs "${SEQS:-4}" --max-num-batched-tokens 8192
  --gpu-memory-utilization "${GMU:-0.75}"
  --enable-prefix-caching
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_xml)
# shellcheck disable=SC2206  # plain flags
[ -n "${EXTRA_ARGS:-}" ] && cmd+=($EXTRA_ARGS)

if [ -n "${DRY_RUN:-}" ]; then printf '%q ' "${cmd[@]}"; echo; exit 0; fi

die() { echo "arete-27b: $*" >&2; exit 1; }
[ "$(cat "$MODEL_DIR.download.exit" 2>/dev/null)" = 0 ] || die "weights not fetched and verified: run fetch.sh"
[ -f "$API_KEY_ENV" ] || die "no key file at $API_KEY_ENV"
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image $IMAGE is not on this node"
[ -z "$(docker ps -aq --filter "name=^${NAME}\$")" ] || die "container $NAME exists: run stop.sh first"
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || die "the GPU is in use: stop the lane holding this node first"
sudo -n tee /proc/sys/vm/drop_caches <<<3 >/dev/null 2>&1 || echo "arete-27b: could not drop caches, carrying on"
avail_gib=$(( $(awk '/MemAvailable/ {print $2}' /proc/meminfo) / 1024 / 1024 ))
[ "$avail_gib" -ge 90 ] || die "only $avail_gib GiB available, need 90"
"${cmd[@]}"
echo "arete-27b: started. Follow with: docker logs -f $NAME"
