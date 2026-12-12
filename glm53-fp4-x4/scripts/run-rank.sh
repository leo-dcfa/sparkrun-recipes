#!/usr/bin/env bash
# Start rank R (0-3) of GLM-5.3-Flash FP4 on THIS node as the detached container glm53fp4-tp4.
# launch.sh calls it on every node; this file is the lane's command in one place.
#   bash run-rank.sh <variant> <R>        variant = redhat | nvidia; DRY_RUN=1 prints the docker command
# Knobs, one change per boot: MOE_BACKEND (default: the variant's), SPEC_CONFIG (speculative-config JSON,
# default MTP with 5 draft tokens as both model cards; off = none), CTX (default 1048576, the checkpoint's max_position_embeddings), SEQS (default 8),
# KV_GIB (KV pool per rank, default 24), KV_DTYPE (default fp8; auto = the model dtype), EXTRA_ARGS (plain flags such as --enforce-eager).
# Text only (--language-model-only): the vision tower is not loaded.
# Copied from the minimax-m31-flash-4x-spark recipe (same ring, NCCL build and nccl.env).
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
V="${1:?usage: run-rank.sh <redhat|nvidia> <rank 0-3>}"; R="${2:?usage: run-rank.sh <redhat|nvidia> <rank 0-3>}"
. "$HERE/site.env"
. "$HERE/variants/$V.env"
read -ra RING <<< "$RING_IPS"
# Both images (vLLM 0.32.0, eugr's b12x build) load NCCL from the pip wheel's directory; the patched ring build is
# mounted over it, and VLLM_NCCL_SO_PATH points vLLM's own NCCL wrapper at the same file (eugr's image also has a
# system NCCL in /lib that it could otherwise pick).
NCCL_IN_IMAGE=/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2
MTP='{"method": "mtp", "num_speculative_tokens": 5}'
SPEC_CONFIG="${SPEC_CONFIG:-${SPEC_DEFAULT:-$MTP}}"   # a variant may set its own default
KV_BYTES=$(( ${KV_GIB:-24} * 1024 * 1024 * 1024 ))
# The engine is locked down: its own user (ENGINE_UID, no account behind it on the host), no capabilities, no way to
# gain any, a read-only image. It can write to three places: its cache volume, a small home and /tmp (both memory
# disks, gone at stop). It keeps the host's network, which RDMA needs; a host firewall rule keyed on ENGINE_UID is
# what limits where it may connect. Pinning memory for RDMA needs no IPC_LOCK: the memlock limit is lifted instead.
ENGINE_UID="${ENGINE_UID:-2000}"
CACHE_VOL="glm53fp4-cache-${CACHE_VARIANT:-$V}"

cmd=(docker run -d --name glm53fp4-tp4
  --gpus all --network host --shm-size 16g
  --user "$ENGINE_UID:$ENGINE_UID" --cap-drop ALL --security-opt no-new-privileges
  --read-only --pids-limit 8192
  --tmpfs /tmp:exec,size=2g,mode=1777
  --tmpfs "/home/engine:exec,size=256m,mode=700,uid=$ENGINE_UID,gid=$ENGINE_UID"
  --device /dev/infiniband --ulimit memlock=-1
  -v "$MODEL_DIR":/model:ro
  -v "$NCCL_LIB":"$NCCL_IN_IMAGE":ro
  -v "$CACHE_VOL":/home/engine/.cache
  -e HOME=/home/engine -e USER=engine -e LOGNAME=engine
  -e TRITON_CACHE_DIR=/home/engine/.cache/triton
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1
  -e VLLM_HOST_IP="${RING[$R]}" -e VLLM_NCCL_SO_PATH="$NCCL_IN_IMAGE"
  -e VLLM_WORKER_MULTIPROC_METHOD=fork -e VLLM_ENGINE_READY_TIMEOUT_S=5400
  --env-file "$HERE/nccl.env")
[ "$(cat /etc/cx7-fabric 2>/dev/null)" = switch ] && cmd+=(--env-file "$HERE/nccl.switch.env")   # the CRS804 switch
for e in $VARIANT_ENV; do cmd+=(-e "$e"); done
[ -n "${DRAFT_DIR:-}" ] && cmd+=(-v "$DRAFT_DIR":/draft:ro)   # a variant's separate draft model
[ "$R" = 0 ] && cmd+=(--env-file "$API_KEY_ENV")
# shellcheck disable=SC2206  # QUANT_ARGS / VARIANT_ARGS are lists of plain flags
# eugr's image keeps NVIDIA's generic entrypoint (it execs its arguments), vLLM's is `vllm serve`: name it for both.
cmd+=(--entrypoint vllm "$IMAGE" serve /model --served-model-name "$SERVED"
  --tensor-parallel-size 4 --distributed-executor-backend mp
  --nnodes 4 --node-rank "$R" --master-addr "${RING[0]}" --master-port 29521
  $QUANT_ARGS
  --kv-cache-dtype "${KV_DTYPE:-fp8}" --gpu-memory-utilization 0.80 --kv-cache-memory-bytes "$KV_BYTES"
  --max-model-len "${CTX:-1048576}" --max-num-seqs "${SEQS:-8}" --max-num-batched-tokens 8192
  --moe-backend "${MOE_BACKEND:-$MOE_BACKEND_DEFAULT}"
  --enable-prefix-caching --language-model-only
  --reasoning-parser glm45 --tool-call-parser glm47 --enable-auto-tool-choice
  $VARIANT_ARGS)
if [ "$R" = 0 ]; then cmd+=(--host "$API_HOST" --port "$API_PORT"); else cmd+=(--headless); fi
[ "$SPEC_CONFIG" != off ] && cmd+=(--speculative-config "$SPEC_CONFIG")
# shellcheck disable=SC2206
[ -n "${EXTRA_ARGS:-}" ] && cmd+=($EXTRA_ARGS)

if [ -n "${DRY_RUN:-}" ]; then printf '%q ' "${cmd[@]}"; echo; exit 0; fi

# The cache volume must belong to the engine's user. Checked every start; put right once by a throwaway container
# that has no network, sees only this volume and holds only the capabilities chown needs.
owner=$(docker run --rm --network none --entrypoint stat -v "$CACHE_VOL":/c "$IMAGE" -c %u /c)
if [ "$owner" != "$ENGINE_UID" ]; then
  docker run --rm --network none --user 0:0 --cap-drop ALL --cap-add CHOWN --cap-add DAC_OVERRIDE --cap-add FOWNER \
    --entrypoint chown -v "$CACHE_VOL":/c "$IMAGE" -R "$ENGINE_UID:$ENGINE_UID" /c
fi
"${cmd[@]}"
