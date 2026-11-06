# Makefile — convenience wrappers for the lanes Leo runs day-to-day on the GB10 homelab
# (spark-f31f head; 2-node lanes on f31f + d306, 4-node lanes on the switchless CX7 ring).
#
# make glm-tf-tp4                      # GLM-5.3-Flash on TensorFold on all four nodes (switchless ring), :8888, 1M ctx
# make ds41x4                          # DeepSeek-V4.1-Flash native weights on all four nodes (MiaAI SGLang kit), :8000
# make minimax-x4                      # MiniMax-M3.1-Flash on all four nodes (vLLM, the minimax-m31-flash-4x-spark recipe), :8000
# make glm-nvfp4-x4 / glm-fp4local-x4  # GLM-5.3-Flash FP4 on all four nodes (vLLM; RedHatAI NVFP4 / NVIDIA FP4-Local), :8000
# make stop                            # stop everything on the cluster
#
# Recipes are registry-qualified (@registry/name); resolved via the enabled
# sparkrun registries — no local checkout needed.

SPARKRUN ?= sparkrun
CLUSTER  ?= leo-azl-2node

# sparkrun lives in ~/.local/bin, which non-interactive shells (e.g.
# `ssh spark-f31f make -C sparkrun-recipes glm-tf-tp4`) don't have on PATH — without
# this, make dies with the unhelpful "make: sparkrun: No such file or directory".
export PATH := $(HOME)/.local/bin:$(PATH)

# Registry-qualified recipe identifiers.
# (DeepSeek-V4-Flash retired 2026-10-17 at Leo's request ("remove ds4 flash please"): `make deepseek`
#  (Vision-Exp + DSpark MTP on MiaAI-Lab's kit, ~/src/miaai-ds4-dspark), its rollback `make deepseek-sparkrun`
#  (tonyd2wild's recipe), `deepseek-dry`, `stop-deepseek` and the `make stop` hook, with the recipes, mods and
#  Dockerfiles only they used. The pre-0731 lanes went 2026-08-19, 0731 2026-09-01. All in git history; the
#  clones' site files are in ~/src/.retired/ds4-flash-site-20261017.tgz. DeepSeek V4.1 is the DeepSeek here now.)
# (MiniMax-M2.7 retired 2026-08-29 — was @official/minimax-m2.7-nvfp4-vllm; Leo stopped using it.)
# (MiniMax-M3 REAP25 retired 2026-07-24 — was @experimental/minimax-m3-v0-nvfp4-2x-reap25.)
# (Spark Qwen lanes retired 2026-07-24 — were @official/qwen3.6-27b-fp8-mtp-vllm
# and recipes/qwen3.6-35b-a3b-nvfp4-fast.yaml; the yaml stays in recipes/ for reference.
#  Qwen3.8-Flash-Next came back 2026-09-03 as `make qwen38fn`, itself retired 2026-10-18, see below.)
# (Hy3-295B, MiMo-V2.5 Omni, Inkling-Small (+ the inkling-eugr spark-vllm-docker
#  fallback) and Step-3.7-Flash retired 2026-09-04 — Leo stopped using them.
#  Were recipes/hy3-295b-nvfp4.yaml, recipes/mimo-v2.5-omni.yaml,
#  recipes/inkling-small-nvfp4.yaml (+ ~/spark-vllm-docker) and
#  recipes/step-3.7-flash-nvfp4.yaml; the yamls stay in recipes/ for reference,
#  the targets are in git history. LiteLLM entries removed the same day.)

# (Retired 2026-10-18 at Leo's request, unused since late September / early October: MiMo-V2.6-Flash-RL (`make mimo`,
#  MiaAI-Lab's SGLang TP2/EP2 kit, and its vLLM rollback `make mimo-vllm`, tonyd2wild's kit); Qwen3.8-Flash-Next NVFP4 on
#  vLLM (`make qwen38fn`, MiaAI-Lab's kit, and `make qwen-flash` / `qwen-flash-no-thinking`, tonyd2wild's TP2 lane, plus
#  the parked `qwen38fn-sglang`), replaced by the TensorFold Qwen lanes; the GLM-5.3-Flash vLLM lanes (`make glm-exl3` /
#  `glm-exl3-ablit`, MiaAI-Lab's EXL3 kit, and the recipes of the tonyd2wild DFlash2 NVFP4 lane `make glm`, retired
#  2026-09-14), replaced by TensorFold; and DeepSeek-V4.1-Flash EXL3 2.9bpw (`make ds41`, MiaAI-Lab's 2-node kit),
#  replaced by `make ds41x4` on native weights. Their -dry/-sync/stop-/logs- targets, the `make stop` and `make status`
#  hooks, recipes/glm-5.3-flash-{dflash2,nvfp4}.yaml, recipes/qwen3.8-flash-next-sglang.{yaml,env},
#  recipes/mods/qwen38fn/, docker/Dockerfile.qwen38fn-sm121-triton-varlen and tools/qwen-flash-tp2.sh went with them;
#  all in git history. The clones' site files are in ~/src/.retired/unused-lanes-site-20261018.tgz.)

# The worker node (node_1), addressed over the cluster link the way sparkrun does.
WORKER ?= 10.100.200.1

# 4-node lanes (2026-10-13): a switchless CX7 ring, f31f -> d306 -> atom -> d23e -> f31f:
#   spark-f31f P1 <-> spark-d306 P0       10.100.200.0/24 (+ .201 on the second PCIe function) = the 2-node link
#   spark-d306 P1 <-> aitopatom-4b9d P1   10.100.220.0/24 (+ .221)
#   aitopatom-4b9d P0 <-> spark-d23e P1   10.100.230.0/24 (+ .231)
#   spark-d23e P0 <-> spark-f31f P0       10.100.210.0/24 (+ .211)
# Host octet d306 .1, f31f .2, atom .3, d23e .4. The atom is ACROSS the ring from the head (no cable): reach it on
# its ring0 address 10.100.0.3, routed through d306 (every node has ring0 = 10.100.0.<octet>/32, the bootstrap
# address while the LAN ports are unplugged). Netplan, routes and the DOCKER-USER forward rule: /home/leo/cx7-ring4.sh
# on each node. TP3 is gone: on a ring of four no three nodes are all cabled to each other. flush/cache-flusher take
# WORKERS; the 4-node targets pass all three workers.
WORKER2 ?= 10.100.0.3
WORKER3 ?= 10.100.210.4
WORKERS ?= $(WORKER)
WORKERS4 := $(WORKER) $(WORKER2) $(WORKER3)

.PHONY: help stop status logs list flush patch-sparkrun cache-flusher stop-cache-flusher \
        flush4 cache-flusher4 d23e-free \
        ds41x4 ds41x4-pack ds41x4-doctor ds41x4-status logs-ds41x4 stop-ds41x4 \
        minimax-x4 minimax-x4-status logs-minimax-x4 stop-minimax-x4 \
        glm-fp4-sync glm-nvfp4-x4 glm-fp4local-x4 glm-nvfp4-x4-dry glm-fp4local-x4-dry glm-fp4-x4-status logs-glm-fp4-x4 stop-glm-fp4-x4 \
        glm-tf-tp4 glm-tf-tp4-dry glm-tf-tp4-status logs-glm-tf-tp4 stop-glm-tf-tp4

help: ## Show this help
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | \
 awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

## (TensorFold GLM 2-node, `make glm-tf` on f31f + d306 with ~/src/glm53-tensorfold-miaai, RETIRED 2026-11-02 at Leo's
##  request ("get rid of 2 node glm"): targets, clone, the brandonmusic TR3 rollback weights and its tensorfold-glm53:v0.6.0
##  image are gone; site files in ~/src/.retired/glm-tf-2node-site-20261102.tgz. GLM runs as glm-tf-tp4 below.)

## --- 4-node lanes: f31f + d306 + atom + d23e (switchless ring) --------------
#
# One workload at a time across the whole ring: stop any 2-node lane first. The 3-node lanes (glm-exl3-tp3,
# deepseek-tp3, glm-tf-tp3, glm-full, ds41x3) were removed 2026-10-13 when d23e joined: a ring of four has no triangle.
# spark-d23e can also serve Nemotron 3.5 Super VL on its own (below); a 4-node lane needs that GPU, so flush4 refuses
# while it runs. (The Qwen3.8 Flash-Next single lane that also lived there was retired 2026-10-21.)
d23e-free:
	@if ssh -o BatchMode=yes -o ConnectTimeout=10 $(WORKER3) systemctl --user is-active --quiet nemotron-super-vl; then \
	  echo "spark-d23e is serving Nemotron 3.5 Super VL on its own: make stop-nemotron-super-vl first" >&2; exit 1; fi
	@if ssh -o BatchMode=yes -o ConnectTimeout=10 $(WORKER3) 'docker ps --format "{{.Names}}"' | grep -qx arete-27b; then \
	  echo "spark-d23e is serving Arete-27B on its own: make stop-arete first" >&2; exit 1; fi

# Nemotron 3.5 Super VL 120B-A12B NVFP4 on d23e alone (added 2026-10-19): plotarmordev's single-Spark TensorFold kit
# @ 23b4bee (reviewed 2026-10-18) in ~/src/nemotron35-super-vl-tensorfold-plotarmor on d23e, a native build (Zig 0.17.0 +
# CUDA 13 nvcc, no docker) run as the systemd --user unit nemotron-super-vl; API :8888 on d23e's tailnet address with a
# key (the kit's .env). Needs the whole node (~115 GiB free): stop the -tp4 lanes first, and d23e-free refuses them while it runs.
nemotron-super-vl: ## Start Nemotron 3.5 Super VL on d23e alone (TensorFold single, :8888 tailnet + key; needs d23e out of the ring)
	ssh -o BatchMode=yes -o ConnectTimeout=10 $(WORKER3) 'cd ~/src/nemotron35-super-vl-tensorfold-plotarmor && ./start.sh'

stop-nemotron-super-vl: ## Stop d23e's Nemotron 3.5 Super VL lane (frees d23e for the 4-node lanes)
	-ssh -o BatchMode=yes -o ConnectTimeout=10 $(WORKER3) 'cd ~/src/nemotron35-super-vl-tensorfold-plotarmor && ./stop.sh'

# Arete-27B on d23e alone (added 2026-11-07): NousResearch's Qwen3.8-27B fine-tune @ 108f0afb, BF16 55 GB, no MTP head, in
# ~/models/Arete-27B on d23e, vLLM 0.32 on one GPU, API :8888 on d23e's tailnet address with a key (site.env + key file on d23e).
# Needs the whole node: run.sh refuses while the GPU is in use, and d23e-free refuses the -tp4 lanes while it runs.
ARETE_DIR := $(HOME)/sparkrun-recipes/arete-27b
arete-sync: ## Copy arete-27b/ to d23e (site.env stays there)
	ssh -o BatchMode=yes $(WORKER3) 'mkdir -p ~/sparkrun-recipes/arete-27b' && rsync -a --exclude site.env $(ARETE_DIR)/ "$(WORKER3):sparkrun-recipes/arete-27b/"

arete: arete-sync ## Start Arete-27B on d23e alone (vLLM TP1, 262K ctx, :8888 tailnet + key; needs d23e out of the ring)
	ssh -o BatchMode=yes -o ConnectTimeout=10 $(WORKER3) 'bash ~/sparkrun-recipes/arete-27b/run.sh'

arete-dry: arete-sync ## Print the Arete-27B docker command
	ssh -o BatchMode=yes -o ConnectTimeout=10 $(WORKER3) 'DRY_RUN=1 bash ~/sparkrun-recipes/arete-27b/run.sh'

arete-status: ## Is Arete-27B up on d23e?
	@ssh -o BatchMode=yes -o ConnectTimeout=10 $(WORKER3) 'docker ps --format "d23e: {{.Names}} {{.Status}} {{.Image}}"' | grep -w arete-27b || echo "d23e: arete-27b not running"

logs-arete: ## Follow Arete-27B's log
	ssh -o BatchMode=yes -o ConnectTimeout=10 $(WORKER3) 'docker logs -f arete-27b'

stop-arete: ## Stop Arete-27B (frees d23e for the 4-node lanes)
	-ssh -o BatchMode=yes -o ConnectTimeout=10 $(WORKER3) 'bash ~/sparkrun-recipes/arete-27b/stop.sh'

flush4: d23e-free ## flush on all four nodes (the 4-node lanes' prerequisite; refuses while d23e serves Super VL on its own)
	@$(MAKE) --no-print-directory flush WORKERS="$(WORKERS4)"

cache-flusher4: ## cache-flusher on all four nodes
	@$(MAKE) --no-print-directory cache-flusher WORKERS="$(WORKERS4)"

# GLM-5.3-Flash on TensorFold, FOUR nodes: the kit's upstream tp4 branch (d220030, EXPERIMENTAL upstream, reviewed
# 2026-10-13), cloned on its own as ~/src/glm53-tensorfold-miaai-tp4 so the 2-node lane keeps main. It is v1.10 + ten
# TP2-4 patches (0098-0109: the RoCE all-gather relayed round the ring, split-prefill exchanges round it, own-row DSA
# front, micro-batches, decode side stream); it lacks main's later BadAd84 kernels and FILL_ROWS.
# start-tp4-switchless.sh = start.sh with TP=4 COMM=roce FABRIC_EXPECT=ring: it finds the ring from the shared subnets
# and refuses workers out of ring order. scripts/local.sh: WORKER d306 (link C), WORKER2 the atom (across: its ring0
# 10.100.0.3), WORKER3 d23e (link D), MASTER_ADDR/SOCKET_IFNAME on ring0, its own IMAGE tag
# (tensorfold-glm53:v0.6.0-tp4, so the 2-node lane's image is untouched) and SERVED_NAME GLM-5.3-Flash-EXL3-TP4.
# Container glm53-flash-tf on every rank, :8888. Kit defaults: 8 at once, KV pool 32 GiB, DFlash2.
GLM_TF4_DIR := $(HOME)/src/glm53-tensorfold-miaai-tp4

glm-tf-tp4: flush4 cache-flusher4 ## Launch GLM-5.3-Flash on TensorFold on FOUR nodes (tp4 branch, switchless ring, experimental, :8888, 1M ctx, served GLM-5.3-Flash-EXL3-TP4)
	cd $(GLM_TF4_DIR) && ./start-tp4-switchless.sh

glm-tf-tp4-dry: ## Print the ring found and every rank's docker command for the 4-node TensorFold lane (DRY_RUN=1; writes only NCCL graph files)
	cd $(GLM_TF4_DIR) && DRY_RUN=1 ./start-tp4-switchless.sh

glm-tf-tp4-status: ## Is the 4-node TensorFold lane serving (all four ranks)?
	@docker ps --filter name=glm53-flash-tf --format "f31f: {{.Names}} {{.Status}} {{.Image}}"
	@for w in $(WORKERS4); do ssh -o BatchMode=yes -o ConnectTimeout=5 $$w "docker ps --filter name=glm53-flash-tf --format '$$w: {{.Names}} {{.Status}} {{.Image}}'"; done

logs-glm-tf-tp4: ## Tail the 4-node TensorFold rank-0 container
	docker logs -f --tail 200 glm53-flash-tf

stop-glm-tf-tp4: ## Stop the 4-node TensorFold lane (the tp4 clone's stop.sh: all four ranks)
	-cd $(GLM_TF4_DIR) && ./stop.sh

# DeepSeek-V4.1-Flash NATIVE weights on FOUR nodes: MiaAI-Lab/DeepSeek-v4.1-Flash-DGX-Sparks @ 64b02de (SGLang, AGPL-3.0;
# weights deepseek-ai/DeepSeek-V4.1-Flash-1017, MIT), ~/src/ds41-sglang-miaai, its TP4 profile: start-tp4.sh = start.sh
# with .env.tp4 (= .env.tp4.example + a LEO block at the end that wins), state-tp4/, logs-tp4/.
# Switchless ring: NCCL_SWITCHLESS_RING_ONLY=1 with a
# patched NCCL 2.30.7 (FujitsuPolycom/sparkring dual-PCI-domain patch, built by ~/src/build-nccl-ring.sh, identical
# ~/nccl-2.30.7 on all four nodes, bind-mounted over the image's pip NCCL), NCCL ring in rank order f31f -> d306 ->
# atom -> d23e, bootstrap (Gloo, NCCL socket, DIST_INIT_ADDR) on ring0. Image dsv41-4x-spark:local from
# `./start-tp4.sh build` on all four (rollback tag dsv41-4x-spark:cad252b), EP_SIZE=2; full local checkpoint on every node
# (~/NewModels/DeepSeek-V4.1-Flash-1017, NFS_SHARE=0, workers through the dsv41-local-weights-1017 bind volume);
# Engram rows r?of4 in ~/dsv41-engram-1017 (the fb2764a5 weights and packs were deleted 2026-10-19); 1M ctx,
# 8M-token KV pin, 16 running requests, :8000 behind API_KEY. The kit's stop removes containers by the SUBSTRING
# dsv41-; that once also caught the 2-node EXL3 lane's dsv41-exl3-* (retired 2026-10-18).
DS41X4_DIR := $(HOME)/src/ds41-sglang-miaai

ds41x4-pack: ## One-time/after a TP or weights change: pack each rank's Engram rows (r?of4, ~50 GB/node) to NVMe on all four nodes
	cd $(DS41X4_DIR) && ./start-tp4.sh pack

ds41x4-doctor: ## Preflight the DS4.1 4-node ring lane (ssh, docker, IB ports + common GID, patched NCCL, weights, images; launches nothing)
	cd $(DS41X4_DIR) && ./start-tp4.sh doctor

ds41x4: flush4 cache-flusher4 ## Launch DeepSeek-V4.1-Flash native on FOUR nodes (MiaAI SGLang kit start-tp4.sh, switchless ring, TP4/EP2, 1M ctx, served deepseek-v4.1-flash-1017; boot ~13 min)
	cd $(DS41X4_DIR) && ./start-tp4.sh serve

ds41x4-status: ## Status of the DS4.1 4-node lane
	cd $(DS41X4_DIR) && ./start-tp4.sh status

logs-ds41x4: ## Tail the DS4.1 4-node head container
	cd $(DS41X4_DIR) && ./start-tp4.sh logs

stop-ds41x4: ## Stop the DS4.1 4-node lane (all four ranks; see the substring hazard above)
	-cd $(DS41X4_DIR) && ./start-tp4.sh stop

# DeepSeek-V4.1-Flash-1017 on TensorFold, FOUR nodes (added 2026-10-29): MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-
# TensorFold @ 476bbc7 (reviewed 2026-10-26 at 6beaad9 and 2026-10-29 to 476bbc7), ~/src/ds41-1017-tensorfold-miaai on the
# head only. Engine bertholomus/TensorFold @ 59402086 + 36 patches, kernel kit bertholomus/deepseek-v4.1-tensorfold-tp4-
# 4xgb10 @ 6033ea48 (MANIFEST-checked), image tensorfold-dsv41:native-<patches hash> built on the head from the NGC base
# pinned by digest in scripts/local.sh, docker save|load to the workers. start-switchless.sh = start.sh with
# FABRIC_EXPECT=ring; it runs scripts/prepare.sh itself when the prepared marker is stale (prepare needs hf: PATH below).
# Native 1017 weights @ 1bae0e10 hard-linked into HF_CACHE=~/hf-dsv41; the workers read the checkpoint, their ~80 GB rank
# weight file and the kit over NFS from f31f (nfs-kernel-server, /etc/exports.d/dsv41-1017.exports: ~/hf-dsv41 ro to the
# three ring addresses, NFS_PATH=/), and Engram's tables from their own ~/NewModels/DeepSeek-V4.1-Flash-1017.
# Bootstrap on ring0, 1M ctx per request, 2M-token pool, 16 at once, DSpark drafts, vision; API on f31f's tailnet :8888
# with NO auth (jspark3-api-guard), served DeepSeek-V4.1-Flash-1017. Thinking on, effort low|high|max (default max),
# off = enable_thinking false. Boot ~2.5 min. Container dsv41-1017-tf: the SGLang kit's stop (stop-ds41x4) removes by
# the SUBSTRING dsv41-, so it kills this lane too; this kit's stop.sh matches its exact name only.
DS41TF4_DIR := $(HOME)/src/ds41-1017-tensorfold-miaai

ds41-tf-tp4: flush4 cache-flusher4 ## Launch DeepSeek-V4.1-Flash-1017 on TensorFold on FOUR nodes (MiaAI 4x kit, switchless ring, 1M ctx, 16 at once, :8888 no auth, served DeepSeek-V4.1-Flash-1017; boot ~2.5 min)
	cd $(DS41TF4_DIR) && PATH="$(HOME)/.local/bin:$$PATH" ./start-switchless.sh

ds41-tf-tp4-dry: ## Print the ring found and every rank's docker command for the DS4.1 TensorFold lane (DRY_RUN=1; changes nothing)
	cd $(DS41TF4_DIR) && PATH="$(HOME)/.local/bin:$$PATH" DRY_RUN=1 ./start-switchless.sh

ds41-tf-tp4-status: ## Is the DS4.1 TensorFold lane serving (all four ranks)?
	@docker ps --filter name=dsv41-1017-tf --format "f31f: {{.Names}} {{.Status}} {{.Image}}"
	@for w in $(WORKERS4); do ssh -o BatchMode=yes -o ConnectTimeout=5 $$w "docker ps --filter name=dsv41-1017-tf --format '$$w: {{.Names}} {{.Status}} {{.Image}}'"; done

logs-ds41-tf-tp4: ## Tail the DS4.1 TensorFold rank-0 container
	docker logs -f --tail 200 dsv41-1017-tf

stop-ds41-tf-tp4: ## Stop the DS4.1 TensorFold lane (the kit's stop.sh: all four ranks by exact name; image, weights and NFS export stay)
	-cd $(DS41TF4_DIR) && ./stop.sh

# MiniMax-M3.1-Flash on FOUR nodes (added 2026-10-24): MiniMax's own QAT release (NVFP4 experts, MXFP8 dense, 252 GB,
# weights 76faee1b in ~/models/MiniMax-M3.1-Flash on every node) on vLLM's MiniMax-M3.1 image (PR 63232 build, pulled by
# digest, tagged vllm/vllm-openai:minimax-m31-flash-86f582da). Leo's public recipe leo-dcfa/minimax-m31-flash-4x-spark,
# copied to ~/src/minimax-m31-flash-4x-spark on every node with a git-ignored site.env (ring0 addresses, the API on the
# tailnet at :8000, its key in ~/.config/minimax-m31-flash/api.env). vLLM mp backend, TP4 over the switchless ring with
# the same patched NCCL 2.30.7 and NCCL env as ds41x4; Marlin experts, Triton sparse attention, fp8 KV pinned at
# 20 GiB a rank, 256K ctx, 8 at once, no DSpark. scripts/launch.sh preflights all four (weights, image, one NCCL build,
# no GPU process, swappiness 0, free memory), starts its own cache flushers, then ranks 3..0, and stops every rank if a
# node drops below 3 GiB free; boot ~6 min. Known issue: a STREAMED reply carries <mm:think>...</mm:think> inline in
# content (vLLM's minimax_m3 parser finds the marker in the template's thinking instructions); non-streamed replies
# come back split.
M31F_DIR := $(HOME)/src/minimax-m31-flash-4x-spark

minimax-x4: flush4 ## Launch MiniMax-M3.1-Flash on FOUR nodes (vLLM TP4, switchless ring, 256K ctx, served minimax-m3.1-flash, :8000 + key; boot ~6 min)
	cd $(M31F_DIR) && bash scripts/launch.sh

minimax-x4-status: ## Is the MiniMax 4-node lane up (all four ranks)?
	@docker ps --filter name=m31f-tp4 --format "f31f: {{.Names}} {{.Status}} {{.Image}}"
	@for w in $(WORKERS4); do ssh -o BatchMode=yes -o ConnectTimeout=5 $$w "docker ps --filter name=m31f-tp4 --format '$$w: {{.Names}} {{.Status}} {{.Image}}'"; done

logs-minimax-x4: ## Tail the MiniMax 4-node rank-0 container
	docker logs -f --tail 200 m31f-tp4

stop-minimax-x4: ## Stop the MiniMax 4-node lane (all four ranks and the recipe's cache flushers; weights, image and cache stay)
	-cd $(M31F_DIR) && bash scripts/stop.sh

# GLM-5.3-Flash FP4 on FOUR nodes (added 2026-11-02, Leo: "create two recipes nvfp4 glm with redhat and with fp4"):
# glm53-fp4-x4/ in this repo (README there), vLLM TP4 over the switchless ring with the MiniMax recipe's launcher,
# nccl.env and patched NCCL 2.30.7. Two variants of one container (glm53fp4-tp4, :8000 on the tailnet + key in
# ~/.config/glm53-fp4/api.env): redhat = RedHatAI/GLM-5.3-Flash-NVFP4 @ fbad79c0 on stock vLLM 0.32.0 (arm64, by digest);
# nvidia = nvidia/GLM-5.3-Flash-FP4-Local @ 76348ddb (ModelOpt mixed, QAD) on eugr/spark-vllm-b12x (by digest, b12x MoE).
# Weights in ~/models on all four. MTP 5, FP8 KV 24 GiB a rank, 256K ctx, 8 at once, text only.
GLM_FP4_DIR := $(HOME)/sparkrun-recipes/glm53-fp4-x4

glm-fp4-sync: ## Copy glm53-fp4-x4/ (scripts, variants, site.env) to the three ring workers
	for w in $(WORKERS4); do ssh -o BatchMode=yes $$w 'mkdir -p ~/sparkrun-recipes' && rsync -a --exclude '._*' $(GLM_FP4_DIR)/ "$${w}:sparkrun-recipes/glm53-fp4-x4/" || exit 1; done

glm-nvfp4-x4: flush4 glm-fp4-sync ## Launch GLM-5.3-Flash NVFP4 (RedHatAI) on FOUR nodes (vLLM 0.32 TP4, served glm-5.3-flash-nvfp4, :8000 + key)
	bash $(GLM_FP4_DIR)/scripts/launch.sh redhat

glm-fp4local-x4: flush4 glm-fp4-sync ## Launch GLM-5.3-Flash FP4-Local (NVIDIA, QAD) on FOUR nodes (eugr b12x vLLM TP4, served glm-5.3-flash-fp4-local, :8000 + key)
	bash $(GLM_FP4_DIR)/scripts/launch.sh nvidia

glm-nvfp4-x4-dry: ## Preflight + print every rank's docker command for the RedHat variant (starts nothing)
	DRY_RUN=1 bash $(GLM_FP4_DIR)/scripts/launch.sh redhat

glm-fp4local-x4-dry: ## Preflight + print every rank's docker command for the NVIDIA variant (starts nothing)
	DRY_RUN=1 bash $(GLM_FP4_DIR)/scripts/launch.sh nvidia

glm-fp4-x4-status: ## Is a GLM FP4 4-node lane up (all four ranks)?
	@docker ps --filter name=glm53fp4-tp4 --format "f31f: {{.Names}} {{.Status}} {{.Image}}"
	@for w in $(WORKERS4); do ssh -o BatchMode=yes -o ConnectTimeout=5 $$w "docker ps --filter name=glm53fp4-tp4 --format '$$w: {{.Names}} {{.Status}} {{.Image}}'"; done

logs-glm-fp4-x4: ## Tail the GLM FP4 4-node rank-0 container
	docker logs -f --tail 200 glm53fp4-tp4

stop-glm-fp4-x4: ## Stop either GLM FP4 4-node variant (all four ranks + the recipe's cache flushers; weights, images and caches stay)
	-bash $(GLM_FP4_DIR)/scripts/stop.sh

## --- lifecycle ------------------------------------------------------------

# Why `flush` and `patch-sparkrun` exist (written for the retired vLLM lanes; the reasons still hold on GB10):
# `flush` first, since 2026-09-05: NVRM refused part of the 6 GiB KV carve-out at
# boot (dmesg: NV_ERR_NO_MEMORY from _memdescAllocInternal @ mem_desc.c:1359, one
# second before vLLM logged "reserved 6.0 GiB memory for KV Cache") on nodes whose
# page cache had not been dropped. (vLLM's own "Available RAM: ~20 GiB" line at
# weight-load start is NOT evidence of that — it prints the same figure flushed or
# not; read /proc/meminfo instead.) vLLM does not notice: it served short prompts for 4.5 h, then the
# first ~25K-context decode stalled (`RPC call to sample_tokens timed out`, no
# traceback on either rank, worker rank 3 GB into swap). Upstream's KV-hunt record
# calls this the phantom reserve; its rule is drop_caches on every rank right
# before launch. After a launch, `sudo dmesg -T | grep NV_ERR_NO_MEMORY` must be
# clean at the "reserved" second and a >=28K-token prompt must pass — a short
# prompt cannot see this. If NVRM still refuses, the next lever is the pin itself:
# kv_cache_memory 5905580032 (5.5 GiB, upstream's stable TP2 record) in the yaml.
#
# `patch-sparkrun` too, since 2026-09-05: the relaunch after that stall failed in
# gloo's first barrier, and the reason turned out to be the control plane, not
# memory. sparkrun puts the torch master address AND every host's GLOO/NCCL/TP
# socket pin on the default-route interface — here wlP9s9, because the 10GbE
# ports have no carrier — and the Optus mesh black-holes Spark<->Spark Wi-Fi
# after a roam (ARP for the peer resolves to the satellite's MAC; 100% loss on
# 192.168.0.x while 10.100.200.x is clean). vLLM's own get_ip() follows the
# default route too (the engine core's mq_connect_ip: scheduler broadcast and
# worker responses), so moving only master-addr/gloo left a launch hanging
# silently after "reserved 6.0 GiB". tools/patch_sparkrun_wifi.py makes
# sparkrun's two detect scripts substitute the up RDMA netdev for a wireless
# default interface and its env builder emit VLLM_HOST_IP per host, so the whole
# control plane rides the CX7 link like NCCL already does. Verify after a launch:
#   docker inspect <node_0> | grep -E "VLLM_HOST_IP|GLOO_SOCKET_IFNAME" -> 10.100.200.2 / enp1s0f1np1
#   grep mq_connect_ip /tmp/sparkrun_serve.log (in-container)         -> 10.100.200.2, not 192.168.0.120
# Cabling the 10GbE ports would make the patch redundant (wired default route).
patch-sparkrun: ## Keep sparkrun's torch/gloo control plane off Wi-Fi (idempotent; re-run after `sparkrun update`)
	python3 tools/patch_sparkrun_wifi.py

# `flush` refuses to run when vm.swappiness is not 0 on BOTH nodes (added
# 2026-09-08). tonyd2wild's GLM README calls swappiness=0 mandatory on these
# 121 GiB unified-memory nodes and warns it does not survive a reboot: at the
# default (60) the kernel pages vLLM out mid-load (UVM livelock in their fleet).
# Here the reboot of 2026-09-07 05:32 silently reset both nodes to 60; every
# load then pushed 3-6 GB into swap, which opened earlyoom's `-s 80` swap gate,
# after which any dip under 2% MemAvailable kills vLLM (GLM's head rank was
# SIGTERM'd that way on 2026-09-08 16:00:35, 4 s before ready, while a
# checkpoint download ran on the head). Persisted now in
# /etc/sysctl.d/99-spark-swappiness.conf on both nodes; this guard catches the
# next time it is not. Fix: sudo sysctl vm.swappiness=0 on the node named.
flush: ## Drop the page cache on every node in WORKERS + the head (GB10 UMA: NVRM needs physically free memory for the KV slab); refuses if vm.swappiness != 0
	@bad=""; h=$$(cat /proc/sys/vm/swappiness); [ "$$h" = "0" ] || bad="head=$$h"; \
	for w in $(WORKERS); do s=$$(ssh -o BatchMode=yes -o ConnectTimeout=10 $$w cat /proc/sys/vm/swappiness 2>/dev/null || echo unreachable); \
	  [ "$$s" = "0" ] || bad="$$bad $$w=$$s"; done; \
	if [ -n "$$bad" ]; then \
	  echo "REFUSING TO LAUNCH: vm.swappiness must be 0 on every node, got:$$bad (see the comment above flush:)." >&2; \
	  echo "  fix: sudo sysctl vm.swappiness=0 && echo vm.swappiness=0 | sudo tee /etc/sysctl.d/99-spark-swappiness.conf   (on the node named)" >&2; exit 1; fi
	sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null
	for w in $(WORKERS); do ssh -o BatchMode=yes -o ConnectTimeout=10 $$w 'sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null' || exit 1; done
	@echo "MemAvailable after flush:"; grep MemAvailable /proc/meminfo; for w in $(WORKERS); do ssh -o BatchMode=yes $$w grep MemAvailable /proc/meminfo; done

# tonyd2wild's cache_flusher.sh (GLM repo @ 050081d, NVIDIA KB 5776 remedy),
# adopted 2026-09-08 as tools/cache_flusher.sh: for 25 min after a launch it
# drops the page cache on each node whenever Cached passes 40 GiB, so NVRM can
# carve the KV slab out of physically free memory. `flush` only clears the
# cache once, before the 10-minute load refills it; upstream runs this
# alongside every boot. Every launch target depends on it. A second start
# replaces the first (pidfile); it exits on its own. Logs:
# ~/bench/cache-flusher-<host>.log on each node.
cache-flusher: ## Run tonyd2wild's page-cache flusher on the head + WORKERS for the next 25 min (flushes whenever Cached > 40 GiB)
	for w in $(WORKERS); do rsync -a tools/cache_flusher.sh $$w:cache_flusher.sh || exit 1; done
	nohup bash tools/cache_flusher.sh > /dev/null 2>&1 < /dev/null &
	for w in $(WORKERS); do ssh -o BatchMode=yes -o ConnectTimeout=10 $$w 'nohup bash ~/cache_flusher.sh > /dev/null 2>&1 < /dev/null &'; done
	@echo "cache flusher running on the head + $(WORKERS) for 25 min (logs: ~/bench/cache-flusher-<host>.log)"

stop-cache-flusher: ## Stop the page-cache flusher on every node (it also exits by itself after 25 min)
	-[ -f $(HOME)/.cache_flusher.pid ] && kill $$(cat $(HOME)/.cache_flusher.pid) 2>/dev/null; true
	-for w in $(WORKERS4); do ssh -o BatchMode=yes -o ConnectTimeout=10 $$w '[ -f ~/.cache_flusher.pid ] && kill $$(cat ~/.cache_flusher.pid) 2>/dev/null; true'; done

stop: ## Stop all workloads on the cluster (sparkrun lanes + the TensorFold GLM and DS4.1, SGLang DS4.1 and MiniMax lanes, 2- and 4-node; not d23e's standalone lane)
	$(SPARKRUN) stop --all --cluster $(CLUSTER)
	-cd $(GLM_TF4_DIR) && ./stop.sh
	-cd $(DS41X4_DIR) && [ -f .env.tp4 ] && ./start-tp4.sh stop
	-cd $(DS41TF4_DIR) && [ -f scripts/local.sh ] && ./stop.sh
	-cd $(M31F_DIR) && [ -f site.env ] && bash scripts/stop.sh
	-[ -f $(GLM_FP4_DIR)/site.env ] && bash $(GLM_FP4_DIR)/scripts/stop.sh
	-$(MAKE) --no-print-directory stop-cache-flusher

status: ## Show running sparkrun containers (+ the kit containers on the head, the worker and the two ring nodes)
	$(SPARKRUN) status --cluster $(CLUSTER)
	@docker ps --format '{{.Names}} (head): {{.Status}}  {{.Image}}' 2>/dev/null || true
	@ssh -o BatchMode=yes -o ConnectTimeout=5 $(WORKER) "docker ps --format '{{.Names}} (worker, d306): {{.Status}}  {{.Image}}'" 2>/dev/null || true
	@ssh -o BatchMode=yes -o ConnectTimeout=5 $(WORKER2) "docker ps --format '{{.Names}} (worker2, atom): {{.Status}}  {{.Image}}'" 2>/dev/null || true
	@ssh -o BatchMode=yes -o ConnectTimeout=5 $(WORKER3) "docker ps --format '{{.Names}} (worker3, d23e): {{.Status}}  {{.Image}}'" 2>/dev/null || true

logs: ## Tail the running workload's logs (or a specific one: make logs TARGET=<job-id|recipe>)
	@target="$(TARGET)"; \
	if [ -z "$$target" ]; then \
 target=$$($(SPARKRUN) status --cluster $(CLUSTER) 2>/dev/null \
			| sed -n 's/.*\[\([0-9a-f]\{6,\}\)\].*/\1/p' | head -1); \
	fi; \
	if [ -z "$$target" ]; then \
 echo "No workload running on cluster '$(CLUSTER)' — nothing to tail (try 'make status')."; \
 exit 1; \
	fi; \
	echo "sparkrun logs $$target"; \
	$(SPARKRUN) logs $$target

list: ## List available recipes
	$(SPARKRUN) list
