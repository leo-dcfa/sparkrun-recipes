# Makefile — convenience wrappers for the lanes Leo runs day-to-day on the GB10 homelab
# (spark-f31f head; 4-node lanes on the four GB10s over the switchless CX7 ring; the CRS804 switch was retired 2026-11-30).
#
# make glm-fp4local-dflash2-x4         # GLM-5.3-Flash FP4-Local (NVIDIA) + DFlash2 on all four nodes (vLLM), :8000 + key; also glm-fp4local-x4 (MTP) / glm-nvfp4-x4 (RedHatAI, broken)
# make stop                            # stop everything on the cluster
#
# No sparkrun recipe is launched from here any more: recipes/, docker/ and the local registry manifest were removed
# 2026-12-09 (unused, and every one passed --trust-remote-code). sparkrun is still called by stop / status / logs / list.

SPARKRUN ?= sparkrun
# sparkrun cluster: all four nodes by their ring0 10.100.0.x addresses (renamed from leo-azl-switch 2026-12-07; no switch since 2026-11-30)
CLUSTER  ?= leo-azl-ring

# sparkrun lives in ~/.local/bin, which non-interactive shells (e.g.
# `ssh spark-f31f make -C sparkrun-recipes ds41f-tp4`) don't have on PATH — without
# this, make dies with the unhelpful "make: sparkrun: No such file or directory".
export PATH := $(HOME)/.local/bin:$(PATH)

# Retired lanes, for the record (targets and recipes are in git history):
# (DeepSeek-V4-Flash retired 2026-10-17 at Leo's request ("remove ds4 flash please"): `make deepseek`
#  (Vision-Exp + DSpark MTP on MiaAI-Lab's kit, ~/src/miaai-ds4-dspark), its rollback `make deepseek-sparkrun`
#  (tonyd2wild's recipe), `deepseek-dry`, `stop-deepseek` and the `make stop` hook, with the recipes, mods and
#  Dockerfiles only they used. The pre-0731 lanes went 2026-08-19, 0731 2026-09-01. All in git history; the
#  clones' site files are in ~/src/.retired/ds4-flash-site-20261017.tgz. DeepSeek V4.1 is the DeepSeek here now.)
# (MiniMax-M2.7 retired 2026-08-29 — was @official/minimax-m2.7-nvfp4-vllm; Leo stopped using it.)
# (MiniMax-M3 REAP25 retired 2026-07-24 — was @experimental/minimax-m3-v0-nvfp4-2x-reap25.)
# (MiniMax-M3.1-Flash x4 retired 2026-12-03: was `make minimax-x4`, the leo-dcfa/minimax-m31-flash-4x-spark recipe; weights and
#  image removed from all four nodes to make room. Site files in ~/src/.retired/minimax-m31-flash-site-20261203.tgz.)
# (Spark Qwen lanes retired 2026-07-24 — were @official/qwen3.6-27b-fp8-mtp-vllm
# and recipes/qwen3.6-35b-a3b-nvfp4-fast.yaml (yaml removed 2026-12-09).
#  Qwen3.8-Flash-Next came back 2026-09-03 as `make qwen38fn`, itself retired 2026-10-18, see below.)
# (Hy3-295B, MiMo-V2.5 Omni, Inkling-Small (+ the inkling-eugr spark-vllm-docker
#  fallback) and Step-3.7-Flash retired 2026-09-04 — Leo stopped using them.
#  Were recipes/hy3-295b-nvfp4.yaml, recipes/mimo-v2.5-omni.yaml,
#  recipes/inkling-small-nvfp4.yaml (+ ~/spark-vllm-docker) and
#  recipes/step-3.7-flash-nvfp4.yaml; the yamls were removed 2026-12-09,
#  the targets are in git history. LiteLLM entries removed the same day.)
# (2026-12-09: the rest of recipes/ went too: mimo-v2.5-dflash, laguna-s-2.1-dflash, laguna-s-2.1-fp8-dflash and
#  ornith-1.0-397b never had targets here; docker/ held only the Hy3 and Step-3.7 image builds.)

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

# The first worker (d306), by its ring0 address 10.100.0.1.
WORKER ?= 10.100.0.1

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
WORKER3 ?= 10.100.0.4
WORKERS ?= $(WORKER)
# The 4-node lanes reach every worker on ring0, routed the same way on the ring and on the CRS804 switch.
WORKERS4 := 10.100.0.1 $(WORKER2) $(WORKER3)
# Which CX7 fabric the nodes are set up for: /etc/cx7-fabric, written by ~/cx7-switch.sh (switch) or its --undo (ring).
CX7_FABRIC := $(shell cat /etc/cx7-fabric 2>/dev/null || echo ring)

.PHONY: help stop status logs list flush patch-sparkrun cache-flusher stop-cache-flusher \
        flush4 cache-flusher4 \
        glm-fp4-sync glm-nvfp4-x4 glm-fp4local-x4 glm-nvfp4-x4-dry glm-fp4local-x4-dry glm-fp4-x4-status logs-glm-fp4-x4 stop-glm-fp4-x4 \
        glm-fp4local-dflash2-x4 glm-fp4local-dflash2-x4-dry \
        ergo-tp4 ergo-tp4-status logs-ergo-tp4 stop-ergo-tp4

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
# (d23e solo lanes retired 2026-11-18 at Leo's request: Nemotron 3.5 Super VL (make nemotron-super-vl) and Arete-27B
# (make arete, never launched), with the d23e-free guard that kept the 4-node lanes off a busy d23e.)

flush4: ## flush on all four nodes (the 4-node lanes' prerequisite)
	@$(MAKE) --no-print-directory flush WORKERS="$(WORKERS4)"

cache-flusher4: ## cache-flusher on all four nodes
	@$(MAKE) --no-print-directory cache-flusher WORKERS="$(WORKERS4)"

# (Retired 2026-12-07 at Leo's request ("remove it", TensorFold): both TensorFold GLM-5.3-Flash lanes, `make glm-tf-tp4`
#  (Mia's EXL3 4bpw on TensorFold v0.6.0 + 107 patches) and `make glm-fp4-tf-tp4` (NVIDIA FP4-Local on native TensorFold
#  1.3.4). Gone: the recipe clones ~/src/glm53-flash-tensorfold-4x-spark and ~/src/glm53-flash-fp4-tensorfold-4x-spark, their
#  GitHub repos, the images, the EXL3 checkpoint and the TensorFold caches on all four nodes. GLM-5.3-Flash is now
#  `make glm-fp4local-dflash2-x4` (vLLM) below. Targets are in git history.)

# (Retired 2026-11-25 at Leo's request ("I want to have my own recipes only now"): the MiaAI SGLang DS4.1 lane `make ds41x4`
#  (+ -pack/-doctor/-status, logs-, stop-; ~/src/ds41-sglang-miaai, images dsv41-4x-spark:*, the dsv41-local-weights-1017
#  volumes) and the gr8 FULL GLM-5.3 lane `make gr8-tp4` (bertholomus/glm-5.3-exlr8-4x-spark; clones, image and the model
#  volumes on all four nodes). Gone with them, never in this Makefile: MiaAI's Qwen dual/single, full GLM, Nemotron Bolt and
#  Ornith TensorFold kits. Site files: ~/src/.retired/mia-kits-gr8-site-<host>-20261125.tgz. Targets are in git history.
#  The same day the MiaAI DS4.1 TensorFold lane `make ds41-tf-tp4` went too (clone, image, rank files, ~/dsv41-engram-1017,
#  the dsv41-hf volumes; site file in ~/src/.retired/ds41-1017-tensorfold-site-20261125.tgz). DS4.1 is `make ds41f-tp4`.)

# DeepSeek-V4.1-Flash-1214 (rev 8108c1f4, since 2026-12-15; 1017 before, deleted) on vLLM, FOUR nodes, via
# christopherowen/spark-ds41f release 1209 (since 2026-12-10; 1120 before) + Leo's site branch leo-1209 on top: no passwordless
# sudo (memguard as a systemd --user unit, linger on; drop_caches + compact_memory through two narrow sudoers rules), Gloo/TP/NCCL
# on ring0, no GLP, the stock 6.17 4K kernel at 1M ctx / 16 seqs / KV 10.5 GiB. ~/src/spark-ds41f on all four; origin = a local
# bare mirror ~/git/spark-ds41f.git on each node (f31f's remote `upstream` = GitHub; push leo-1209 to the workers' mirrors, then
# `cluster sync --apply`). Weights in ~/hf-dsv41/hub on every node (config/cluster.json "model"). Image spark-ds41f:1209 built
# here (bin/spark build image --apply) and copied by `cluster sync`. Serves 0.0.0.0:8888 with NO auth, served name
# deepseek-v4.1-flash: jspark3-api-guard (nft) is the access control.
# Bench 2026-12-15 (1214): c1 structured 210 / code 163 / prose 104 tok/s, 4x prose 329 / code 494, 16x prose 859 aggregate,
# prefill ~8.0-8.9k tok/s 32K-128K (1017 on 1209, 2026-12-10: 201 / 147 / 112, 347 / 503, 945, ~8.5-8.7k).
DS41F_DIR := $(HOME)/src/spark-ds41f
DS41F := cd $(DS41F_DIR) && env -u GITHUB_TOKEN -u GH_TOKEN -u HF_TOKEN bin/spark --cluster-config config/cluster.json

ds41f-tp4: ## Launch DeepSeek-V4.1-Flash-1214 on spark-ds41f (vLLM) on FOUR nodes (switchless ring, 1M ctx, 16 at once, :8888 no auth behind jspark3-api-guard, served deepseek-v4.1-flash; boot ~3 min warm, ~25 min after a JIT cache clear)
	@systemctl is-active --quiet jspark3-api-guard || { echo "jspark3-api-guard is not active: :8888 would be open to the LAN"; exit 1; }
	@other=$$(docker ps --format '{{.Names}}' | grep -v '^spark-ds41f$$'); [ -z "$$other" ] || { echo "another lane runs on the head ($$other): make stop first"; exit 1; }
	@for w in $(WORKERS4); do other=$$(ssh -o BatchMode=yes -o ConnectTimeout=10 $$w "docker ps --format '{{.Names}}'" | grep -v '^spark-ds41f$$'); [ -z "$$other" ] || { echo "another lane runs on $$w ($$other): make stop first"; exit 1; }; done
	$(DS41F) cluster start --replace --apply

ds41f-tp4-plan: ## Preflight and print the spark-ds41f start plan (changes nothing)
	$(DS41F) cluster start --verbose

ds41f-tp4-status: ## Is the spark-ds41f lane serving (containers on every node + the head's API)?
	$(DS41F) status
	@curl -s -m 5 http://127.0.0.1:8888/v1/models | grep -q deepseek-v4.1-flash && echo "API: serving on :8888" || echo "API: not answering on :8888"

logs-ds41f-tp4: ## Follow the spark-ds41f rank-0 container
	docker logs -f --tail 200 spark-ds41f

stop-ds41f-tp4: ## Stop the spark-ds41f lane (exact containers + memguards on all four; containers kept for inspection, image and weights stay)
	-$(DS41F) cluster stop --apply

# Amazon Ergo 1.1T on FOUR nodes (added 2026-12-10): Leo's fork leo-dcfa/spark-ergo (vLLM + EXL3, branch leo-hardened),
# serving MiaAI's 2.5 bpw EXL3 quant sharded for TP4, one locked-down container per rank (spark-ergo-r0..r3: uid 2000, no
# capabilities, read-only image, offline). Each node holds its own rank's shard, the drafter and a generated launch script
# under ~/spark-ergo (head: launch/r0.sh, workers: launch-rN.sh; made from `spark-ergo render` by ~/spark-ergo/mk_launch.py).
# API on the head's tailnet address :8000 with a key (~/spark-ergo/api.env, mode 600, never in this repo). Served name
# amazon-ergo-tp4-ring-exl3-250, 512K ctx, thinking on or off only. Ready ~3 min after launch.
ERGO_DIR := $(HOME)/spark-ergo
ERGO_SERVED := amazon-ergo-tp4-ring-exl3-250

ergo-tp4: ## Launch Amazon Ergo 1.1T (EXL3 2.5 bpw) on spark-ergo (vLLM) on FOUR nodes (switchless ring, 512K ctx, :8000 on the tailnet + key, served amazon-ergo-tp4-ring-exl3-250; ready ~3 min)
	@[ -s $(ERGO_DIR)/api.env ] || { echo "$(ERGO_DIR)/api.env is missing: the API would have no key"; exit 1; }
	@other=$$(docker ps --format '{{.Names}}'); [ -z "$$other" ] || { echo "another lane runs on the head ($$other): make stop first"; exit 1; }
	@for w in $(WORKERS4); do other=$$(ssh -o BatchMode=yes -o ConnectTimeout=10 $$w "docker ps --format '{{.Names}}'") || { echo "$$w is unreachable"; exit 1; }; [ -z "$$other" ] || { echo "another lane runs on $$w ($$other): make stop first"; exit 1; }; done
	@$(MAKE) --no-print-directory flush4
	-@docker rm -f spark-ergo-r0 >/dev/null 2>&1
	bash $(ERGO_DIR)/launch/r0.sh
	@i=1; for w in $(WORKERS4); do ssh -o BatchMode=yes -o ConnectTimeout=10 $$w "docker rm -f spark-ergo-r$$i >/dev/null 2>&1; bash ~/spark-ergo/launch-r$$i.sh" || exit 1; i=$$((i+1)); done
	@echo "Ergo launched on all four ranks; the API answers about 3 min from now (make ergo-tp4-status)."

ergo-tp4-status: ## Is the Ergo lane serving (each rank's container, last log lines and memory + the head's API)?
	@bash $(ERGO_DIR)/ergo-status.sh 3
	@. $(ERGO_DIR)/api.env; ip=$$(tailscale ip -4 2>/dev/null | head -1); curl -s -m 5 -H "Authorization: Bearer $$VLLM_API_KEY" http://$$ip:8000/v1/models | grep -q $(ERGO_SERVED) && echo "API: serving on :8000" || echo "API: not answering on :8000"

logs-ergo-tp4: ## Follow the Ergo rank-0 container
	docker logs -f --tail 200 spark-ergo-r0

stop-ergo-tp4: ## Stop the Ergo lane (removes the four rank containers; image, shards and cache stay)
	-@docker rm -f spark-ergo-r0 2>/dev/null
	-@i=1; for w in $(WORKERS4); do ssh -o BatchMode=yes -o ConnectTimeout=10 $$w "docker rm -f spark-ergo-r$$i 2>/dev/null"; i=$$((i+1)); done; true

# GLM-5.3-Flash FP4 on FOUR nodes (added 2026-11-02, Leo: "create two recipes nvfp4 glm with redhat and with fp4"):
# glm53-fp4-x4/ in this repo (README there), vLLM TP4 over the switchless ring with the MiniMax recipe's launcher,
# nccl.env and patched NCCL 2.30.7. Two variants of one container (glm53fp4-tp4, :8000 on the tailnet + key in
# ~/.config/glm53-fp4/api.env): redhat = RedHatAI/GLM-5.3-Flash-NVFP4 @ fbad79c0 on stock vLLM 0.32.0 (arm64, by digest);
# nvidia = nvidia/GLM-5.3-Flash-FP4-Local @ 76348ddb (ModelOpt mixed, QAD) on eugr/spark-vllm-b12x (by digest, b12x MoE).
# Weights in ~/models on all four. MTP 5, FP8 KV 24 GiB a rank, 1M ctx (256K before 2026-12-13), 8 at once, text only.
GLM_FP4_DIR := $(HOME)/sparkrun-recipes/glm53-fp4-x4

glm-fp4-sync: ## Copy glm53-fp4-x4/ (scripts, variants, site.env) to the three ring workers
	for w in $(WORKERS4); do ssh -o BatchMode=yes $$w 'mkdir -p ~/sparkrun-recipes' && rsync -a --exclude '._*' $(GLM_FP4_DIR)/ "$${w}:sparkrun-recipes/glm53-fp4-x4/" || exit 1; done

glm-nvfp4-x4: flush4 glm-fp4-sync ## Launch GLM-5.3-Flash NVFP4 (RedHatAI) on FOUR nodes (vLLM 0.32 TP4, served glm-5.3-flash-nvfp4, :8000 + key)
	bash $(GLM_FP4_DIR)/scripts/launch.sh redhat

glm-fp4local-x4: flush4 glm-fp4-sync ## Launch GLM-5.3-Flash FP4-Local (NVIDIA, QAD) on FOUR nodes (eugr b12x vLLM TP4, served glm-5.3-flash-fp4-local, :8000 + key)
	bash $(GLM_FP4_DIR)/scripts/launch.sh nvidia
glm-fp4local-dflash2-x4: flush4 glm-fp4-sync ## Launch GLM-5.3-Flash FP4-Local (NVIDIA) with DFlash2 drafts on FOUR nodes: the GLM lane wired in LiteLLM since 2026-12-07 (eugr b12x vLLM TP4, served glm-5.3-flash-fp4-local, :8000 + key; boot ~17 min)
	bash $(GLM_FP4_DIR)/scripts/launch.sh nvidia-dflash2


glm-nvfp4-x4-dry: ## Preflight + print every rank's docker command for the RedHat variant (starts nothing)
	DRY_RUN=1 bash $(GLM_FP4_DIR)/scripts/launch.sh redhat

glm-fp4local-x4-dry: ## Preflight + print every rank's docker command for the NVIDIA variant (starts nothing)
	DRY_RUN=1 bash $(GLM_FP4_DIR)/scripts/launch.sh nvidia
glm-fp4local-dflash2-x4-dry: ## Preflight + print every rank's docker command for the NVIDIA + DFlash2 variant (starts nothing)
	DRY_RUN=1 bash $(GLM_FP4_DIR)/scripts/launch.sh nvidia-dflash2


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

stop: ## Stop all workloads on the cluster (sparkrun lanes + the spark-ds41f DS4.1, GLM FP4 (vLLM) and Ergo lanes, 2- and 4-node; not d23e's standalone lane)
	$(SPARKRUN) stop --all --cluster $(CLUSTER)
	-[ -f $(DS41F_DIR)/config/nodes-ring4.local.json ] && $(MAKE) --no-print-directory stop-ds41f-tp4
	-[ -f $(GLM_FP4_DIR)/site.env ] && bash $(GLM_FP4_DIR)/scripts/stop.sh
	-$(MAKE) --no-print-directory stop-ergo-tp4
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

list: ## List the recipes of the sparkrun registries enabled on this node (none of them local)
	$(SPARKRUN) list
