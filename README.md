# Leo's local sparkrun recipes

Local recipe registry for the DGX Spark homelab (2x GB10, nodes `spark-f31f`
`169.254.225.22` + `spark-d306` `169.254.17.50`, linked over ConnectX-7).

```
sparkrun-recipes/
├── .sparkrun/registry.yaml          # registry manifest (name: local)
└── recipes/
    ├── mimo-v2.5-dflash.yaml        # MiMo-V2.5 NVFP4 + DFlash recipe
    ├── mimo-v2.5-dflash.env         # standalone env file (mirrors the recipe env: block)
    ├── ornith-1.0-397b.yaml         # Ornith-1.0-397B INT4 (W4A16 AutoRound) recipe
    ├── ornith-1.0-397b.env          # standalone env file (mirrors the recipe env: block)
    ├── hy3-295b-nvfp4.yaml          # Hy3-295B (Hunyuan 3) NVFP4-W4A16 + MTP recipe
    ├── hy3-295b-nvfp4.env           # standalone env file (mirrors the recipe env: block)
    └── mods/                        # recipe mods (empty for now)

docker/
└── Dockerfile.hy3                  # builds the local eugr/spark-vllm:hy3-opensource image
```

## Running

By file path (works immediately, no registration):

```bash
sparkrun run sparkrun-recipes/recipes/mimo-v2.5-dflash.yaml \
  --tp 2 --hosts 169.254.225.22,169.254.17.50
```

By name (after registering this dir as a registry — see below):

```bash
sparkrun run mimo-v2.5-dflash --tp 2 --cluster <your-2node-cluster>
```

## Registering as a local registry

This folder is a git repo with a `.sparkrun/registry.yaml` manifest, so sparkrun
can treat it like any other registry (git can clone from a local path):

```bash
sparkrun registry add /home/leo/sparkrun-recipes
sparkrun registry update
sparkrun list | grep -iE 'mimo|ornith'
```

To remove it later: `sparkrun registry remove local`.

> **DeepSeek-V4-Flash is retired (2026-10-17, Leo: "remove ds4 flash please").** Its local recipes
> (`deepseek-v4-flash-0731`, `deepseek-v4-flash-vision-exp`, their mods and DSpark Dockerfiles) and the
> `make deepseek*` targets are in git history. DeepSeek V4.1 (`make ds41`, `make ds41x4`) is the DeepSeek here.

> **MiniMax-M3 (REAP-25) is a published experimental recipe.** `make m3` runs
> `@experimental/minimax-m3-v0-nvfp4-2x-reap25` — MiniMax **M3 v0** in NVFP4,
> 25%-expert-pruned with Cerebras [REAP](https://arxiv.org/abs/2510.13999)
> (`sparkarena/Minimax-M3-v0-NVFP4-REAP25`, ~93.5B params / 43.5 GB weights). Note it
> runs on the **sglang** runtime (not vLLM) via the `scitrera/dgx-spark-sglang-mm:v0`
> container, cross-node **TP2**. Like the DeepSeek recipe it lives in the published
> `experimental` registry, so there's no local YAML here — inspect it with
> `sparkrun show @experimental/minimax-m3-v0-nvfp4-2x-reap25`. It's **experimental /
> unverified on this host**: the default `max_model_len` is a conservative `32768`
> (fit estimate shows ~40× headroom, up to ~1.33M tokens), and GMU defaults to `0.81`
> — at/under the homelab `0.85` ceiling, so leave it there. Sister variants exist in
> the same registry: `…-2x-reap50` (50%-pruned) and `…-4x` (unpruned, 4-node). Run
> `make m3-dry` before launching.

## mimo-v2.5-dflash — caveats

Community recipe from
[DoctorMasterNewb/vLLM-Mimo-V2.5-Dflash-2x-DGX-Spark](https://github.com/DoctorMasterNewb/vLLM-Mimo-V2.5-Dflash-2x-DGX-Spark):
Xiaomi **MiMo-V2.5** (`lukealonso/MiMo-V2.5-NVFP4`, NVFP4 weights, ~170 GB)
served across both Sparks with a **DFlash block-diffusion drafter** for
speculative decoding. It is **unverified on this host**. Before relying on it:

- **2 Sparks required** (`cluster_only`, `min_nodes: 2`). Cross-node
  `tensor_parallel: 2`, one GB10 per node. It cannot run solo.
- **No canonical container image.** Upstream builds vLLM **≥ 0.23.1 nightly**
  (validated `0.23.1rc1.dev537`, 2026-06-28, with the `dflash` spec method
  registered) from the `eugr/spark-vllm-docker` base, applies **four MiMo/DFlash
  patches** (MiMo-V2 config registration, NVFP4 fused-QKV load fix, vision-merger
  packed-weight load, and PR #46104 for SWA+DFlash on the Triton backend), and
  bakes the chat template into the image. It also needs **PR #45181** (mixed KV
  page sizes) and `transformers` 5.x. The `container:` tag in the recipe
  (`eugr/spark-vllm-docker:mimo-v2.5-dflash-nightly`) is a **placeholder** —
  build/push your own image from that repo and swap the tag in.
- **Pre-download the drafter on BOTH nodes.** `XiaomiMiMo/MiMo-V2.5-DFlash`
  (~2.9 GB) must be local to each TP rank. Upstream:
  `scripts/download-drafter.sh ~/.cache/huggingface/dflash-mimo-v2.5`. The recipe
  points `--speculative-config` at `defaults.drafter_dir`
  (`/root/.cache/huggingface/dflash-mimo-v2.5/dflash`) — make sure that path
  resolves to the downloaded drafter inside the container on each node, or
  override `-o drafter_dir=…`.
- **Tight KV memory headroom.** 170 GB weights + drafter + profiling peak at
  `gpu_memory_utilization: 0.83`; `max_model_len` is 131072 with bf16 KV. Don't
  push GMU much higher.
- **First cold load is slow.** ~170 GB is pulled/loaded at serve time — upstream
  wraps the launch in systemd with `TimeoutStartSec=3600`. If sparkrun has a
  startup timeout, give it plenty of room.
- **CUDA arch pinned to `12.1a`** for GB10 Blackwell. `TORCH_CUDA_ARCH_LIST` is
  from upstream; `FLASHINFER_CUDA_ARCH_LIST` is added here for repo parity.
- **NCCL knobs differ from the Ornith recipe on purpose** — MiMo uses the
  upstream author's tuning (`NCCL_PROTO=LL`, `NCCL_MAX_NCHANNELS=2`,
  `NCCL_NET_GDR_LEVEL=LOC`, `NCCL_NVLS_ENABLE=0`), not the standard IB settings
  in `ornith-1.0-397b.env`.
- **Multi-node flags omitted / no explicit ray backend.** Upstream `serve.sh` is
  a plain `vllm serve`; sparkrun's `vllm-distributed` runtime handles head/worker
  coordination. If cross-node TP=2 won't initialize, add
  `--distributed-executor-backend ray` to the `command:` block (as
  `ornith-1.0-397b.yaml` does).
- **Speculation payoff is workload-dependent.** Baseline ~22 tok/s (single
  stream, cross-node TP=2); with DFlash ~22–67 tok/s — structured/tool output
  accepts 6+ drafts, free-form prose at nonzero temperature is the worst case
  (~1.5×).
- Keep `mimo-v2.5-dflash.env` in sync with the `env:` block in the YAML if you
  edit either.

## hy3-295b-nvfp4 — caveats

Community recipe from the NVIDIA developer forums thread
[Hy3-295B NVFP4-W4A16 + MTP on 2× DGX Spark](https://forums.developer.nvidia.com/t/hy3-295b-hunyuan-3-nvfp4-w4a16-mtp-speculative-on-2x-dgx-spark-gb10-128k-ctx-21-8-tok-s-single-59-7-tok-s-6-way/375851),
serving Tencent **Hy3 / Hunyuan 3** (295B total, 21B active MoE, 192 experts top-8,
3.8B MTP layer; Apache-2.0, released **2026-07-06**) requantized to weight-only
**NVFP4 (W4A16)** as [`kodelow/Hy3-NVFP4-W4A16`](https://huggingface.co/kodelow/Hy3-NVFP4-W4A16)
(~168 GiB / 99 shards). This recipe **diverges from the forum/tonyd2wild version on
purpose** — several of their settings are wrong or unsafe on this homelab (see below).
**VERIFIED WORKING 2026-07-09**: live cross-node serve + inference confirmed on the
2× Spark cluster — coherent English (no fp8-KV drift), working tool calls, ~112K ctx.
The default `defaults`/`env` in the YAML ARE that verified config, so plain `make hy3`
launches it; the overrides below are only for deviating from it.

- **Only the 4-bit quant fits.** Hy3 ships BF16 (~598 GB) and `tencent/Hy3-FP8`
  (~295 GB) — **neither fits** the two Sparks' ~243 GB combined usable memory. This
  weight-only NVFP4-W4A16 build (~168 GiB: routed experts 4-bit E2M1 with FP8 group
  scales; shared expert, attention, router, dense MLPs, embeddings, `lm_head`, norms
  stay BF16) is what makes it fit at cross-node TP=2.
- **2 Sparks required** (`cluster_only`, `min_nodes: 2`). Cross-node
  `tensor_parallel: 2`, one GB10 per node. **TP=3 is impossible** (8 KV heads don't
  divide by 3) — this is a 2-Spark (or 4-Spark) recipe. It cannot run solo.
- **The container is a *locally built* image, not a published tag.** The recipe
  points at **`eugr/spark-vllm:hy3-opensource`**, which is `eugr/spark-vllm:latest`
  (already ships vLLM 0.23.1 dev790 + the HYV3 model + the layer-80 MTP module + the
  `hy_v3` parsers) with a one-line patch. Build it from the committed
  [`docker/Dockerfile.hy3`](docker/Dockerfile.hy3); sparkrun distributes the local
  image to both nodes (it is not pushed to any registry).
- **Why the patch:** the `hy_v3` parsers derive their special-token suffix from
  `tokenizer init_kwargs["token_suffix"]`, but this checkpoint's
  `tokenizer_config.json` **does not set it**, so the parsers fall back to bare
  `<think>`/`<tool_call>` and **crash at startup** ("could not locate think
  start/end tokens"). The fix defaults that suffix to `:opensource`. **tonyd2wild's
  `sed` patch does NOT apply** — its literal bare-token strings don't exist in this
  newer parser; patch the default in the parser source instead (see the Dockerfile).
- **`load_format: auto` is load-bearing — NOT `instanttensor`, NOT `fastsafetensors`.**
  This is the opposite of every other 2-node recipe here, and hy3 is the exception.
  Plain `auto` (safetensors) pages shards in one at a time, keeping load-time free RAM
  at a healthy ~28 GiB/node. **`instanttensor` balloons the per-node load-time working
  set to ~121 GiB and OOM-kills the peer worker** (verified 2026-07-09); **`fastsafetensors`
  host-buffers shards → NCCL `BROADCAST` timeout / peer wedge** (2026-07-08). Both eugr
  fast-loaders lose to plain `auto` for a model this size. Load takes ~14 min.
- **Worker spawn: `VLLM_WORKER_MULTIPROC_METHOD=fork` is required.** Under vLLM's
  default `spawn`, the headless peer (node_rank 1) worker crashes at startup restoring
  a semaphore (`synchronize.py __setstate__ → FileNotFoundError` on `/dev/shm/mp-*`),
  which hangs the head at NCCL rendezvous. `fork` inherits semaphores instead. Same
  setting the mimo recipe uses. (Verified 2026-07-09.)
- **Memory/context: GMU 0.80 + fp8 KV → ~112K ctx is the verified config.** GB10 is
  unified memory (~121 GiB shared) with earlyoom, so the *load-time* footprint is what
  matters — with the `auto` loader, 0.80 holds ~28 GiB free during load and ~15 GiB at
  steady state. The forum's `0.90` wedged us; higher GMU buys nothing here since the
  loader, not GMU, governs the load footprint. `max_model_len` is `114688` (~112K):
  after the model + MTP drafter (84.5 GiB) load, ~9.4 GiB KV remains → a hard ceiling
  of **~121,648 tokens**. **Ignore `make hy3-dry` for context sizing — it's optimistic
  (~165K); 131072 fails the KV-sizing check.** Concurrency at 114688 is ~1.02x.
- **fp8_e4m3 KV — the checkpoint has no KV calibration scales**, so fp8 KV *can* cause
  **language drift** (stray Chinese in English). A 2026-07-09 smoke test showed **none**,
  but spot-check if you depend on it. fp8 is what buys ~112K ctx here (bf16 would cap
  ~60K at this GMU). Zero-drift fallback: `-o kv_cache_dtype=auto` (bf16) plus a lower
  `-o max_model_len` (~60K).
- **Spec decode: `num_speculative_tokens: 1` only.** The layer-80 MTP drafter hits
  62–76% pos-1 acceptance (83% on GSM8K), but pos-2 acceptance is only ~20% on GB10,
  so **spec-2 is a ~30% throughput LOSS.** It is hardcoded to 1 inside the JSON
  `--speculative-config` blob (sparkrun 0.2.39 doesn't substitute placeholders nested
  in literal `{...}`). Don't raise it.
- **`--enforce-eager` + `--moe-backend marlin` are load-bearing.** FlashInfer's
  native FP4 path freezes GB10s, so CUDA graphs are disabled; the MARLIN NvFp4 kernel
  serves this weight-only scheme (the FlashInfer W4A4 backends reject it).
- **No `--distributed-executor-backend ray`.** sparkrun's `vllm-distributed` runtime
  injects vLLM's native multi-node flags (`--nnodes N --node-rank R --master-addr/
  --master-port`, one vllm per node) and vLLM 0.23 **rejects `ray` together with
  `nnodes>1`**. The forum's `ray` is for a hand-rolled ray cluster, not sparkrun.
- **CUDA arch pinned to `12.1a`** for GB10 Blackwell (repo convention, build-time).
  NCCL knobs are the homelab's standard IB settings (the forum specified only ray +
  ConnectX-7 MTU 9000). Adjust if cross-node all-reduce misbehaves.
- **No remote reboot exists on these units** (no BMC/IPMI) — a wedged node needs the
  physical power button. That said, with this config (`auto` loader + `fork`), every
  failed attempt on 2026-07-09 died **cleanly** — the worker raised an in-process
  exception, sparkrun tore the containers down, and both nodes recovered fully with no
  wedge. The nodes have **16 GiB of swap**, and earlyoom's `-s 80` gate means it only
  SIGKILLs when swap is *also* depleted — so a brief low-MemAvailable dip during load
  does not by itself wedge the box. (The 2026-07-08 wedge was `fastsafetensors`, now
  avoided.) Still: watch free RAM on both nodes during load and `sparkrun stop` if it
  truly floors.
- **Performance** (2-Spark cross-node TP=2): forum baseline ~21.8 tok/s single stream,
  ~59.7 tok/s aggregate 6-way. Local 2026-07-09 smoke test: coherent output at
  ~14.5 tok/s end-to-end on a short single-stream request (incl. prefill).
- Keep `hy3-295b-nvfp4.env` in sync with the `env:` block in the YAML if you edit
  either.

## qwen3.6-35b-a3b-nvfp4-fast — caveats

Unsloth's Spark-targeted quant of Qwen3.6-35B-A3B (released 2026-07-10), added
2026-07-12 from the [Unsloth DGX Spark instructions](https://unsloth.ai/docs/models/qwen3.6).
Launch: `make qwen35` (single node, TP=1); fit-check: `make qwen35-dry`.

- **Status: dry-run validated only.** Both Sparks were serving deepseek-dspark
  when this was added, so it has not had a live boot on this host yet. First
  launcher: watch for the two failure modes flagged below (b12x rejection,
  MTP-draft backend).
- **`flashinfer_b12x` is load-bearing — and sm_121-specific.** Per Unsloth, GB10
  must force `--moe-backend/--linear-backend flashinfer_b12x` for this quant or
  serving silently degrades to Marlin W4A16 (~2.5x slower — that is what the
  older `@eugr/qwen3.6-35b-a3b-nvfp4` recipe runs on the `nvidia/` checkpoint).
  This is the **opposite** of the sm_120 (RTX 5090) rule, where forcing a MoE
  backend is what causes the 2.5x loss. `eugr/spark-vllm:latest` (vLLM 0.23.1
  dev790) passes Unsloth's b12x preflight on both nodes (verified 2026-07-12);
  the preflight command is in the recipe header.
- **1M context via static YaRN.** Default `max_model_len` is 1,010,000 using the
  Qwen model card's exact `--hf-overrides` rope blob (factor 4.0) +
  `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`. Memory is comfortable on one GB10
  (~22 GiB weights + ~10 GiB KV at 1M; KV is cheap — 10/40 full-attn layers,
  2 KV heads). **Trade-off:** static YaRN slightly degrades short-context
  quality (Qwen's own warning — the scale applies at every length). For mostly
  ≤256K work, drop the `--hf-overrides` line and `-o max_model_len=262144`; for
  ~512K, set `"factor": 2.0` in the blob.
- **fp8 KV is calibrated here** — unlike hy3, this checkpoint ships KV scales,
  so the language-drift risk of uncalibrated fp8 KV does not apply. Keep
  `kv_cache_dtype: fp8`.
- **MTP spec decode: K=2** (Unsloth's recommendation; their fixed MTP head).
  Unverified acceptance on GB10 for this quant — the same model's pos-2
  acceptance measured ~0.72 on the 5090 box. If the b12x MoE backend rejects
  the draft module at startup, add `"moe_backend":"triton"` inside the
  `--speculative-config` JSON (eugr's trick on the Marlin recipe). If accepted
  throughput looks bad, drop to `"num_speculative_tokens":1` (hy3 lesson: on
  GB10, pos-2 acceptance can make K=2 a net loss).
- **No chat-template mod needed.** Unsloth checkpoints ship a fixed chat
  template + fixed MTP head — do not apply `mods/fix-qwen3.6-chat-template`
  (that mod exists for the `Qwen/` originals).
- **Higher-precision alternatives on this hardware** (all fit on one GB10, all
  bandwidth-bound so roughly proportional decode cost): `Qwen/Qwen3.6-35B-A3B-FP8`
  (~37 GiB, ~2x the active-weight reads → existing
  `@official/qwen3.6-35b-a3b-fp8-mtp-vllm` / `@eugr/qwen3.6-35b-a3b-fp8`
  recipes, also 1M-capable with the same YaRN blob) and BF16 (~70 GiB, ~4x
  reads). This NVFP4-Fast recipe is the speed end of that curve; the FP8
  official recipes are the quality end.

## Memory guards on every launch (2026-09-08)

Two rules from tonyd2wild's GLM README, adopted after a GLM boot was SIGTERM'd by earlyoom
4 s before ready on 2026-09-08 (the 2026-09-07 reboot had reset `vm.swappiness` to 60, loads
then filled swap, which opened earlyoom's `-s 80` gate):

- **`make flush` refuses to launch unless `vm.swappiness` is 0 on both nodes.** It is
  persisted in `/etc/sysctl.d/99-spark-swappiness.conf` on both; if the guard fires, run
  `sudo sysctl vm.swappiness=0` on the node it names. Swap stays on (at 0 it is the valve
  upstream says the marlin repack needs), it just stops being used.
- **`make cache-flusher`** runs upstream's `cache_flusher.sh` (`tools/cache_flusher.sh`) on
  both nodes for 25 min, dropping the page cache whenever it passes 40 GiB (NVIDIA KB 5776,
  the phantom-KV-reserve remedy). Every launch target starts it; `make stop` and
  `make stop-cache-flusher` end it early. Logs: `~/bench/cache-flusher-<host>.log`.
- Liveness is `/health` (503 on a dead engine), never `/v1/models` (200 from config alone);
  `~/bench/bench-lane.sh` polls `/health` first since 2026-09-08.

## Retired 2026-10-18

At Leo's request: the Qwen3.8-Flash-Next NVFP4 vLLM lanes (`make qwen38fn`, MiaAI-Lab's kit, and `make qwen-flash`,
tonyd2wild's TP2 lane), MiMo-V2.6-Flash-RL (`make mimo`, `make mimo-vllm`), the GLM-5.3-Flash vLLM lanes (`make glm-exl3`,
`glm-exl3-ablit`, and the DFlash2 NVFP4 recipes) and DeepSeek-V4.1-Flash EXL3 (`make ds41`). TensorFold now serves GLM and
Qwen, and DeepSeek V4.1 runs on native weights (`make ds41x4`). The two Qwen caveats sections that stood here are in git
history.

## 2026-09-06 evaluations — checked, not adopted

- **tonyd2wild/GLM-5.3-Flash-EXL3-on-2x-NVIDIA-DGX-Spark** (Reederey87 kit,
  `brandonmusic/GLM-5.3-Flash-tr3-4bpw`, exllamav3 built from source for sm_121a,
  DFlash2 k=7): the "EXL3 wins every metric" headline was **retracted** — the
  NVFP4 nodes had been clock-capped at 611-728 MHz. Same-state re-test: quality
  tie (40 prompts, 3 runs; 12/12 vs 12/12 on the battery), NVFP4 faster on fresh
  work (TTFT 1.29 s vs 2.31 s at c1, fresh prefill 1225 vs 684 tok/s, cold 211K
  prefill 2763 vs 1752 tok/s, code decode 52 vs 49), EXL3 wins prefix-cache
  replay (211K replayed 0.8 s vs 9.2 s), mixed c4 load (43 vs 31 tok/s) and
  headroom (1M ctx, 1.4M-token pool vs our 256K / 679K). For a single-user agent
  lane that mostly sends fresh long prompts, that is a lateral move costing
  ~164 GiB more weights on each node, a from-source image build and a launch kit
  outside sparkrun. Not adopted; the trade to revisit is 1M ctx on GLM. (Their
  NVFP4 comparison lane is the same tonyd2wild recipe we run, at the older 3 GiB
  KV pin.)

## inkling-small-nvfp4 (v2, SGLang + DSpark) — caveats

Rewritten 2026-08-06 to MiaAI's dual-Spark wrapper around drowzeys' champion
SGLang runtime ([MiaAI-Lab/Inkling-Small-NVFP4-Dual-DGX-Sparks](https://github.com/MiaAI-Lab/Inkling-Small-NVFP4-Dual-DGX-Sparks)) —
1M ctx, DSpark drafts, NVFP4 KV. Replaces the parked vLLM lane (kept at `recipes/inkling-small-nvfp4.yaml.vllm-parked`)
and the eugr spark-vllm-docker deploy (`make inkling-eugr` fallback, 256K).
**Unverified on this host.**

- **Prep on BOTH nodes before first launch:** pull the champion image
  `ghcr.io/drowzeys/inkling-sglang-gb10:kvquant` and download BOTH models
  (`thinkingmachines/Inkling-Small-NVFP4` + draft
  `RadixArk/Inkling-Small-DSpark-Preview`). MiaAI SSHFS-shares the head cache;
  sparkrun mounts each node's own.
- **Do not "clean up" the champion flags.** page-size must be 1 (larger pages
  silently corrupt DSpark verify); KV dtype is `fp4_mx_block16` NOT `nvfp4`
  (wrong packing for the triton lane); fp32 attention reduce is worth ~11
  points of draft acceptance; DSpark block 7 beats 15; the explicit
  `--cuda-graph-bs` list avoids a pool OOM; prefill/piecewise graphs stay off
  on sm_121. `SGLANG_RAGGED_VERIFY_MODE` must stay unset.
- **Expected numbers (MiaAI, same hardware):** ~34 tok/s single stream,
  ~79 tok/s at 6 sessions, >90% acceptance, ~1.14M-token KV pool at 0.85.
- **Multimodal:** text+image+audio in, text out. Served name stays
  `inkling-small` (LiteLLM/opencode/Zed map to it).

## step-3.7-flash-nvfp4 — caveats

MiaAI's dual-Spark **no-MTP** lane for `stepfun-ai/Step-3.7-Flash-NVFP4`
([MiaAI-Lab/Dual-DGX-Spark-Step-3.7-Flash-NVFP4](https://github.com/MiaAI-Lab/Dual-DGX-Spark-Step-3.7-Flash-NVFP4)),
adopted 2026-08-06. 256K ctx, fp8 KV, step3p5 parsers, ~30-33 tok/s on 2x
Spark per her Aug 2026 lineup. **Unverified on this host.**

- **Build the container on BOTH nodes first:**
  `docker build -f docker/Dockerfile.stepfun37-procps -t vllm-stepfun37:procps-nccl .`
  — adds procps (sparkrun liveness) and bakes MiaAI's NCCL load-order fix
  (pip libnccl shadows the system RoCE one in official vLLM images). Do not
  run bare `vllm/vllm-openai:stepfun37`.
- **MTP not wired.** MiaAI's faster MTP lane needs her `graft-mtp.sh` weight
  graft plus an in-container `step3p5_mtp.py` patch; sparkrun has no hook for
  either. Plain lane first.
- **NCCL_IB_GID_INDEX is 3 here** (homelab CX-7 value); MiaAI's example uses 0.
  If rendezvous stalls, try 0 first.
- **eugr alternative:** `@eugr/step-3.7-flash-nvfp4` (Ray + instanttensor). Not
  used — this lane matches MiaAI's tested numbers.
