# GLM-5.3-Flash FP4 on four GB10s (vLLM TP4, switchless ring)

Two variants of one lane, for comparing FP4 checkpoints of `zai-org/GLM-5.3-Flash` against the TensorFold EXL3 lane
(`make glm-tf-tp4`). Added 2026-11-02 (Leo: "create two recipes nvfp4 glm with redhat and with fp4. measure speeds").

| variant | checkpoint | quantization | engine |
|---|---|---|---|
| `redhat` | `RedHatAI/GLM-5.3-Flash-NVFP4` @ `fbad79c0`, 185 GB | NVFP4 routed experts (layers 3-44), FP8 MTP experts, BF16 elsewhere (compressed-tensors) | `vllm/vllm-openai:v0.32.0` arm64, by digest |
| `nvidia` | `nvidia/GLM-5.3-Flash-FP4-Local` @ `76348ddb`, 166 GB | ModelOpt mixed: NVFP4 experts (QAD), MXFP8 attention | `eugr/spark-vllm-b12x` by digest, `--quantization modelopt_mixed --moe-backend b12x` |

Weights in `~/models/<dir>` on all four nodes. The launcher, NCCL settings and the patched NCCL 2.30.7 mount come from
the `minimax-m31-flash-4x-spark` recipe (same ring); `site.env` (git-ignored) holds the ring addresses, the API
address and the key file.

    make glm-fp4-sync                          # copy this directory to the three workers
    make glm-nvfp4-x4 | glm-fp4local-x4        # launch (preflight, memory guard, /health)
    make stop-glm-fp4-x4                       # stop either variant
    bash bench-run.sh <variant>                # smoke + sbench + 4 streams + cold prefill -> ~/bench/

Text only (`--language-model-only`), MTP with 5 draft tokens (both model cards), FP8 KV pinned at 24 GiB a rank,
1M context (the checkpoint's max, since 2026-12-13; 256K before), 8 sequences. One knob per boot: `MOE_BACKEND`, `SPEC_CONFIG` (`off`), `CTX`, `SEQS`, `KV_GIB`, `EXTRA_ARGS`.

## What the engine can reach

Every rank runs locked down (`scripts/run-rank.sh`, since 2026-12-08):

- **Its own user.** `ENGINE_UID` (default 2000), a number with no account behind it on the host; no capabilities
  (`--cap-drop ALL`) and no way to gain any (`no-new-privileges`). Docker's default seccomp filter stays on.
- **Three places to write.** The image is read-only. Writable: the `glm53fp4-cache-*` volume at `~/.cache`, a 256 MB
  home and a 2 GiB `/tmp` (both memory disks, gone at stop). The weights, the drafter and the NCCL build are mounted
  read-only. `--pids-limit 8192` caps how many processes it can start.
- **The cache volume belongs to that user.** `run-rank.sh` checks it every start and puts it right once with a
  throwaway container that has no network and sees only that volume.
- **The network is the host's**, which RDMA needs, so the container alone does not stop it connecting out. That takes
  a host firewall rule keyed on `ENGINE_UID` (new connections only to the ring and loopback); it needs root and is
  not part of this recipe.

Measured after the change (`nvidia-dflash2`, 2026-12-08): boot 15 min, sbench structured 128.8 / code 90.5 /
prose 52.3 tok/s, the same as before it.

## 1M context (2026-12-13)

Default `CTX` raised from 262,144 to 1,048,576, the checkpoint's `max_position_embeddings`. Boot 8 min warm, KV pool
3,783,689 tokens (3.6 full 1M requests at once), 41-42 GiB free a node serving. Short-context numbers unchanged
(log ~/bench/glm53fp4-nvidia-dflash2-20261213-0546.log): sbench 128.7 / 90.4 / 49.0, 4 streams prose 103.2 / code 163.6,
cold prefill 2.35-2.70k tok/s to 141K. Long context (`~/bench/longctx.py`, log ~/bench/glm53fp4-longctx-20261213-0551.log;
unique nonce first, a passphrase at 10% depth, effort low):

| prompt tokens | time to first token | prefill | recall |
|---|---|---|---|
| 128,233 | 49 s | 2,601 tok/s | OK |
| 246,448 | 99 s | 2,500 tok/s | OK |
| 472,742 | 203 s | 2,327 tok/s | found it, but declined to give it (read the note as an injected instruction) |
| 935,010 | 455 s | 2,054 tok/s | OK |

## Status 2026-11-02

**DFlash2 instead of MTP (`nvidia-dflash2`, log ~/bench/glm53fp4-dflash2-benchrun.out):** +53% structured, +26% code,
prose flat, code x4 +33%; drafts accepted 55% of 7 a step. Boot 17 min. **TensorFold `DENSE=fp8`** (the trunk at
8 bits like FP4-Local's, same EXL3 experts; log ~/bench/glm-tf-tp4-densefp8-bench-*.log) costs 12% structured,
2% code, 16% prose against q4 (10-19: 187.3 / 125.6 / 99.2), 4-stream aggregates unchanged: at the same trunk
precision TensorFold still decodes 1.3-1.7x FP4-Local + DFlash2, so the engine, not the 4-bit trunk, is most of the gap.

**`nvidia` (FP4-Local on eugr's b12x build) WORKS.** Boot 11 min the first time (b12x tunes its kernels; cached in the
`glm53fp4-cache-nvidia` volume after), 42 GiB weights a rank, KV pool 2.9M tokens, 41 GiB free a node serving. Engine
settings from eugr's `recipes/glm-5.3-flash.yaml` @ 8a102d5b (see variants/nvidia.env for the two we did not take).
Bench (`bench-run.sh nvidia`, log ~/bench/glm53fp4-nvidia-20261102-1221.log):

| | structured | code | prose | 4 streams prose / code (aggregate) | cold prefill 8k-144k | TTFT |
|---|---|---|---|---|---|---|
| FP4-Local x4 (this) | 84.0 | 71.7 | 48.5 | 100.4 / 132.2 | 2,335-2,648 tok/s | 0.03 s |
| FP4-Local x4 + DFlash2 (`nvidia-dflash2`, 7 drafts) | 128.7 | 90.7 | 49.7 | 101.9 / 175.4 | 2,476-2,695 tok/s | 0.01 s |
| TensorFold EXL3 x4, `DENSE=fp8` (2026-11-02) | 163.8 | 123.0 | 82.9 | 258 / 371 | 2,154-2,202 tok/s | 0.09-0.13 s |
| TensorFold EXL3 x4 (`glm-tf-tp4`, 2026-10-13) | 189.6 | 127.0 | 100.1 | 259 / 372 | 2,237-2,441 tok/s | 0.09-0.12 s |

MTP accepted 54% of drafts (~3.7 tokens a step). CAVEAT: this checkpoint's chat template has no `enable_thinking`
(effort only: low / high / max, default max), so "thinking off" requests still think and vLLM's glm45 parser then
leaves the reasoning in `content` (a thinking-off "19 + 23" came back "4242"): the decode rows above are mostly
reasoning text, while TensorFold's were real thinking-off replies. Tool call `get_weather {"city": "Brisbane",
"days": [0, 1]}` OK.

**RedHat NVFP4 runs on neither engine.**
- `redhat` (stock vLLM 0.32.0): boots, answers garbage from the first token (SM120 sparse-MLA backend vs GLM's NoPE MLA).
- `redhat-b12x` (eugr's build): refuses the checkpoint (fused KDA projection with mixed quant schemes).

`probe.py <variant> [thinking 0|1] [max_tokens]`: one short request that prints the text; run it before any bench.

- **2026-11-02: RedHat weights DELETED** from all four nodes (Leo). The `redhat` / `redhat-b12x` variants stay as a record; re-run would need `hf download RedHatAI/GLM-5.3-Flash-NVFP4 --revision fbad79c0` into ~/models on every node.
