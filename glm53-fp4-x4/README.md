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
256K context, 8 sequences. One knob per boot: `MOE_BACKEND`, `SPEC_CONFIG` (`off`), `CTX`, `SEQS`, `KV_GIB`, `EXTRA_ARGS`.
