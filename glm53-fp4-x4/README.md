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

## Status 2026-11-02

- `redhat` on stock vLLM 0.32.0: boots in 7 min (47.3 GiB weights a rank, 2.5M-token KV pool, Marlin NVFP4 experts,
  MTP 5) but answers garbage from the first token at 16.8 tok/s, MTP acceptance 0. Cause: GLM-5.3-Flash attention on
  SM121 (see variants/redhat.env). Needs a vLLM with the SM12x NoPE sparse-MLA fix (vllm#38476 / #53906, or a patched
  build such as the local-inference-lab one in eugr's image).
- `nvidia` not booted yet: its image (eugr/spark-vllm-b12x, a community CI build) waits on Leo's approval.
- `probe.py <variant> [thinking 0|1] [max_tokens]`: one short request that prints the text, a quick sanity check.
