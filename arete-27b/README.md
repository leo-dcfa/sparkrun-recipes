# Arete-27B on one GB10

[NousResearch/Arete-27B](https://huggingface.co/NousResearch/Arete-27B) @ `108f0afb` (Apache-2.0): Qwen3.8-27B fine-tuned by Nous Research, safetensors only, no remote code.
It ships in BF16 at 55 GB, so it needs a node with more memory than a 32 GB card. It has no MTP head, so no speculative decoding.

- `fetch.sh`: download at the pinned revision and check every weight file against the Hub's sha256.
- `run.sh`: preflight (verified weights, idle GPU, 90 GiB free), then vLLM 0.32 on one GPU. `DRY_RUN=1` prints the command.
- `stop.sh`: stop the container, by its exact name.
- `site.env`: bind address, port and key file. Copy from `site.env.example`.

**Status: not launched yet.** The flags are unverified on this checkpoint and there is no speed figure.
