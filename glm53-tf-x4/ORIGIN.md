# GLM-5.3-Flash on TensorFold, four GB10s: Leo's own recipe

Adopted 2026-11-25 (Leo: "glm I want tensor fold", "my own recipes only"). Launched by `make glm-tf-tp4` from the
repo Makefile; `scripts/local.sh` holds the ring addresses and site settings.

This tree started as a copy of `https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold.git`,
branch `tp4` at `d22003070575c2774de0f010062aa57bae06f3c7` (reviewed 2026-10-13), which is why LICENSE, NOTICE and CREDITS.md are kept
as they were. It has no upstream remote and is not updated from there: changes are made here and reviewed like
any other code in this repo.

What it still depends on that is not Leo's:
- the TensorFold engine and the NGC PyTorch base image the Dockerfile in `scripts/prepare.sh` builds on;
- the checkpoint `Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold` (EXL3, on all four nodes) and the DFlash2 drafter.

Local changes since the copy: `scripts/local.sh` (site file, `PULL=0`), this file.
