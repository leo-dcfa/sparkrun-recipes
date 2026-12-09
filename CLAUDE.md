# CLAUDE.md

Guidance for Claude Code working in this repo.

## What this repo is

Make targets for the lanes on Leo's four GB10 nodes (a switchless ConnectX-7 ring), and one recipe,
`glm53-fp4-x4/` (GLM-5.3-Flash FP4 on vLLM, four nodes). There is nothing to build or test here.

It used to be a local sparkrun recipe registry. The recipes, `docker/` and `.sparkrun/registry.yaml` were removed
on 2026-12-09; they are in git history. Do not add recipes here: each new recipe gets its own repository.

## Layout

```
Makefile          # lane targets (launch, plan / dry run, status, logs, stop, flush)
glm53-fp4-x4/     # the GLM recipe: scripts/, variants/, README.md; site.env and nccl.*.env are per-site
tools/            # cache_flusher.sh, patch_sparkrun_wifi.py
```

## Rules

- The repo is public: no keys, tokens or site files in commits.
- Never pass `--trust-remote-code` to an engine. Model code that must run ships as a reviewed local plugin.
- Engines run locked down (own uid, no capabilities, read-only image); see `glm53-fp4-x4/scripts/run-rank.sh`.
- Makefile recipe lines are TAB-indented. Run `make help` after editing to check it still parses.
- One lane holds the ring at a time. Never stop a serving lane without Leo's say-so.
