# Leo's homelab lane wrappers (DGX Spark ring)

Make targets for the lanes that run on the four GB10 nodes (three DGX Sparks and a Gigabyte AI TOP ATOM on a
switchless ConnectX-7 ring), plus the one recipe that lives in this repo.

```
sparkrun-recipes/
├── Makefile          # lane targets: launch, plan / dry run, status, logs, stop, page-cache flush
├── glm53-fp4-x4/     # GLM-5.3-Flash FP4 on vLLM, four nodes (its own README)
└── tools/            # cache_flusher.sh, patch_sparkrun_wifi.py
```

`make help` lists every target. The lanes today:

| target | lane |
|---|---|
| `make ds41f-tp4` | DeepSeek-V4.1-Flash on spark-ds41f, four nodes (the recipe is its own checkout, `~/src/spark-ds41f`) |
| `make glm-fp4local-dflash2-x4` | GLM-5.3-Flash FP4-Local + DFlash2 on vLLM, four nodes (`glm53-fp4-x4/`) |

One lane holds the ring at a time. `make stop` stops whatever is running.

## No sparkrun recipes here any more (2026-12-09)

This repo began as a local sparkrun recipe registry. The last recipes (`recipes/*.yaml`, their `.env` files, the
`docker/` build files and the `.sparkrun/registry.yaml` manifest) were removed on 2026-12-09: none had a Make target or
a serving lane left, and every one of them started vLLM with `--trust-remote-code`, which no lane here uses any more.
They are in git history. Each new recipe gets its own repository.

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
