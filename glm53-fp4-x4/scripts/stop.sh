#!/usr/bin/env bash
# Stop the lane (either variant) on all four nodes, from the head: remove glm53fp4-tp4 and stop the cache flushers.
# The weights, the images and the glm53fp4-cache-* volumes stay.
#   bash ~/sparkrun-recipes/glm53-fp4-x4/scripts/stop.sh
set -uo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
. "$HERE/site.env"
read -ra PEERS <<< "$WORKERS_FROM_HEAD"
S="$HERE/scripts"
for r in 3 2 1 0; do
  c="docker rm -f glm53fp4-tp4 >/dev/null 2>&1 && echo removed || echo 'not running'; bash $S/cache-flusher.sh --stop"
  if [ "$r" = 0 ]; then out=$(bash -c "$c"); else out=$(ssh -n -o BatchMode=yes "${PEERS[$((r-1))]}" "$c"); fi
  echo "rank $r: $out"
done
