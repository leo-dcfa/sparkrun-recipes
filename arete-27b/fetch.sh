#!/usr/bin/env bash
# Fetch NousResearch/Arete-27B at the pinned revision, then check every LFS file against the Hub's sha256.
# Writes 0 to ~/models/Arete-27B.download.exit only when every file matches.
set -u
REV=108f0afbdcfaa1ceeda4a635004304dfff6d4da2
DIR="$HOME/models/Arete-27B"
HF="${HF:-$HOME/.venvs/hf/bin/hf}"
echo 1 > "$DIR.download.exit"
"$HF" download NousResearch/Arete-27B --revision "$REV" --local-dir "$DIR" || exit 1
curl -sfL -m 60 "https://huggingface.co/api/models/NousResearch/Arete-27B/revision/$REV?blobs=true" -o "$DIR.api.json" || exit 1
python3 -I -c 'import json,sys
m=json.load(open(sys.argv[1]))
assert m["sha"]==sys.argv[2], "revision mismatch"
for s in m["siblings"]:
    if s.get("lfs"): print(s["lfs"]["sha256"]+"  "+s["rfilename"])' "$DIR.api.json" "$REV" > "$DIR.SHA256SUMS" || exit 1
(cd "$DIR" && sha256sum --quiet -c "$DIR.SHA256SUMS") || exit 1
echo 0 > "$DIR.download.exit"
