#!/usr/bin/env bash
# One file to upload to the cluster (SSH-in-browser "Upload file"): the code at HEAD,
# a COMMIT file naming it, and the Manhattan path caches built so far.
#
#   scripts/cluster-bundle.sh            # -> data/cluster/mrt_bundle_<commit>.tar.gz
#
# On the cluster:
#   mkdir -p ~/mrt-<commit> && cd ~/mrt-<commit> && tar xzf ~/mrt_bundle_<commit>.tar.gz
#   (code in ./mrt, caches in ./raw/cache; export TRAFFIC_RAW=~/mrt-<commit>/raw)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
if [ -n "$(git status --porcelain)" ]; then
  echo "commit first: the bundle is HEAD" >&2
  exit 1
fi
COMMIT="$(git rev-parse --short HEAD)"
RAW="${TRAFFIC_RAW:-${XDG_STATE_HOME:-$HOME/.local/state}/mapreduce-the-traffic/raw}"
STAGE="$(mktemp -d)"
mkdir -p "${STAGE}/mrt" "${STAGE}/raw/cache" data/cluster
git archive HEAD | tar -x -C "${STAGE}/mrt"
git rev-parse HEAD > "${STAGE}/mrt/COMMIT"
cp "${RAW}"/cache/manhattan_paths_*_20[0-9][0-9]-[0-9][0-9].json "${STAGE}/raw/cache/" 2>/dev/null || true
OUT="data/cluster/mrt_bundle_${COMMIT}.tar.gz"
tar -czf "${OUT}" -C "${STAGE}" mrt raw
rm -rf "${STAGE}"
echo "${OUT} ($(du -h "${OUT}" | cut -f1)), sha256 $(shasum -a 256 "${OUT}" | cut -d' ' -f1)"
