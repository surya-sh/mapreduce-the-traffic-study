#!/usr/bin/env bash
# The study's checks: Rust tests, the verified deployment job against its exact reference,
# lint, and the study's tests. Every result in results/ comes from a commit where this passed.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

# Enter the dev shell if its tools are not on PATH.
if ! command -v ruff >/dev/null 2>&1 || ! command -v cargo >/dev/null 2>&1; then
  exec nix develop --command "${BASH_SOURCE[0]}" "$@"
fi

if [ -f CORE.sha256 ]; then
  echo "=== core/ is the proved core ==="
  shasum -a 256 -c CORE.sha256
fi

echo "=== Rust: core and driver tests ==="
(cd core && cargo test)
(cd driver && cargo build --release && cargo test)

echo "=== route_job: 200 random deployments against the exact reference ==="
python3 tests/route_job_check.py 200

echo "=== Study: lint and tests ==="
ruff check ingest jobs sim experiments viz tests/study conftest.py
REQUIRE_ROUTE_JOB=1 python3 -m pytest -q

echo "All study checks passed."
