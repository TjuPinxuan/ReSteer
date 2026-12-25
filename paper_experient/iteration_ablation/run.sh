#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exec "${PYTHON:-python}" "$ROOT/experiments/run.py" iteration \
    --datasets truthfulqa --seeds 42,43,44 --rounds 1,3,5,7 --alpha 1.0 "$@"
