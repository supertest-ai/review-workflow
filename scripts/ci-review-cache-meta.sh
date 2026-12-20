#!/usr/bin/env bash
# Constraint: claude-code-review.yml reads the from_cache and cache_hash lines as step outputs.
set -euo pipefail

if [[ "${1:-}" == "--packet-digest" ]]; then
  packet_dir="${2:?--packet-digest requires a packet directory}"
  python3 - "$packet_dir" <<'PY'
import hashlib
import sys
from pathlib import Path

root = Path(sys.argv[1])
paths = []
for pattern in (
    "manifest.json",
    "local-summary.json",
    "local-summary.md",
    "local-validation.json",
    "review-triage*.json",
    "results/**/*",
    "follow-up-*.json",
):
    paths.extend(path for path in root.glob(pattern) if path.is_file())
paths = sorted(set(paths), key=lambda path: path.relative_to(root).as_posix())
if not paths:
    raise SystemExit(f"no published packet files found in {root}")
digest = hashlib.sha256()
for path in paths:
    relative = path.relative_to(root).as_posix().encode()
    digest.update(relative + b"\0" + path.read_bytes() + b"\0")
print(digest.hexdigest())
PY
  exit 0
fi

LOG="${1:?usage: ci-review-cache-meta.sh <moon-log-path>}"

if [[ ! -f "$LOG" ]]; then
  echo "ci-review-cache-meta.sh: log file not found: $LOG" >&2
  exit 1
fi

# Constraint: moon logs a cache hit as "(cached," locally and "(cached from remote," remotely.
if grep -qE '\(cached( from remote)?,' "$LOG"; then
  from_cache=true
else
  from_cache=false
fi

# Constraint: moon logs the task hash on the target line once per review round; the last one wins.
cache_line="$(grep --text -oE 'review-workflow:review \([^)]*[a-f0-9]{8}\)' "$LOG" | tail -n 1 || true)"
cache_hash="$(printf '%s\n' "$cache_line" | grep --text -m1 -oE '[a-f0-9]{8}' || true)"

printf 'from_cache=%s\n' "$from_cache"
printf 'cache_hash=%s\n' "$cache_hash"
