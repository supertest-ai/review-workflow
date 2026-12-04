#!/usr/bin/env bash
# Parse the captured ``moon run review-workflow:review`` log into the two
# cache-provenance signals the CI review step surfaces downstream:
#
#   from_cache=<true|false>   was the packet restored from a Moon cache?
#   cache_hash=<8-hex|empty>  moon's task hash, used to fetch the cached packet.
#
# The default mode prints those two ``key=value`` lines; ``--packet-digest``
# hashes the published packet files. Rendering the required-cache marker is not
# a mode here: that string is published authority, and publish-review-cache.sh
# is its only producer.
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

# A persistent runner may answer from its local cache before consulting the
# remote cache. Both forms restore a packet without launching the task.
if grep -qE '\(cached( from remote)?,' "$LOG"; then
  from_cache=true
else
  from_cache=false
fi

# moon's 8-hex task hash rides in parentheses on the task-target line, in both
# shapes: ``review-workflow:review (a263457e)`` and
# ``review-workflow:review (cached from remote, ..., a263457e)``. A local review
# loop logs one run per round, and only the last round produced the packet, so
# the last hash-bearing line wins. ``tail`` drains grep, so pipefail never sees
# a SIGPIPE; ``head`` here would. ``|| true`` keeps a log with no hash from
# tripping ``set -e``; the hash is just empty then, which downstream treats as
# "no cache fetch".
cache_line="$(grep --text -oE 'review-workflow:review \([^)]*[a-f0-9]{8}\)' "$LOG" | tail -n 1 || true)"
cache_hash="$(printf '%s\n' "$cache_line" | grep --text -m1 -oE '[a-f0-9]{8}' || true)"

printf 'from_cache=%s\n' "$from_cache"
printf 'cache_hash=%s\n' "$cache_hash"
