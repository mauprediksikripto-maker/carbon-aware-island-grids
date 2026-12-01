#!/usr/bin/env bash
# Fetch AcmeTrace (Shanghai AI Laboratory, CC BY 4.0) at the pinned commit; not redistributed here.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; D="$ROOT/data/AcmeTrace"
[ -d "$D" ] || git clone https://github.com/InternLM/AcmeTrace.git "$D"
git -C "$D" checkout 6d6ac9cd15f3b01151ac6ba00ecddd9156f0dc73
echo "747854c73ce8b3263b764aa9ff8d866d89903705d31fcd0e0520c33dd14af9a1  $D/data/job_trace/trace_seren.csv" | sha256sum -c -
