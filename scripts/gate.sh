#!/usr/bin/env bash
# Run the local qualification gate on Linux.
#
# `gate.sh` alone keeps the standard tier: it uses the opt-in slow tier of enumeration
# checks already committed in src/categorical_gnn/data/slow-checks.json, and the build step fails if that
# file is missing or stale against inversion.py. `gate.sh --slow` reruns the slow tier
# first and commits its fresh result, which is needed after a change to inversion.py.
#
# When a Lean toolchain (`lake`) and built Lean
# workspace (`lean/.lake/build`) are present locally, the gate re-runs `lake env lean
# Audit.lean` and diffs the output against committed `lean/audit-output.txt` so stale
# receipts are caught automatically. In Python-only environments without `lake`, the
# fast gate checks the committed `lean/build-receipt.json` against the Lean sources on
# disk via `categorical-gnn lean` (run inside pytest).
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export MPLBACKEND=Agg

run() {
  printf '\n== %s\n' "$*"
  "$@"
}

run uv run --locked ruff format --check src tests scripts
run uv run --locked ruff check src tests scripts
run uv run --locked mypy
run uv run --locked pytest -q --cov=categorical_gnn --cov-report=term
if [[ "${1:-}" == "--slow" ]]; then
  run uv run --locked categorical-gnn check --slow
else
  run uv run --locked categorical-gnn check
fi
if command -v lake >/dev/null 2>&1 && [[ -d lean/.lake/build ]]; then
  printf '\n== lake env lean Audit.lean (diff against committed lean/audit-output.txt)\n'
  audit_tmp="$(mktemp "${TMPDIR:-/tmp}/cgnn-audit.XXXXXX")"
  trap 'rm -f "$audit_tmp"' EXIT
  (cd lean && lake env lean Audit.lean) > "$audit_tmp"
  diff -u lean/audit-output.txt "$audit_tmp"
  rm -f "$audit_tmp"
  trap - EXIT
else
  printf '\n== lake not present or lean/.lake/build absent; skipping live Audit.lean diff (retained receipt verified by pytest)\n'
fi
run uv run --locked python scripts/build.py --output "${GATE_OUTPUT:-output/gate}" --no-render
printf '\nGate passed.\n'
