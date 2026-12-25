# Local qualification

Run `uv sync --locked` with Python 3.14 followed by `bash scripts/gate.sh` from the repository root. The [distribution guide](../../docs/distribution.md) describes the native Lean build and release attestation.

The [hosted workflow](ci.yml) runs the same Python gate on Python 3.14 and, in a separate job, installs the Lean toolchain pinned in `lean/lean-toolchain`, fetches the Mathlib cache, builds the library and compares `lake env lean Audit.lean` with the committed `lean/audit-output.txt`. Both jobs can still be reproduced locally without a hosted runner.
