# GitHub Actions workflows

The [CI workflow](ci.yml) runs on pushes to `main`, on pull requests, and by hand through `workflow_dispatch`. Every third-party action is pinned by commit SHA.

- The `python` job installs Python 3.14 and uv, runs `uv sync --locked`, and runs `bash scripts/gate.sh`.
- The `lean` job installs the toolchain pinned in `lean/lean-toolchain` through Elan, restores the Lean build cache, fetches the Mathlib cache, builds the library, and compares `lake env lean Audit.lean` with the committed `lean/audit-output.txt`.

Both jobs check for generated artifact drift and can be reproduced locally without a hosted runner. Run `uv sync --locked` with Python 3.14 followed by `bash scripts/gate.sh` from the repository root for local qualification. The [distribution guide](../../docs/distribution.md) describes the hosted jobs, the native Lean build and release attestation.
