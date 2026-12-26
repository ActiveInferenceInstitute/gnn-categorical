# Distribution, installation and local qualification

This document describes what the built wheel and source distribution contain, how to
install the package outside a repository checkout with exact dependency revisions, and how
local qualification separates the fast Python gate from a fresh Lean build.

## Package artifacts and license boundary

The wheel contains the Python package, packaged data, the console script, LICENSE and NOTICE. The source distribution also contains the model corpus, Lean sources, manuscript, scripts and tests. Its `[tool.hatch.build.targets.sdist]` exclusion list omits three repository-only paths: the local `.aii/` directory, `.github/workflows/ci.yml` (the adjacent `.github/workflows/README.md` and `.github/workflows/AGENTS.md` guides remain), and the Lean build workspace and local dependency caches under `lean/.lake/`. The package, including the distributed examples, is licensed under Apache-2.0. The [model source manifest](../models/sources.json) records the exact source revision, upstream path and SHA-256 of the eighteen imported examples. Both indexed examples and the tied example were authored for this package.

The rendered PDF and offline HTML each carry their [third-party asset notices](manuscript/RENDERED-ASSET-NOTICES.txt). Distribute the notice alongside the edition. The HTML bundle includes the MathJax asset manifest, software license and font files.

## Supported features: wheel vs. repository checkout

| Feature / command | Installed wheel (outside checkout) | Repository checkout |
|:--|:--|:--|
| `categorical-gnn analyze PATH...` (on user GNN files) | Supported | Supported |
| `categorical-gnn models --models-dir DIR` / `CATEGORICAL_GNN_MODELS_DIR` | Supported | Supported |
| `categorical-gnn models` / `analyze` (no path, default repo corpus) | Refused with guidance (exit 2) | Lists/analyzes `models/*.md` |
| `categorical-gnn theory PATH`, `export PATH`, `canonical PATH`, `factorized PATH` | Supported | Supported |
| `categorical-gnn check` (exhaustive instance checks on small finite models) | Set `CATEGORICAL_GNN_MODELS_DIR` to the model corpus. The library API `enumeration_checks()` works standalone. | Supported |
| `categorical-gnn ledger --models-dir DIR --output PATH` | Supported | Supported |
| `categorical-gnn variables`, `scan` | Supported | Supported |
| `categorical-gnn lean`, `attest`, `scripts/gate.sh`, `scripts/build.py` | Requires checkout (`lean/`, `models/`, `docs/manuscript/`, `.git/`) | Supported |

## Installing outside a checkout with exact dependency revisions

PEP 517 wheel metadata (`METADATA`) records the two research dependencies as PEP 508
direct references carrying the Git revisions pinned in `pyproject.toml`:

```text
Requires-Dist: fep-formal @ git+https://github.com/ActiveInferenceInstitute/fep_formal.git@df800b541483e3fc8d9d65564679a32cfa5e8279
Requires-Dist: generalized-notation-notation @ git+https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation.git@9c8c9a21732c0e705ae64fae0972fb0f836e4676
```

`[tool.uv.sources]` keeps the same revisions for the locked checkout, and
`[tool.hatch.metadata] allow-direct-references = true` permits the direct references in
wheel metadata. Installing a wheel or sdist-rebuilt wheel outside a checkout with
`uv pip install` or `pip install` resolves both dependencies from those revisions
without a separate requirements file:

```sh
uv venv /tmp/cgnn-smoke --python 3.14
uv pip install --python /tmp/cgnn-smoke/bin/python /path/to/categorical_gnn-*.whl
```

The [source-pin requirements](../requirements-source-pins.txt) remain available for
offline or no-dependency installs that supply the same pins explicitly; the bundled copy
is `categorical_gnn/data/requirements-source-pins.txt`. The checkout's `uv.lock` locks
the complete Python environment.

Verify first-use behavior from outside the repository directory:

```sh
/tmp/cgnn-smoke/bin/categorical-gnn --help
/tmp/cgnn-smoke/bin/categorical-gnn models --models-dir /path/to/models
/tmp/cgnn-smoke/bin/categorical-gnn analyze /path/to/model.md --json
```

To run `check` offline after installation, use the `models/` directory from the
matching source distribution. The wheel omits the corpus. The `check` command
reads the directory from an environment variable and rejects `--models-dir`.

```sh
CATEGORICAL_GNN_MODELS_DIR=/path/to/models /tmp/cgnn-smoke/bin/categorical-gnn check
```

If `categorical-gnn models` or `categorical-gnn analyze` is invoked without explicit file
paths and without a models directory, it exits cleanly with status 2 and a one-line message
explaining how to pass a GNN file path or `--models-dir`.

## Installing from hash-verified dependency wheels

The [wheel requirements](../requirements-dependency-wheels.txt) bind the two research dependencies to their versions and wheel hashes. These wheels are reproducible from the public Git commits below on Linux x86-64 with CPython 3.14.10 and uv 0.13.9. The qualifying GNN commit follows the 6.0.0 tag and still reports version 6.0.0. Its wheel hash distinguishes the required typed reader from the earlier tagged package.

From a clean checkout of the two public projects, build into the same empty directory. The environment variable fixes ZIP timestamps. GNN pins Hatchling 1.33.0 in its build configuration.

```sh
wheelhouse="$(mktemp -d)"
git clone https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation.git "$wheelhouse/core"
git -C "$wheelhouse/core" checkout --detach 5f1c4bff16f1cb36b22dc3f9869732fcd43f6a0a
git clone https://github.com/ActiveInferenceInstitute/fep_formal.git "$wheelhouse/formal"
git -C "$wheelhouse/formal" checkout --detach df800b541483e3fc8d9d65564679a32cfa5e8279
echo 'setuptools==84.2.1' > "$wheelhouse/build-constraints.txt"
for project in core formal; do
  SOURCE_DATE_EPOCH=315532800 uv build --python 3.14.10 --wheel \
    --build-constraints "$wheelhouse/build-constraints.txt" --out-dir "$wheelhouse" "$wheelhouse/$project"
done
```

Install the third-party runtime from this candidate's lock, then install the two hash-checked wheels and the Categorical wheel. Run the sync from the candidate source distribution or checkout; the interpreter and first-use checks can live elsewhere.

```sh
UV_PROJECT_ENVIRONMENT=/tmp/cgnn-wheel uv sync --locked --no-dev --no-install-project \
  --no-install-package fep-formal --no-install-package generalized-notation-notation
uv pip install --python /tmp/cgnn-wheel/bin/python --no-index --find-links "$wheelhouse" \
  --no-deps --require-hashes -r requirements-dependency-wheels.txt
uv pip install --python /tmp/cgnn-wheel/bin/python --no-deps /path/to/categorical_gnn-*.whl
uv pip check --python /tmp/cgnn-wheel/bin/python
```

The Categorical ledger reads the running core's version and commit from `gnn.model_record.gnn_identity()`. A wheel install normally reports a null Git commit. Keep its wheel hash with the ledger as the artifact identity.

## Local qualification: fast gate vs. fresh Lean build

Run qualification locally on Linux (`uv sync --locked && bash scripts/gate.sh`):

1. **Local gate (`bash scripts/gate.sh`).** Runs `ruff format --check`, `ruff check`,
   `mypy`, `pytest --cov=categorical_gnn` (branch coverage floor `>=90%`),
   `categorical-gnn check`, and `python scripts/build.py --no-render`. When `lake` and
   `lean/.lake/build` are present locally, the gate also re-runs `lake env lean Audit.lean`
   and diffs its output against committed `lean/audit-output.txt`; in
   Python-only environments without Lake it verifies the retained `lean/build-receipt.json`
   against the Lean sources on disk. Use `bash scripts/gate.sh --slow` whenever
   `inversion.py` changes to refresh `src/categorical_gnn/data/slow-checks.json`.
2. **Fresh Lean build and audit.** For release qualification, start from a local Git checkout containing the full candidate commit and install the version pinned in `lean/lean-toolchain` through Elan. The full Lean 4.36.0 x86-64 distribution expands to about 3.0 GiB. Mathlib, other pinned dependencies, and build products require additional writable space. Choose `--scratch` on a Linux volume with that space.

   ```sh
   PYTHONPATH=src python -m categorical_gnn.native_lean_gate run \
     --revision "$candidate_commit" --scratch /path/to/build-volume \
     --evidence /path/to/new-evidence-directory
   PYTHONPATH=src python -m categorical_gnn.native_lean_gate verify \
     --revision "$candidate_commit" --evidence /path/to/new-evidence-directory
   ```

   The gate builds a disposable checkout of the exact commit, downloads Mathlib's cache, checks every dependency revision, compiles the project's Lean library, and compares the live audit with the committed output. The evidence contains tool versions, logs, the built module, and a digest manifest. Verification reads the existing evidence and the original Git objects without compiling. Pass the `lake-build.txt` and `audit-output.txt` from a successful gate to the release attestation.

   When editing proofs, regenerate the tracked audit and receipt in the authoring checkout.

   ```sh
   cd lean && lake exe cache get && lake build > "$TMPDIR/lake-build.txt" 2>&1 && lake env lean Audit.lean > audit-output.txt
   cd .. && uv run --locked categorical-gnn lean --write-receipt "$TMPDIR/lake-build.txt"
   ```
3. **Local attestation (`categorical-gnn attest`).** Writes a deterministic JSON record
   binding the exact Git commit and tree, working-tree status, runtime environment and
   pinned dependency revisions, gate outcome, Lean receipt verification, optional fresh Lean
   build/audit digests, model corpus, manuscript source and slow-check digests, and optional
   ledger and manuscript render-report digests. Verification compares worktree status,
   environment and pins, committed Lean files, and corpus/manuscript/slow-check digests; pass
   the matching path for every external digest the record claims:
   ```sh
   uv run --locked categorical-gnn attest --output /path/to/attestation.json \
     --gate-exit-code 0 \
     --gate-log /path/to/gate.log \
     --lean-build-log /path/to/new-evidence-directory/lake-build.txt \
     --lean-audit-output /path/to/new-evidence-directory/audit-output.txt \
     --ledger output/build/ledger.json \
     --render-report output/build/render.json
   uv run --locked categorical-gnn attest --verify /path/to/attestation.json \
     --gate-log /path/to/gate.log \
     --lean-build-log /path/to/new-evidence-directory/lake-build.txt \
     --lean-audit-output /path/to/new-evidence-directory/audit-output.txt \
     --ledger output/build/ledger.json \
     --render-report output/build/render.json
   ```

## Hosted CI

`.github/workflows/ci.yml` runs on pushes to `main` and on pull requests, and can be
started by hand. Both jobs run on `ubuntu-24.04` and pin every third-party action by
commit:

- **Python 3.14.** Installs Python 3.14 and uv, runs `uv sync --locked`, then
  `bash scripts/gate.sh` (format, lint, mypy, pytest with the coverage floor, exhaustive
  checks and the `--no-render` build).
- **Lean 4.** Installs the toolchain from `lean/lean-toolchain` through pinned Elan,
  restores `lean/.lake/build` and the pinned FepSketches dependency build under
  `lean/.lake/packages/FepSketches/.lake/build`, runs `lake exe cache get`, `lake build`,
  and compares `lake env lean Audit.lean` with the committed `lean/audit-output.txt`.

The local commands in [Local qualification](#local-qualification-fast-gate-vs-fresh-lean-build)
remain the release qualification path.

## Comparing qualification runs

The published Python wheel and source archive checksums identify exact distribution bytes. Rebuilding from the same source on another host can produce different bytes with a different backend, toolchain or archive timestamp. The documented Linux build records the interpreter, build backends and `SOURCE_DATE_EPOCH` used for byte comparison.

The native evidence manifest binds the module, compiler output, and dependency revisions produced by one Linux run. A second host generates its own manifest. Each build must independently match the committed scientific audit and the dependency revisions. To exercise the saved-evidence and tamper checks, set `CGNN_NATIVE_EVIDENCE` to the directory from a completed native run for the current Git commit and run `uv run --locked pytest tests/test_native_lean_gate.py`. The standard suite always checks genuine committed scientific inputs and real subprocess output. The native-evidence test is skipped until a matching run is supplied.
