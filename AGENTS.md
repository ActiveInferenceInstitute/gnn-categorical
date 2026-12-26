# gnn-categorical: agent guide

A standalone Python package and manuscript. Generative models written in GNN are presented as models of coherent theories, following arXiv:2604.15100, and tied to FEP_Formal by a verified crosswalk.

## Commands

```sh
uv sync --locked
uv run --locked pytest -q --cov=categorical_gnn --cov-report=term  # 90% minimum
uv run --locked ruff format --check src tests scripts
uv run --locked ruff check src tests scripts
uv run --locked mypy
uv run --locked categorical-gnn check        # exhaustive instance checks
uv run --locked python scripts/build.py --output output/build --no-render
bash scripts/gate.sh                         # run the full gate after sync
```

Use `bash scripts/gate.sh --slow` after changing
[inversion.py](src/categorical_gnn/inversion.py). Review the regenerated
[enumeration results](src/categorical_gnn/data/slow-checks.json).
The standard gate reuses that file and checks it for staleness during the build.

## Trace a formal claim

1. For a [crosswalk](src/categorical_gnn/data/crosswalk.yaml) change, run
   `uv run --locked pytest tests/test_fep_formal_bridge.py`. It resolves
   Python paths and reads upstream Lean declarations as text. A name match
   cannot establish equivalence of implementations.
2. For a [local theorem mapping](src/categorical_gnn/data/lean_statements.yaml),
   run `uv run --locked categorical-gnn lean` and
   `uv run --locked pytest tests/test_lean_library.py`. These check the
   mapped declarations, sources and retained receipt.
3. For a fresh proof check, follow the [Lean build](README.md#the-lean-library)
   and retain the audit output. Use the [qualification guide](docs/distribution.md)
   for release logs and attestations. Keep the [claim register](docs/claims.md)
   aligned with the evidence.

## Rules that hold everywhere

- **Presentations, not categories.** The code builds finite presentations of theories and decides satisfaction in set-valued structures. Never claim that it constructs a syntactic category, a coherent functor or a 2-colimit.
- **Six claim statuses.** cited, instance-checked, lean-checked, lean-checked-upstream, proposition, analogy. An enumeration is never called a theorem or a proof. See `docs/claims.md`.
- **Evaluation, not inference.** The reduct of a model along an interpretation is the evaluation reduct or prediction. The word inference is reserved for inverting a model on data.
- **The manuscript lives in `docs/manuscript/`.** Its sections, bibliography and render configuration are there, not at the repository root.
- **No typed numbers in the manuscript.** Every number is a `{{TOKEN}}` from the ledger. `categorical_gnn.ledger.scan_literals` gates the build. Add a value to `analysis.py` or `build.py`, never to the prose.
- **No mocks.** Tests compute on real structures and on the files in `models/`.
- **Thin scripts.** `scripts/` wires arguments and calls `src/`. Logic lives in `src/categorical_gnn/`.
- **Pins.** GNN and FEP_Formal are pinned by commit in `pyproject.toml` and `uv.lock`. Changing a pin means re-running the crosswalk test and the full suite.
- **Lean.** No `sorry`, `admit`, `axiom` or `native_decide` in `lean/`. After any edit there, rebuild and regenerate `lean/build-receipt.json`; `tests/test_lean_library.py` fails until the receipt matches the files.
- **Generic guards.** A test that guards a class of defects checks the class, for example every crosswalk entry, not a named instance.

## Where things are

| Need | Go to |
|:--|:--|
| Logic, structures, models | `src/categorical_gnn/logic.py`, `structures.py` |
| Theorem 3.1 and 3.7 presentations | `schema.py`, `hardcode.py` |
| Interpretations, reducts, colimits | `morphisms.py` |
| The three theories of a generative model | `generative.py` |
| Results and manuscript variables | `analysis.py`, `ledger.py`, `build.py` |
| Lean crosswalk | `fep_formal_bridge.py`, `src/categorical_gnn/data/crosswalk.yaml` |
| This repository's Lean library | `lean/`, `lean_library.py`, `src/categorical_gnn/data/lean_statements.yaml` |
| Release verification | `docs/distribution.md` |
- Write American English everywhere: prose, identifiers, file names, commands and labels (`factorized`, `normalize`, `analyze`, `fiber`, `center`). Do not change files copied from the GNN repository, the bibliography, or names that belong to another package, such as GNN's `canonicalise_b_matrix`.

## What evidence a push to `main` requires

Run `bash scripts/gate.sh` locally at the exact revision and keep its successful log. The Python tests check the Lean receipt and its source digests. When Lake and the built workspace are present, the gate also compares a new audit with the committed output. Release qualification includes the environment, source revision, logs and a verified attestation. See [distribution and qualification](docs/distribution.md). `.github/workflows/ci.yml` runs the same Python gate and a fresh Lean build and audit on pushes to `main` and pull requests as hosted checks.

## Read the Institute readiness results

Categorical GNN is an installable package for working with coherent theories. Keep the retained Lean audit and any independent live rebuild distinct.

The [readiness manifest](.aii/readiness.json) declares the Python library
tier because the package does not operate a persistent HTTP service.
Its baseline identifies the default commit examined before adoption.
Keep the local commands above as the project checks. Record the candidate
commit, interpreter, command, exit status, executed tests and skips together.
A missing hosted check stays missing in the Institute report. The manifest
grants no waivers and publishes no status.
