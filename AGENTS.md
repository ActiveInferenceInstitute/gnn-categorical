# gnn-categorical: agent guide

A standalone Python package and manuscript. Generative models written in GNN are presented as models of coherent theories, following arXiv:2604.15100, and tied to FEP_Formal by a verified crosswalk.

## Commands

```sh
uv sync --locked
uv run --locked pytest                       # full suite, coverage gate at 90%
uv run --locked ruff format --check src tests scripts
uv run --locked ruff check src tests scripts
uv run --locked mypy
uv run --locked categorical-gnn check        # exhaustive instance checks
uv run --locked python scripts/build.py --output output/build --no-render
bash scripts/gate.sh                         # all of the above, stopping at the first failure
```

## Rules that hold everywhere

- **Presentations, not categories.** The code builds finite presentations of theories and decides satisfaction in set-valued structures. Never claim that it constructs a syntactic category, a coherent functor or a 2-colimit.
- **Five claim statuses.** cited, instance-checked, lean-checked, lean-checked-upstream, analogy. An enumeration is never called a theorem or a proof. See `docs/claims.md`.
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
| Lean crosswalk | `fep_formal_bridge.py`, `data/crosswalk.yaml` |
| This repository's Lean library | `lean/`, `lean_library.py`, `data/lean_statements.yaml` |
| Release verification | `docs/distribution.md` |
- Write American English everywhere: prose, identifiers, file names, commands and labels (`factorized`, `normalize`, `analyze`, `fiber`, `center`). Do not change files copied from the GNN repository, the bibliography, or names that belong to another package, such as GNN's `canonicalise_b_matrix`.

## What evidence a push to `main` requires

Run `bash scripts/gate.sh` locally at the exact revision and keep its successful log. The Python tests check the Lean receipt and its source digests. When Lake and the built workspace are present, the gate also compares a new audit with the committed output. Release qualification includes the environment, source revision, logs and a verified attestation. See [distribution and qualification](docs/distribution.md).
