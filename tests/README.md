# Tests

```sh
uv run --locked pytest
```

Every test computes on real structures or on the GNN files in `models/`. There are no mocks, fakes or monkeypatches. The coverage gate is 90% of `src/categorical_gnn`, with branches.

For documentation changes, run both link checks from a Git checkout.

```sh
uv run --locked pytest -q tests/test_documentation_links.py tests/test_render_offline_assets.py
```

The public guide check resolves local paths against the Git index. A generated
file on disk cannot satisfy a guide link. This check skips in a source archive
without Git metadata. The offline tests exercise the renderer on small
bundles. To check the actual edition, [build the manuscript](../README.md#build-the-manuscript)
with rendering enabled. Each figure must open at full size from both its
section and the combined page. The cover has a separate byte comparison.

The table groups representative files by subject; run `pytest --collect-only` for the full list.

| Files | Representative subject |
|:--|:--|
| `test_logic.py`, `test_structures.py` | coherent logic and set-valued models |
| `test_schema.py`, `test_hardcode.py` | instance checks of the schema and hard-coding statements |
| `test_morphisms.py` | interpretations, reducts, pushouts, coequalizers |
| `test_arithmetic.py`, `test_generative.py` | arithmetics and the three theories |
| `test_gnn_io.py` | loading the repository models |
| `test_factorized.py` | factorized GNN files: reading, binding axes, theories, predictions, joint payload |
| `test_gnn_export.py`, `test_gnn_canonical.py` | writing GNN files, round trips, GNN validation and canonical comparison |
| `test_tying.py`, `test_pretty.py` | tied architectures and printing |
| `test_gnn_tying.py` | tie and fix declarations in GNN files and their round trip through GNN |
| `test_syntactic.py`, `test_cartesian.py`, `test_coherent.py`, `test_inversion.py` | the term category of a schema theory; its objects given by equations, with products and equalizers; entailment between coherent formulas; inversion as a translation |
| `test_markov.py`, `test_fep_formal_bridge.py` | the exact kernel mirror and the Lean crosswalk |
| `test_lean_library.py` | the Lean library's record and its grid arithmetic against the Python one |
| `test_diagrams.py`, `test_figures.py`, `test_plots.py` | string diagrams and figures |
| `test_analysis.py`, `test_findings.py`, `test_ledger.py`, `test_cli.py`, `test_build.py` | ledger, manuscript variables, scan gate, CLI, bundle |
| `test_properties.py`, `test_kernel_adversarial.py` | property-based and edge-case tests of the kernel |
