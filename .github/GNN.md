# Generalized Notation Notation reader

The project reads discrete GNN models, constructs coherent theories, and checks the declared tensor shapes and axis order. The [source pin](../pyproject.toml) selects [GNN revision `5f1c4bff16f1cb36b22dc3f9869732fcd43f6a0a`](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/tree/5f1c4bff16f1cb36b22dc3f9869732fcd43f6a0a).

From the checkout root with Python 3.14 and uv, run the model and canonical-reader checks.

```sh
uv sync --locked
uv run --locked pytest -q tests/test_gnn_io.py tests/test_gnn_canonical.py --no-cov
```

The [model manifest](../models/sources.json) identifies each upstream example by path and SHA-256. The [distribution guide](../docs/distribution.md) explains how to install the same dependencies alongside a wheel.
