# Generalized Notation Notation reader

The project reads discrete GNN models, constructs coherent theories, and checks the declared tensor shapes and axis order. The [source pin](../pyproject.toml) selects [GNN revision `9c8c9a21732c0e705ae64fae0972fb0f836e4676`](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/tree/9c8c9a21732c0e705ae64fae0972fb0f836e4676).

From the checkout root with Python 3.14 and uv, run the model and canonical-reader checks.

```sh
uv sync --locked
uv run --locked pytest -q tests/test_gnn_io.py tests/test_gnn_canonical.py --no-cov
```

The [model manifest](../models/sources.json) identifies each upstream example by path and SHA-256. The [distribution guide](../docs/distribution.md) explains how to install the same dependencies alongside a wheel.
