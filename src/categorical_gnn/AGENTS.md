# categorical_gnn: agent guide

- The kernel (`logic`, `structures`, `category`, `schema`, `hardcode`, `morphisms`, `arithmetic`, `generative`) imports only the standard library. Keep it that way.
- Only `gnn_io` and `gnn_canonical` import `gnn`, and `gnn_canonical` does so inside functions. `fep_formal_bridge` is the only reader of `fep_formal`.
- Public functions have type hints and docstrings. `mypy --strict` passes.
- A docstring that states a mathematical fact names its status: cited, instance-checked, lean-checked-upstream or analogy.
- New results reach the manuscript through `analysis.build_ledger` and `ledger.manuscript_variables`, never through prose.
