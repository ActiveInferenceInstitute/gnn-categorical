# categorical_gnn data

Packaged Apache-2.0 metadata shipped inside the `categorical-gnn` wheel:

- `crosswalk.yaml`: declaration-level crosswalk between Python objects and pinned `FEP_Formal` Lean declarations.
- `lean_statements.yaml`: statement map linking manuscript labels, Python entry points, and audited declarations in `lean/`.
- `slow-checks.json`: persisted opt-in slow-tier enumeration result (`categorical-gnn check --slow`), keyed by the SHA-256 digest of `inversion.py`.
