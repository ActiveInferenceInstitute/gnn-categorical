# lean/CategoricalGnn: agent guide

- Follow every rule in `../AGENTS.md`: `module`, `public import`, `@[expose] public section`, zero warnings, zero `sorry`/`admit`/`axiom`/`native_decide`, and standard axioms only (`propext`, `Classical.choice`, `Quot.sound`).
- Never open `FEP.GnnFactorized` wholesale and never use `Π` as an identifier.
- After any edit here, run `lake build`, `lake env lean Audit.lean > audit-output.txt`, and `uv run --locked categorical-gnn lean --write-receipt`.
