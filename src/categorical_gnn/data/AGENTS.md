# categorical_gnn/data: agent guide

- Keep every file here Apache-2.0 compatible (it is packaged inside the wheel).
- Update `lean_statements.yaml` whenever audited Lean declarations are added or renamed, then run `categorical-gnn lean`.
- Regenerate `slow-checks.json` only via `uv run --locked categorical-gnn check --slow` after changes to `inversion.py`.
- Keep `crosswalk.yaml` verified against the pinned `fep-formal` distribution (`tests/test_fep_formal_bridge.py`).
