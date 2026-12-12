# Indexed transition examples

These two Apache-2.0 GNN files were authored for this repository. Each binds the four axes in the order index, next state, previous state and action.

| File | Schedule | Exact result |
| --- | --- | --- |
| `lamp_modes.md` | Five steps through standby, mains and battery modes: 2, 0, 1, 2, 1 | Every transition column sums to one. |
| `sensor_warmup.md` | Two phases, holding the final phase over four steps: 0, 1, 1, 1 | At phase 1, boost action 1, previous state 0, the column sums to 7/8. All other columns sum to one. |

The deliberately defective sensor file provides a counterexample for exact checking. Both examples bind without dropped tensors. Currying the index and action gives the same stochasticity verdict as the indexed presentation. Run `pytest tests/test_indexed.py` to reproduce both results.
