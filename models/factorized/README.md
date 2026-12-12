# Factorized GNN models

These three unmodified GNN 6.0.0 example models use Apache-2.0. Their SHA-256 digests and upstream file paths are in the [source manifest](../sources.json). The table describes the tensors that the factorized reader binds.

| File | Source path in GNN | Tensors | State factors | Modalities |
|:--|:--|:--|:--|:--|
| `factorized_posterior.md` | `input/gnn_files/structured/factorized_posterior.md` | `A_m0` `A_m1` `B_f0` `B_f1` `C_m0` `C_m1` `D_f0` `D_f1` | `s_f0`, `s_f1` | `o_m0`, `o_m1` |
| `multi_agent_coordination.md` | `input/gnn_files/multiagent/multi_agent_coordination.md` | `A_agent1` `A_agent2` `B_agent1` `B_agent2` `C_agent1` `C_agent2` `D_agent1` `D_agent2` | `s_agent1`, `s_agent2` | `o_agent1`, `o_agent2` |
| `tmaze_epistemic.md` | `input/gnn_files/discrete/tmaze_epistemic.md` | `A_loc` `A_rew` `B_loc` `B_ctx` `C_loc` `C_rew` `D_loc` `D_ctx` | `s_loc`, `s_ctx` | `o_loc`, `o_rew` |

These files are read by `categorical_gnn.factorized.load`, which binds each tensor axis to a declared variable by name and by the `Connections` section. They are kept apart from `models/*.md` because the per-model analysis, the enumeration checks, the comparison with GNN's canonical builder and the FEP_Formal bridge read the single-factor layout only. The ledger and the `factorized` command cover these files too, with their predictions checked against the Markov mirror and a string diagram.

- `factorized_posterior.md` declares `B_f0[4,4,3]` and writes its literal as three matrices of four by four. The dimensions leave one reading, one matrix per action, and the loader records it as `action-outer`.
- `multi_agent_coordination.md` has two agents with no tensor between them. Each agent's `B` is declared `[4,4,3]` and written as three matrices, so both are recorded as `action-outer`.
- `tmaze_epistemic.md` has a cubic `B_loc`. Its `b_tensor_order` entry declares the order next state, previous state, action, so the loader keeps the literal as it stands, and it reports the other reading beside it.
- The action variables of `tmaze_epistemic.md` are declared with other sizes than the action axes of its transition tensors, so those axes have index sorts of their own, `U_loc` and `U_ctx`.
