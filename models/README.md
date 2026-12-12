# GNN models

The fifteen models below were obtained unchanged from GNN 6.0.0 at `574a43ed25670d52e1e6c0a8418ab25cb2f47041`. The upstream NOTICE licenses its examples under Apache-2.0. The [source manifest](sources.json) records the upstream path and SHA-256 of each file.

| File | Source path in GNN | Tensors | Sizes (outcomes, states, actions) |
|:--|:--|:--|:--|
| `actinf_pomdp_agent.md` | `input/gnn_files/discrete/actinf_pomdp_agent.md` | A B C D E | 3, 3, 3 |
| `bnlearn_causal_model.md` | `input/gnn_files/discrete/bnlearn_causal_model.md` | A B C D | 2, 2, 2 |
| `categorical_smoothing.md` | `input/gnn_files/thrml/categorical_smoothing.md` | A B C D E | 2, 3, 2 |
| `curiosity_driven_agent.md` | `input/gnn_files/precision/curiosity_driven_agent.md` | A B C D E | 5, 5, 4 |
| `deep_planning_horizon.md` | `input/gnn_files/discrete/deep_planning_horizon.md` | A B C D | 4, 4, 4 |
| `dynamic_perception.md` | `input/gnn_files/basics/dynamic_perception.md` | A B D | 2, 2 |
| `hmm_baseline.md` | `input/gnn_files/discrete/hmm_baseline.md` | A B D | 6, 4 |
| `markov_chain.md` | `input/gnn_files/discrete/markov_chain.md` | A B D | 3, 3 |
| `multi_armed_bandit.md` | `input/gnn_files/discrete/multi_armed_bandit.md` | A B C D | 3, 3, 3 |
| `pomdp_gridworld_3x3.md` | `input/gnn_files/pomdp_gridworld/pomdp_gridworld_3x3.md` | A B C D E | 9, 9, 5 |
| `precision_weighted.md` | `input/gnn_files/precision/precision_weighted.md` | A B C D E | 3, 3, 3 |
| `pymdp_scaling_N4_T100.md` | `input/gnn_files/pymdp_scaling_study/pymdp_scaling_N4_T100.md` | A B C D | 4, 4, 4 |
| `simple_mdp.md` | `input/gnn_files/discrete/simple_mdp.md` | A B C D | 4, 4, 4 |
| `static_perception.md` | `input/gnn_files/basics/static_perception.md` | A B C D | 2, 2, 2 |
| `two_state_bistable.md` | `input/gnn_files/discrete/two_state_bistable.md` | A B C D E | 2, 2, 2 |

Every `.md` file here other than this guide and `AGENTS.md` is loaded by the analysis, the tests and the manuscript build. The digest of each file is recorded in the build ledger.

## Observations at the pinned revision

These are properties of the copied files, reported and not repaired.

- `bnlearn_causal_model.md`, `curiosity_driven_agent.md` and `precision_weighted.md` load through the GNN extractor, but the pinned `gnn validate --strict` reports findings on them: undeclared parameterized variables `C` and `D` in the first, and connections such as `γ>G` that its connection grammar does not parse in the other two. `tests/test_gnn_canonical.py` records the exact messages.
- `categorical_smoothing.md` has a three-axis `B` of dimensions 3, 3, 2 with an explicit `b_tensor_order`. It has no action-outer reading, since that reading would need 3, 2, 3 to be square in the state axes.
- `deep_planning_horizon.md` lists the connection `G>π` twice. The connection schema counts it once.
- `two_state_bistable.md` declares `b_tensor_order: action_next_state_previous_state`. `pomdp_gridworld_3x3.md` and `categorical_smoothing.md` declare the canonical order.
- Models whose `B` is a cube and that declare no order in `ModelParameters` are read by GNN's canonical builder in the order a `StateSpaceBlock` line states, such as the comment `B[next_state, previous_state, actions]`, when the masses give laws in that order, and otherwise action-first when they give laws there. `simple_mdp.md` and `pymdp_scaling_N4_T100.md` state the canonical order and give laws in it, so they are read as stated; `actinf_pomdp_agent.md` states it too and gives laws only action-first, so it is read action-first. At GNN 5.1.0 the builder ignored the statement and read all three action-first. `categorical_gnn.gnn_canonical.orientation_report` shows the three readings side by side.
- GNN's extractor detects the order of a three-axis `B` when exactly one order gives laws, and refuses a file that declares another order (`GNN-E002`, an orientation contradiction). `two_state_bistable.md` declares `action_next_state_previous_state` and its masses give laws only in that order, so a file written from its tensors must declare it again: `gnn_io.load` records it as `declared_b_order`.

## Files surveyed and not copied

The other 31 Markdown files under `input/gnn_files/` at the pinned revision were tried with `gnn_io.load` on a copy of the pinned content, and then `generative.shape_of`. None is in the list above. Three of them have one tensor per factor, modality or agent; `gnn_io.load` refuses them and `categorical_gnn.factorized` reads them, and they are copied to `factorized/`. The survey was rerun at 6.0.0; against 5.1.0 it differs in one new file, `continuous/joint_gaussian_agents.md`, and in the two indexed upstream files, which changed after 5.1.0.

| Source path | Result |
|:--|:--|
| `INDEX.md`, `README.md`, `pomdp_gridworld/README.md`, `pomdp_gridworld/AGENTS.md`, `pymdp_scaling_study/README.md`, `recursive/README.md`, `thrml/README.md` | documentation, no likelihood tensor `A` |
| `continuous/continuous_navigation.md`, `damped_oscillator_bias.md`, `factored_continuous_lgssm.md`, `independent_gaussian_agents.md`, `joint_gaussian_agents.md`, `multi_agent_lgssm.md`, `ngclearn_lgssm.md`, `predictive_coding_agent.md`, `stochastic_dynamics.md` | continuous linear-Gaussian models, no likelihood tensor `A` (`joint_gaussian_agents.md` is new in GNN 6.0.0) |
| `continuous/hybrid_discrete_continuous.md` | loads and has a supported shape, but also declares `F`, `H`, `Q`, `R`, `prior_mean` and `prior_cov`, which the loader drops |
| `discrete/regime_switched_dynamics.md` | GNN 6.0.0 example with an indexed `B_regime`; the indexed reader binds its complete tensor and reports no defects. |
| `discrete/time_varying_dynamics.md` | GNN 6.0.0 example with a hold-last `B_t` schedule; the indexed reader reports one exact-rational defect in phase 0 action 1. |
| `discrete/tmaze_epistemic.md`, `structured/factorized_posterior.md`, `multiagent/multi_agent_coordination.md` | factorized: per-factor, per-modality or per-agent tensor names, no plain `A`. Copied to `factorized/` and read by `categorical_gnn.factorized` |
| `hierarchical/hierarchical_pomdp.md`, `hierarchical/temporal_hierarchy.md`, `multiagent/stigmergic_swarm.md` | per-level or per-agent tensor names (`A_level1`, `A_agent1`), no plain `A`. `categorical_gnn.factorized` refuses the two hierarchical files with the tensor named. It binds `stigmergic_swarm.md`, which also defines environment parameters that are not tensors of the theories, so that file is not copied |
| `learning/dirichlet_likelihood_learning.md` | loads and has a supported shape, but also declares `dirichlet_A`, which the loader drops |
| `multiagent/multi_agent_coordination_acceptance.md` | loads and has a supported shape, but is a multi-agent model whose agent and message-passing parameters the loader drops |
| `pymdp_scaling_study/pymdp_scaling_N8_T100.md`, `N16_T100.md`, `N32_T100.md`, `N64_T100.md` | load and have supported shapes; left out for size, since the exhaustive checks scale with the entries of `B`. `N4` is kept as the representative |

A file that loads only because the loader drops part of its specification would present a different model from the one authored, so those files are not copied. `docs/claims.md` states what the package may say about the files it does copy.


## Factorized models

`factorized/` holds three of GNN's examples with one tensor per state factor, modality or agent, copied unchanged and byte-identical to the pinned revision. They are read by `categorical_gnn.factorized` and are not in the list above. See `factorized/README.md`.

## Models authored here

`tied/` holds GNN files written by this package that declare ties and fixes of tensor entries in a `## Tying` section. They are not copied from GNN, and they are not in the list above. See `tied/README.md`.

## Indexed-transition models

The independently authored [indexed examples](indexed/README.md) exercise both schedule conventions, including one exact column defect. The indexed reader retains their complete four-dimensional tensors.
