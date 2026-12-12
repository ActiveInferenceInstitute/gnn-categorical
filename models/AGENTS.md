# models: agent guide

- Do not edit these files to make a check pass. A model that fails the stochastic theory is a result the manuscript reports.
- Adding a model: use an upstream example with a commercial reuse grant, record its exact bytes and attribution in `sources.json`, add a row to `README.md`, and run the suite. The model must be a single-factor discrete model with a likelihood tensor `A`.
- `factorized/` holds GNN's own examples with several state factors and modalities, read by `categorical_gnn.factorized`. They are not in the model list; see `factorized/AGENTS.md`.
- `tied/` holds files authored here that declare ties and fixes. They are not in the model list; see `tied/AGENTS.md`.
- The manuscript quotes facts about `actinf_pomdp_agent.md`. `build.exemplar_variables` fails loudly if that file changes in a way the prose depends on.
