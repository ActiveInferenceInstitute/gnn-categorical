# Qualify a routed chain of finite likelihoods

To check a proposed interpretation of a sequence of discrete GNN models, run:

```bash
uv run --locked categorical-gnn compose-likelihoods docs/examples/likelihood-chain.json
```

The JSON manifest names each instance, its GNN file (relative to the manifest), its
SHA-256 digest, and ordered labels for its input states and output outcomes. Adjacent
ports must use the same ordered labels. The labels declare the proposed interpretation;
model dimensions alone cannot establish what a state or observation means.

The command reads the authored likelihood matrix `A[outcome,state]` for each model
and the first model's prior `D[state]`. It checks nonnegativity and exact normalization,
composes the finite kernels, and compares prediction through the composite with
stepwise prediction. Decimal entries are represented as exact rationals. Each displayed
fraction is in the reported output-label order.

In the [example](examples/likelihood-chain.json), the sensor maps a uniform prior to
`[11/20, 9/20]`. The second likelihood produces a first-outcome probability of
`(4/5)(11/20) + (1/5)(9/20) = 53/100`. The output is `[53/100, 47/100]` by both methods.

The `gnn-categorical-composition-evidence/v1` result binds the input manifest and files
by digest. Its `instance-checked` claim applies to these data and this interpretation.
The separate `lean-checked-upstream` crosswalk entry identifies the general predictive
composition theorem. A chain of likelihoods covers the explicitly selected tensors.
Transitions, policies, interactive execution, and non-GNN participants need their
own evidence. Exit 0 denotes a passed instance. Exit 1 prints a JSON result for an
incompatible, unsupported, or failed check. Exit 2 diagnoses invalid input or a source
digest mismatch on standard error.
