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

## How much local sensitivity survives the readout?

A matching prediction at a single prior can hide a difference in sensitivity.
For example, an identity channel and a swap agree on a uniform binary prior.
Moving probability from the right state to the left makes their first outcomes
move in opposite directions. Even their Fisher information agrees in that case,
so the check compares the signed derivatives as well as the masses.

The example declares `"prior_direction": ["1", "-1"]` in first-model state order.
Omit this optional field for prediction alone. Each entry must be an integer
or fraction string such as `"-1/3"`, with a positive denominator. Entries must
sum to zero and vanish on zero-mass states. This keeps the perturbed prior
$p_t = p + t v$ valid for sufficiently small changes in either direction.
Keep every likelihood fixed.

For each likelihood $K(y|x)$, propagate both the mass $q(y)=\sum_x p(x)K(y|x)$
and the slope $w(y)=\sum_x v(x)K(y|x)$. On positive support the scores are
$s(x)=v(x)/p(x)$ and $r(y)=w(y)/q(y)$. A score on a zero-mass label appears as
`null` in JSON and contributes nothing to the sum.

| Position | First mass | First slope | Directional Fisher information | Loss at this step |
| --- | ---: | ---: | ---: | ---: |
| Prior | 1/2 | 1 | 4 | — |
| Sensor | 11/20 | 7/10 | 196/99 | 200/99 |
| Readout | 53/100 | 21/50 | 1764/2491 | 313600/246609 |

The `directional_fisher` record contains `prior`, `stages` in model order and
`direct` for the composite. At each step the check computes the input information
$\sum_x p(x)s(x)^2$, the output information $\sum_y q(y)r(y)^2$ and the loss

$$
\sum_{x,y:\, p(x)K(y|x)>0} p(x)K(y|x)\,[s(x)-r(y)]^2.
$$

It checks that output information plus loss equals input information, including
for the composite. Here the losses sum to `8200/2491`. A step is marked
`preserved` when every positive-weight pair has matching scores. This depends
on the chosen direction. A sensor that merges equally scored states can retain
all local sensitivity in one direction and erase a transfer between those states.

These are exact **instance-checked** comparisons. The upstream prediction
declaration covers prediction alone. A new direction, a parameter-dependent
likelihood or a change of support would need its own analysis.
