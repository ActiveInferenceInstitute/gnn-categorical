# The FEP_Formal bridge

FEP_Formal is a Lean 4 formalization of the Free Energy Principle and Active Inference. This project depends on its Python distribution, pinned by commit, which ships the Lean sources as package data.

## What is checked

`categorical_gnn.fep_formal_bridge.verify_crosswalk()` reads `src/categorical_gnn/data/crosswalk.yaml` and, for every entry:

- finds the named Lean file in the installed FEP_Formal distribution,
- parses its declarations with their namespaces and requires the named declaration to be present,
- imports the named Python object.

It returns a list of problems, and the test suite requires the list to be empty. The lookup check is
over the whole table.

## Source review and proof evidence

The pilot rows are `FEP.FiniteKernel.posterior` and `FEP.FiniteKernel.posterior_mul_predictive`.
Each records the reviewed statement and the SHA-256 of `finite_probability.lean` at the exact
`fep_formal_revision` in the crosswalk. The verifier checks the file digest and compares the
recorded statement with the resolved declaration's header, ignoring whitespace between tokens.
Refreshing the digest alone does not clear a changed hypothesis. Ambiguous declarations and
headers outside the pilot's supported syntax are rejected. Comments and unrelated edits in the
same file still trigger a digest mismatch. This is a textual check, not a comparison of elaborated
Lean types; it does not detect drift confined to imports or other files.

| Evidence | What it establishes |
|:--|:--|
| `verify_crosswalk()` | The named declarations and Python objects resolve, and both the reviewed file digest and the recorded declaration headers match. |
| `posterior_mul_predictive_holds` | The Bayes reconstruction equality holds on the supplied finite, exact-rational instance. A passing instance cannot certify the general theorem or clear a source-review failure. |
| An upstream Lean build at the pinned revision | Kernel checking of the upstream statement. The `lean-checked-upstream` label refers to upstream evidence; this verifier does not run Lean or verify a build receipt. |

A crosswalk match does not establish that the Python implementation is equivalent to the Lean one.

## Entries with no Lean counterpart

The coherent-logic entries cover schema theories, hard coding, the coequalizer
step and the evaluation reduct. They carry `lean_declaration: null` in the
upstream crosswalk. The [local Lean statement map](../src/categorical_gnn/data/lean_statements.yaml)
records their declarations in this repository's library.

## Ontology conformance

`ontology_conformance(model)` reports which ontology bindings required by Lean's `DiscreteConforms` a GNN file carries, and whether each tensor has the required dimensions and normalization, together with `well_formed` and `well_formed_problems`, a Python mirror of FEP_Formal's own `WellFormed` predicate over the file's own sections. The normalization half is a theorem of this repository's Lean library: `CategoricalGnn.stochastic_iff_payload` and `CategoricalGnn.ManySorted.Generative.model_stochTheory_rat_iff_payload` prove that a rational payload models the stochastic theory exactly when its cast meets the `A`, `B`, `D` and `E` payload fields of `DiscreteConforms`.

## Factorized models

`DiscreteConforms` is about one state space, one outcome space and one policy space. `categorical_gnn.factorized.joint_conformance(bound)` forms the joint payload of a factorized model on the products of its state factors, modalities and controls, each entry the product of the factors' entries, and reports whether the likelihood, transition, initial-state and habit fields hold, each computed entry by entry over exact rationals. A field is not formed when the file lacks a tensor the product needs or the product has more entries than the limit. The declaration fields, which ask for variables named `A` to `E`, are listed as not applicable. The preference field, well-formedness of the document and the parameterization and ontology bindings are listed as not reported.

`lean/CategoricalGnn/FactorizedBridge.lean` proves one direction for the joint payload: a rational factorized assignment that satisfies the law sequents has a joint payload that meets the likelihood, transition and initial-state fields, and the habit field when every factor has a habit. The joint payload is FEP_Formal's `FEP.GnnFactorized.FactorizedPayload.joint` (file `gnn_denotation_factorized.lean`), applied to the assignment cast to the reals (`Payload.toFactorized`), and the statement follows from FEP_Formal's own theorems about that payload. `toFactorized_joint` proves that it equals the cast of the products of the rational entries, which is what `joint_conformance` computes. `toFactorized_lawful_iff` proves that the cast assignment meets FEP_Formal's `FactorizedPayload.Lawful` exactly when it satisfies the law sequents with a habit for every factor and every preference vector is a law.

For a single product field, such as a prior or a preference vector, the file also proves an exact converse: `vectorLaw_pi_iff` (over the reals, delegating directly to upstream `FEP.GnnFactorized.vectorLaw_pi_iff` at FEP_Formal 2.2.0) and its rational corollary `isLaw_pi_iff` say that a product of vectors over a finite family is a law exactly when the product of the factors' totals is `1`, whether or not each factor is itself a law — two priors with totals `2` and `1 / 2` make a law when multiplied. This converse is about one `VectorLaw`-typed field, not about `FactorizedPayload.Lawful` as a whole, which also carries likelihood and kernel payload conditions that this file does not give a converse for.

`categorical_gnn.factorized.conformance(bound)` reports the conditions of this project's Lean predicate `BoundDesc.FactorizedConforms` for a factorized file. FEP_Formal's `FEP.GnnFactorized.FactorizedConforms` is a different predicate: it asks that every likelihood be declared with every state factor in one order, that every transition tensor have an action axis, that every factor have a habit, and that the preference vectors be declared, parameterized and laws. The predicate here follows a bound file, in which a likelihood is declared with the factors it reads, an action axis and a habit are optional and nothing is asked of the preferences. `BoundDesc.FactorizedConforms.upstream` proves FEP_Formal's predicate from this one under extra hypotheses that supply its missing shape (one order every likelihood reads, an action axis on every transition, a habit for every factor, and a declared, parameterized, lawful preference vector for every modality); the converse is not proved, since this predicate asks strictly less. The report covers: each tensor's declared dimensions against the dimensions its binding gives, whether it is parameterized, the ontology term it is bound to, and whether the tensors are lawful, together with `well_formed` and `well_formed_problems`, the same Python mirror of FEP_Formal's `WellFormed` that `ontology_conformance` reports.

## Updating the pin

1. Set the same FEP_Formal commit in the `fep-formal` source in
   [`pyproject.toml`](../pyproject.toml) and the `FepSketches` dependency in
   [`lean/lakefile.lean`](../lean/lakefile.lean).
2. Regenerate the Python lock with `uv lock` from the checkout root and the
   Lean manifest with `lake update FepSketches` from `lean/`. Review both pins.
3. Update `fep_formal_revision` and `fep_formal_version` in the
   [crosswalk](../src/categorical_gnn/data/crosswalk.yaml) against that revision.
4. From the root, run `uv run --locked pytest tests/test_fep_formal_bridge.py`.
   A renamed or removed declaration appears as a named problem. For a changed
   fingerprint, review the statements, hypotheses and Python mappings before
   updating the reviewed statements and digests from the packaged sources.
5. Follow the [Lean build instructions](../lean/README.md#build) to fetch the
   Mathlib cache, then run `lake build` and `lake env lean Audit.lean` from
   `lean/` to check this project's bridge against the refreshed dependency.
   Keep the build and audit evidence separate from the source and instance checks.

## Factorized ontology annotations

`FEP.GnnDenotation.DiscreteConforms` fixes one ontology term for each of `A` through `E`.
Factorized GNN files annotate each per-factor or per-modality tensor with its own domain term:

| File | Tensor | Ontology term in `ActInfOntologyAnnotation` |
|:--|:--|:--|
| `multi_agent_coordination.md` | `A_agent1`, `A_agent2` | `LikelihoodMatrix` |
| `multi_agent_coordination.md` | `B_agent1`, `B_agent2` | `TransitionMatrix` |
| `multi_agent_coordination.md` | `C_agent1`, `C_agent2` | `LogPreferenceVector` |
| `multi_agent_coordination.md` | `D_agent1`, `D_agent2` | `PriorOverHiddenStates` |
| `tmaze_epistemic.md` | `A_loc`, `A_rew` | `LocationLikelihoodMatrix`, `RewardLikelihoodMatrix` |
| `tmaze_epistemic.md` | `B_loc`, `B_ctx` | `LocationTransitionMatrix`, `ContextTransitionMatrix` |
| `tmaze_epistemic.md` | `C_loc`, `C_rew` | `LocationPreferenceVector`, `RewardPreferenceVector` |
| `tmaze_epistemic.md` | `D_loc`, `D_ctx` | `LocationPrior`, `ContextPrior` |
| `factorized_posterior.md` | `A_m0`, `A_m1` | `LikelihoodMatrixModality0`, `LikelihoodMatrixModality1` |
| `factorized_posterior.md` | `B_f0`, `B_f1` | *(unannotated in `ActInfOntologyAnnotation`)* |
| `factorized_posterior.md` | `C_m0`, `C_m1` | `PreferenceModality0`, `PreferenceModality1` |
| `factorized_posterior.md` | `D_f0`, `D_f1` | `PriorFactor0`, `PriorFactor1` |

**Ontology coverage.** Both `BoundDesc.Binds` /
`BoundDesc.FactorizedConforms` (`hasOntology` in `lean/CategoricalGnn/FactorizedConforms.lean`,
discharged by `decide` in `BoundConforms.lean` for `multi_agent_coordination.md` and
`tmaze_epistemic.md`) and `categorical_gnn.factorized.conformance` (`annotated` per tensor
and required by `holds`) now require every tensor the predicate names (`A`, `B`, `D`, and
any recorded `E`) to carry a non-empty `ActInfOntologyAnnotation` entry, without fixing
domain term names. `factorized_posterior.md` fails this coverage check on `B_f0` and `B_f1`
(4 of 6 annotated), in addition to failing `WellFormed` on its grouped-source connections.
Upstream `FEP.GnnFactorized.FactorizedConforms` remains unchanged (`FactorizedConforms.upstream`
forgets the extra ontology coverage fields when deriving the upstream predicate).
