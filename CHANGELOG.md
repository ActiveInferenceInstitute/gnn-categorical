# Changelog

## Unreleased

- Wheel metadata now carries the pinned Git revisions for `fep-formal` and `generalized-notation-notation` as PEP 508 direct references, synchronizing the candidate release line's packaging fix; the manuscript gate rejects malformed placeholders.
- Claim-status documentation records the sixth `proposition` status, and hosted Python/Lean CI runs on pushes to `main` and pull requests.
- The manuscript claim-status declaration names all six statuses, including `proposition`, and a focused gate checks manuscript cross-reference metadata and the pinned dependency revisions in the distribution guide.

## 2026.12.16

- The routed likelihood check accepts a prior direction and reports exact Fisher information and loss at each stage. The manuscript draws these instance results from the ledger.
- The package and citation metadata use the same calendar version. The [source pins](requirements-source-pins.txt) and [model manifest](models/sources.json) remain fixed. Use the [qualification guide](docs/distribution.md) to distinguish an instance calculation, verification of retained proof receipts and a fresh Lean build.

## 2026.12.12

- The first calendar release records eighteen unchanged Apache-2.0 GNN examples from upstream 6.0.0, including per-file provenance and attribution.
- Two newly authored indexed models exercise a lawful regime schedule and a hold-last phase with one exact column defect. Both are included in the source distribution.
- Wheel installs can use the explicit Git dependency revisions in `requirements-source-pins.txt`.

- The pinned GNN reader records transition axis order and preserves it through round trips. The public example manifest identifies the source release and file digests independently of the reader pin.
- The routed-composition example compares label-aware staged and direct predictions using exact arithmetic.

## Library features

- Coherent logic kernel: signatures, theories, set-valued structures, homomorphisms, enumeration.
- Functorial schemas as theories and the hard-coding presentation.
- Interpretations, evaluation reducts, pushouts and coequalizers of presentations.
- Arithmetics: binary floating point, decimal rationals, grid and modular.
- Architecture, stochastic and fixed theories of discrete generative models read from GNN files.
- Exact Markov mirror of the FEP_Formal kernel layer and a verified crosswalk to its Lean declarations.
- String diagrams, schema graphs and manuscript figures.
- Tied and fixed architectures with structural hypotheses, and text and LaTeX printing of theories.
- Factorized models: GNN files with one tensor per modality and per state factor are read with every tensor kept, axes are bound to variables by name and by `Connections`, the three theories are built, and each modality has its own evaluation translation. A factorized model is written back as a GNN file that GNN validates and that binds again to the same shape and tensors, its predictions are checked against the exact Markov mirror and a string diagram, the ledger records it, and an enumeration check lists every model of a two-factor shape.
- The term category of a finite schema theory, built from paths and equations, with its functors to finite sets matched to the models of the theory.
- Coherent formulas of a schema theory: normal forms, a decision of entailment in all set-valued models through presented models with countermodels, images and unions as formulas, and a bounded check that functional relations are term-defined.
- The objects of the syntactic category of a schema theory that are given by equations in contexts of several variables, with term-defined morphisms written as formulas, products, equalizers, and an enumeration check of their universal properties and their denotation in models on listed families.
- Bayesian inversion as a translation of theories that sends a posterior relation to Bayes' rule with the division cleared, with an enumeration check, over two finite rings, that its translated sequents hold in a model exactly when the evidence of that model is invertible.
- Lean statements for inversion: the inversion translation, the four sequents of the theory of a posterior as syntax, and that their translations hold exactly when the evidence is a unit, for finite commutative rings in which every element is non-negative, on any carriers with the hard coding of the posterior theory included, and exactly when it is not zero for ordered fields with non-negative joint masses. Over the rationals the package computes the posterior by division and checks each value against the translated formula.
- The joint payload of a factorized model against FEP_Formal's payload conditions: a Lean statement in one direction and a report for each factorized file, recorded in the ledger.
- The description that the binding of a factorized file produces, as a Lean structure with its reading in the factorized layout, and the descriptions of the example files written into the Lean library by `categorical-gnn lean --write-examples`.
- A conformance predicate for factorized documents in the Lean library, with FEP_Formal's document type, and a report of its conditions for each factorized file, recorded in the ledger.
- Inversion through a likelihood over several state factors: the posterior on joint states and its marginals as translations, an enumeration check, and the posteriors of the factorized files in the ledger under schema version 7.
- One-step string diagrams for factorized models, and GNN's own reading of their transition tensors beside the loader's.
- Ties, fixes and point-mass hypotheses declared in a GNN file by a `Tying` section, read into a theory, written back in a normal form, and kept through GNN's own validation.
- GNN export with round trip and validation, and comparison with GNN's canonical builder.
- A Lean 4 library with a verified record: many-sorted coherent sequents, translations into defined terms, the satisfaction lemma, hard coding and its categoricity, the fiber statement, the architecture, stochastic and fixed theories as coherent theories with their models over a fixed arithmetic and, hard coded, on any carriers, the stochastic and fixed theories and the evaluation translation for families of state factors and modalities, homomorphisms with the reduct as a functor on structures, the hard coding of the theory of a law, with the translation of every sequent of that theory holding in every model of the hard-coded stochastic theory over a finite semiring, the factorized theories with their hard coding on arbitrary carriers, the evaluation translation with the proposition that every model of the stochastic theory satisfies the translated law sequents over commutative semirings, and the equivalence of the stochastic theory over the rationals with the payload fields of FEP_Formal's `DiscreteConforms`.
- Results ledger, manuscript variables, typed-numeral scan gate and command line interface.
- Manuscript rendered through the docxology/template pipeline.
- The manuscript sources moved from `manuscript/` to `docs/manuscript/`.
