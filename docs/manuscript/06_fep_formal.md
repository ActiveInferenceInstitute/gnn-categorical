# The bridge to FEP_Formal {#sec:fepformal}

FEP_Formal formalizes finite probability, Active Inference and their GNN denotation in Lean against Mathlib [@friedman2026fepformal; @mathlib2020]. This project depends on its Python distribution at the pinned revision `{{FEP_FORMAL_REVISION}}`, which ships the Lean sources as package data. The bridge reads those sources. It does not compile them, so every Lean statement cited here has the status *Lean-checked upstream*: it is a declaration of FEP_Formal at that revision, and its verification is FEP_Formal's own.

## What each side provides {#sec:division}

The two projects formalize adjacent layers and overlap in one place.

FEP_Formal provides finite laws and finite kernels as structures with non-negativity and unit-sum fields, kernel composition with identity and associativity, a category of finite kernels with a functor to types that sends a kernel to its action on laws, a generative model structure with the five fields $D$, $B$, $A$, $C$ and $E$, variational and expected free energy with their bounds and decompositions, and a decidable well-formedness predicate on GNN documents with a denotation into the generative model structure.

This project provides the layer that FEP_Formal does not have: signatures, coherent theories, their set-valued models, interpretations and reducts, schemas as theories, hard coding, and the three theories of [@def:theories]. FEP_Formal imports no model theory and no coherent or regular category theory from Mathlib, so it has no object for these constructions to be compared with. The Lean library of this repository states them (Section [-@sec:lean]) and requires FEP_Formal's Lean package at the pinned revision, so the two are joined where they overlap.

The overlap is the passage from a GNN file to a generative model. In Lean, the denotation takes a document, a table of numbers and a proof of conformance, and returns a generative model. Conformance requires the document to be well formed, the tensors to be declared with the right dimensions and bound to the right ontology terms, and the numbers to be stochastic. In this project, a GNN file with its tensors is a model of the stochastic theory over the rationals exactly when its probability tensors are non-negative with unit columns. The second condition is the stochasticity half of Lean's conformance predicate, stated as satisfaction of sequents instead of as fields of a structure. This correspondence is a theorem of the Lean library in this repository. With the stochastic theory written as a many-sorted coherent theory, a tensor assignment with rational entries is a model of it over the rationals exactly when its entries, read into the reals, meet the likelihood, transition, initial-state and habit fields of the payload half of `DiscreteConforms` (`model_stochTheory_rat_iff_payload`, with `stochastic_iff_payload` for the law conditions alone). Every rational payload whose cast conforms is therefore a model of the stochastic theory. The converse needs more than the stochastic theory gives: conformance also asks that the document be well formed and bound to the ontology, and that the preference tensor be a law.

## The crosswalk {#sec:crosswalk}

The package carries a crosswalk of {{CROSSWALK_ENTRIES}} entries. Each entry names a Python object, a Lean declaration with its file, the relation between them and a status. A test parses the Lean sources in the installed FEP_Formal distribution and fails if any named declaration is absent or any Python path does not resolve. The test is written against the whole table, so a renamed declaration upstream is caught whichever entry it affects.

| Relation | Entries | Meaning |
|:--------------------|-------:|:------------------------------------------|
{{CROSSWALK_RELATION_ROWS}}

: Crosswalk entries by relation. {#tbl:crosswalk}

![Crosswalk entries by relation and by kind of Lean declaration. Definitions are mirrored, theorems are instance-checked, and the coherent-logic layer has no Lean counterpart in FEP_Formal.](../figures/crosswalk.png){#fig:crosswalk width=84% alt="A matrix of counts of crosswalk entries by relation and by kind of declaration, with row and column totals."}

Of the entries, {{CROSSWALK_LEAN}} point at Lean declarations and {{CROSSWALK_NO_LEAN}} are recorded as having no Lean counterpart. The second group is the coherent-logic layer: the schema theory, hard coding, the coequalizer step and the evaluation reduct. Recording them in the table keeps the gap in view.

The Python module that mirrors the Lean kernel layer uses exact rational arithmetic, and its tests check the Lean-proved laws on finite cases: identity and associativity of composition, functoriality of prediction, consistency of Bayesian inversion with the joint distribution, the bound of variational free energy below by surprisal, and the decomposition of expected free energy into risk and ambiguity under full support. These are instance checks of statements whose proofs are in Lean. They test that the Python mirror computes what the Lean definitions say, on the cases tried.

## Ontology bindings {#sec:ontology}

Lean's conformance predicate also fixes the ontology term bound to each tensor. The bridge reports, for each GNN file, which of those bindings the file carries. For the POMDP agent the report is: {{ACTINF_POMDP_AGENT_ONTOLOGY_REPORT}}. A file can therefore be a model of the stochastic theory in every tensor that the theory constrains and still fall outside the domain of the Lean denotation, because its preference tensor is annotated on a different scale. The preference tensor is the one tensor that [@def:theories] leaves unconstrained, for the same reason: GNN files use it for log preferences, and the Lean structure takes it to be a law.

# The Lean library {#sec:lean}

The repository carries a Lean library that proves statements made above, each in the scope listed beside it. It uses the toolchain `{{LEAN_TOOLCHAIN}}` and Mathlib at revision `{{LEAN_MATHLIB_REVISION}}`, the same pins as FEP_Formal, and depends on Mathlib and, for the two bridge files, on FEP_Formal's Lean package at the pinned revision [@mathlib2020; @friedman2026fepformal]. It has {{LEAN_FILES}} source files and {{LEAN_LINES}} lines, contains no placeholder and declares no axiom, and an audit of {{LEAN_DECLARATIONS_AUDITED}} declarations reports no dependency beyond the three standard axioms of Lean's logic. A build receipt records the digest of every source file, and the Python test suite fails if a file changes without a new receipt, if a mapped declaration is renamed, or if a placeholder appears.

Table [-@tbl:lean] maps each statement to its Lean declaration and gives the scope in which it is proved. Where the scope is narrower than the statement in the text, the text's proof and the instance checks carry the rest.

| Statement | Lean declaration | Scope proved |
|:------------|:----------------------------|:------------------------------------------------------|
{{LEAN_STATEMENT_ROWS}}

: Statements of this paper proved in the repository's Lean library. {#tbl:lean}

The grid arithmetic is defined twice, once in Python and once in Lean. A test reads the Lean definition from its source and compares both operation tables with the Python arithmetic entry by entry, so the Lean counterexample is about the arithmetic the enumerations use.
