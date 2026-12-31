# Architecture

## Layers

```mermaid
flowchart TB
    logic[logic: signatures, formulae, sequents, theories]
    structures[structures: set-valued models, homomorphisms, enumeration]
    category[category: presentations, instances, natural transformations]
    schema[schema: Sch of a presented category]
    hardcode[hardcode: constants, closure, distinctness, tables]
    morphisms[morphisms: interpretations, reducts, pushout, coequalizer]
    arithmetic[arithmetic: float64, rationals, grid, modular]
    generative[generative: architecture, stochastic, fixed, evaluation]
    gnn_io[gnn_io and gnn_document: GNN file to tensors, AST and WellFormed]
    factorized[factorized: axes bound to variables]
    markov[markov: exact laws and kernels]
    fisher[fisher: directional scores and information loss]
    composition[composition: labeled likelihood chains]
    bridge[fep_formal_bridge: crosswalk to Lean]
    diagrams[diagrams and figures]
    atlas[atlas: opening illustrations and RGB digests]
    tying[tying, gnn_tying and pretty]
    extra[syntactic, cartesian, coherent, coherent_category, chase and inversion]
    export[gnn_export and gnn_canonical]
    lean[lean_library and attestation]
    analysis[analysis, findings, ledger, build, cli]

    logic --> structures --> hardcode
    logic --> morphisms
    structures --> morphisms
    category --> schema
    logic --> schema
    structures --> arithmetic
    hardcode --> generative
    morphisms --> generative
    arithmetic --> generative
    category --> gnn_io
    generative --> analysis
    gnn_io --> analysis
    gnn_io --> factorized --> analysis
    generative --> factorized
    markov --> bridge
    markov --> fisher --> composition --> analysis
    markov --> composition
    bridge --> composition
    gnn_io --> composition
    generative --> diagrams
    diagrams --> analysis
    diagrams --> atlas --> analysis
    bridge --> analysis
    generative --> tying --> analysis
    schema --> extra --> analysis
    generative --> extra
    gnn_io --> export --> analysis
    bridge --> lean --> analysis
```

The kernel is `logic`, `structures`, `category`, `schema`, `hardcode`, `morphisms`, `arithmetic` and `generative`. It depends only on the standard library. `gnn_io` and `gnn_canonical` import the GNN package (`gnn_canonical` does so inside functions), `analysis` imports `gnn.model_record.gnn_identity` lazily inside `pin_of`, and `fep_formal_bridge` is the only module that reads FEP_Formal.

## Design decisions

**Symbolic theories, concrete models, and a scoped bounded chase.** A `Theory` is a signature and a tuple of sequents. A `Structure` is a table of carriers, functions and predicates. Validity of a sequent is decided by enumerating its context. `chase.py` adds a scoped bounded forward-saturation prover with congruence closure and an independent `replay` verifier over finite theories (regressing against `coherent.entails` on schema theories and deriving the evaluation-translated law sequents on a 2x2 shape over `Z/2` and `Z/3`, while refuting `grid(2)`). Past caller-set bounds it reports "not found," never a refutation.

A query builds missing operation values for its conclusion on each branch, including
values needed by existential witnesses, and premise checks materialize the operation
values they need before firing. These values can enable further rules. Replay recreates
them before checking the recorded firings, rejects assignments with invalid keys, sorts
or dead elements, and `derive_sequent` compares reconstructed branches as well as truth.
Congruence closure keeps every colliding table value merged and stores a current
representative. The constructor search for an uninhabited witness sort is iterative and
deterministic. If the round or element limit leaves applications unresolved, `entails`
returns `None` and `derive_sequent` reports `bound-exhausted`. The lookup used by
`satisfies` never creates elements.

**Carriers may be intensional.** The IEEE doubles and the rationals are carriers with a membership test and no listing. A sequent can only quantify over a finite carrier, so a sequent with a variable of sort `R` over floating point raises instead of returning a wrong answer. The law sequents quantify over index sorts only.

**The order of a sum is part of the theory.** Floating point addition is not associative. Sums are left folds in index order (`generative.fold_add`), and the tests show a case where the fold order changes the result.

**`unit` is a predicate of the arithmetic.** Exact and tolerant normalization are two interpretations of one symbol, so one stochastic theory covers both.

**The declared axis order is kept.** `gnn_io.load` keeps a `B` literal as nested and records the `b_tensor_order` declaration from `ModelParameters`. `gnn_io.declared_reading` moves a declared literal into GNN's canonical `B[next, previous, action]` order (and treats an undeclared literal as canonical); `gnn_io.action_outer` gives the action-first reading. Analysis and ontology conformance read the declared order, and the stochastic theory decides which reading is a model; the loader does not guess.

**Hard coding of large arithmetics is counted, not written.** For floating point and the rationals the hard-coding axioms are not materialized. The architecture theory records this in `Theory.notes`. For grid and modular arithmetics every axiom is generated.

## Data flow of a build

1. `analysis.build_ledger()` loads each file in `models/`, builds the theories over each arithmetic, decides every sequent, takes evaluation reducts and runs the exhaustive instance checks.
2. `build.variables()` turns the ledger into manuscript variables and adds crosswalk counts, the Lean library's record, the combined findings (classification, GNN comparison, export, tying), the test count and quoted facts about the exemplar.
3. `build.check_manuscript()` refuses typed numerals, undefined variables and malformed placeholders.
4. `build.make_figures()` draws the figures.
5. `scripts/render_manuscript.py` hydrates the manuscript and calls the pinned template renderer.
6. `attestation.build_attestation()` (`categorical-gnn attest`) binds the Git commit and tree, working-tree status, environment and pins, gate outcome, Lean receipt verification (separate from any fresh `lake build` record), corpus and manuscript digests, and optional artifacts into a deterministic JSON record.


## Reading tensor axes across the package boundary

The reader uses GNN's public `gnn.extract.pomdp_extractor` interface to extract
the model, resolve declared transition axes, and obtain GNN's canonical view.
Factor-specific declarations take precedence over global declarations. Both
the factor binder and the comparison report use that same declaration. The
authored tensor stays available in its original order for exact arithmetic.

The comparison with a numerical backend intentionally exercises GNN's
`render.pomdp_contract` conversions, strict type-check tolerance, and
orientation diagnostic at the pinned revision. These observations are
reported separately from the exact rational prediction. The loader preserves
unrecognized factor declarations so that the binder identifies the affected
tensor when reporting an error.
