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

The kernel is `logic`, `structures`, `category`, `schema`, `hardcode`, `morphisms`, `arithmetic` and `generative`. It depends only on the standard library. `gnn_io` and `gnn_canonical` are the only modules that import the GNN package, and `fep_formal_bridge` is the only one that reads FEP_Formal.

## Design decisions

**Symbolic theories, concrete models, and a scoped bounded chase.** A `Theory` is a signature and a tuple of sequents. A `Structure` is a table of carriers, functions and predicates. Validity of a sequent is decided by enumerating its context. `chase.py` adds a scoped bounded forward-saturation prover with congruence closure and an independent `replay` verifier over finite theories (regressing against `coherent.entails` on schema theories and deriving the evaluation-translated law sequents on a 2x2 shape over `Z/2` and `Z/3`, while refuting `grid(2)`). Past caller-set bounds it reports "not found," never a refutation.

**Carriers may be intensional.** The IEEE doubles and the rationals are carriers with a membership test and no listing. A sequent can only quantify over a finite carrier, so a sequent with a variable of sort `R` over floating point raises instead of returning a wrong answer. The law sequents quantify over index sorts only.

**The order of a sum is part of the theory.** Floating point addition is not associative. Sums are left folds in index order (`generative.fold_add`), and the tests show a case where the fold order changes the result.

**`unit` is a predicate of the arithmetic.** Exact and tolerant normalization are two interpretations of one symbol, so one stochastic theory covers both.

**The declared axis order is kept.** `gnn_io.load` keeps a `B` literal in the order GNN declares, `B[next, previous, action]`. `gnn_io.action_outer` gives the other reading. The stochastic theory decides between them; the loader does not guess.

**Hard coding of large arithmetics is counted, not written.** For floating point and the rationals the hard-coding axioms are not materialized. The architecture theory records this in `Theory.notes`. For grid and modular arithmetics every axiom is generated.

## Data flow of a build

1. `analysis.build_ledger()` loads each file in `models/`, builds the theories over each arithmetic, decides every sequent, takes evaluation reducts and runs the exhaustive instance checks.
2. `build.variables()` turns the ledger into manuscript variables and adds crosswalk counts, the Lean library's record, the combined findings (classification, GNN comparison, export, tying), the test count and quoted facts about the exemplar.
3. `build.check_manuscript()` refuses typed numerals and undefined variables.
4. `build.make_figures()` draws the figures.
5. `scripts/render_manuscript.py` hydrates the manuscript and calls the pinned template renderer.
6. `attestation.build_attestation()` (`categorical-gnn attest`) binds the Git commit and tree, environment, gate outcome, Lean receipt verification (separate from any fresh `lake build` record) and corpus digests into a deterministic JSON record.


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
