# Software and reproducibility {#sec:reproducibility}

The package `categorical_gnn` is a standalone Python distribution. It parses GNN files with the Generalized Notation Notation package at revision `{{GNN_REVISION}}` and reads Lean sources from FEP_Formal {{FEP_FORMAL_VERSION}} at revision `{{FEP_FORMAL_REVISION}}`. Both are pinned by commit in the lock file. This manuscript is rendered by the docxology template pipeline at a pinned revision [@friedman2026template].

| Module | Contents |
|:-----------------------------|:-------------------------------------------------|
| `logic` | signatures, coherent formulas, sequents, theories, fragment classification |
| `structures` | set-valued structures, validity, homomorphisms, exhaustive enumeration |
| `category`, `schema` | presented categories, instances, natural transformations, schema theories |
| `hardcode` | the hard-coding presentation of [@prop:hardcode] |
| `morphisms` | interpretations, reducts, pushouts and coequalizers of presentations |
| `arithmetic` | floating point, decimal rationals, grid and modular arithmetics |
| `generative` | the theories of [@def:theories] and the evaluation interpretation |
| `gnn_io`, `gnn_document`, `gnn_export`, `gnn_canonical` | reading GNN files, independent AST parsing and `WellFormed` mirroring, writing GNN files, and comparing with GNN's canonical reading |
| `tying`, `gnn_tying`, `pretty` | ties, fixes and structural hypotheses, their notation in GNN files, and printing of sequents and theories |
| `factorized`, `indexed`, `hierarchical`, `continuous` | multi-factor models, indexed transition families (`B_regime`, `B_t`), static two-level hierarchical pushouts, and exact rational linear-Gaussian algebra |
| `syntactic`, `cartesian`, `coherent`, `coherent_category`, `chase`, `inversion` | the term category of a schema theory; its objects given by equations, with products and equalizers; entailment between coherent formulas and the bounded coherent syntactic category; Bayesian inversion as a translation |
| `composition` | source-bound likelihood chains, ordered interface labels, and direct and staged exact predictions |
| `markov`, `fep_formal_bridge` | the exact mirror of the Lean kernel layer and the crosswalk |
| `lean_library` | the statement map for the Lean library and the checks on its record |
| `diagrams`, `figures`, `plots` | string diagrams, schema graphs and the figures of this paper |
| `analysis`, `findings`, `ledger`, `build`, `attestation` | the results ledger, combined findings, the manuscript variables and local qualification attestation |

: Modules of the package. {#tbl:modules}

The test suite has {{TEST_COUNT}} tests and uses no mocks: every test computes on real structures and on the repository's GNN files. It includes property-based tests of the satisfaction condition for interpretations and of the hard-coding, pushout and coequalizer statements on random small signatures.

Every number in this manuscript is a variable resolved from the ledger at build time. A scan gate fails the build if a numeral is typed into the prose. To regenerate the ledger, figures and manuscript from a clean checkout:

```sh
uv sync --locked
uv run --locked pytest
uv run --locked categorical-gnn check
uv run --locked categorical-gnn compose-likelihoods docs/examples/likelihood-chain.json
uv run --locked categorical-gnn check --slow
uv run --locked python scripts/build.py --output output/build
```

The composition command reproduces Section [-@sec:routedprediction]. Its result appears under `routed_composition` in the full ledger with both exact predictions, the output labels, the full manifest and model digests, and the upstream prediction theorem revision. The `directional_fisher` entry records the chosen prior direction, stage slopes, scores, information and losses.

The last command needs a prepared checkout of the template at the pinned revision, named by the environment variable `TEMPLATE_ROOT`. The repository README gives the commands to prepare it. The build writes the ledger, the manuscript variables, the figures, the PDF and HTML editions and a render report with the digest of every input. The `--slow` flag reruns and commits the package's opt-in slow tier of enumeration checks; the build refuses to proceed if the committed result is missing or stale against the `inversion` module's current source.

## Availability {#sec:availability}

The package, the models, the Lean library and the sources of this paper are in the [public repository](https://github.com/ActiveInferenceInstitute/gnn-categorical). Its tagged releases are archived on Zenodo [@friedman2026categorical]. The repository, including this text and its figures, is available under the Apache License. The notices file names the source and the license of the upstream example models. The public history of FEP_Formal was rewritten after this pin was set. The commit `f46e57790cb2` on its current main branch has the same Git tree as the pinned revision, so the source files are identical.

## Authorship and AI assistance {#sec:authorship}

Daniel Ari Friedman is the named author. AI tools, including Claude, assisted with numerical checks, literature search, figures and writing. This is a preprint. The computational checks do not constitute independent peer review.
