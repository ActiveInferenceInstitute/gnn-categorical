# categorical_gnn

| Module | Contents |
|:--|:--|
| `logic` | signatures, terms, coherent formulas, sequents, theories, fragments |
| `structures` | set-valued structures, validity, homomorphisms, enumeration of models |
| `category` | presented categories, instances, natural transformations |
| `schema` | the theory of a functorial schema and both directions of the correspondence |
| `hardcode` | the hard-coding presentation of a finite structure |
| `morphisms` | interpretations, evaluation reducts, pushouts and coequalizers of presentations |
| `arithmetic` | floating point, decimal rationals, grid and modular arithmetics |
| `generative` | shapes; architecture, stochastic and fixed theories; the evaluation interpretation |
| `gnn_io` | GNN files to tensors and connection schemas, in the single-factor and the factorized layout |
| `gnn_document` | independent GNN markdown AST parser, Lean renderer and Python mirror of `WellFormed` |
| `factorized` | binding the tensors of a factorized file to its variables; verdicts and predictions per modality; the joint payload against FEP_Formal's payload conditions |
| `gnn_export` | tensors and theories to GNN files and JSON documents |
| `gnn_canonical` | GNN's validation and canonical builder beside the stochastic theory |
| `tying` | ties, fixes, structural hypotheses, dimension and model counts |
| `gnn_tying` | tie and fix declarations in a GNN file's `Tying` section: reader, writer, normal form |
| `pretty` | text and LaTeX printing of terms, sequents and theories |
| `syntactic` | the term category of a schema theory, built from paths and equations, and its functors to finite sets |
| `cartesian` | contexts of several variables and objects given by equations, with term-defined morphisms, products and equalizers |
| `coherent` | coherent formulas of a schema theory: normal forms, entailment in all set-valued models, images, unions and functional relations |
| `coherent_category` | bounded coherent syntactic category: coherent objects, functional-formula morphisms, subobjects, images, finite unions, pullback stability, and coherent functor-model comparison |
| `chase` | bounded forward-saturation prover with congruence closure and independent `replay` verification |
| `inversion` | Bayesian inversion as a translation into a relation, decided over finite arithmetics and computed by division over the rationals |
| `markov` | exact finite laws, kernels and generative models mirroring FEP_Formal |
| `lean_library` | the statement map for `lean/` and the checks on its record |
| `attestation` | deterministic local qualification attestation binding Git commit/tree, gate, Lean receipt and corpus digests |
| `fep_formal_bridge` | the crosswalk to Lean declarations and its verification |
| `atlas` | opening figures and decoded RGB digests for the manuscript |
| `diagrams`, `figures`, `plots` | string diagrams, schema graphs and figures |
| `analysis`, `findings`, `ledger`, `build` | results ledger, combined findings, manuscript variables, bundle |
| `continuous` | exact rational parameter-level linear-Gaussian algebra, Sylvester PD checks, polynomial prediction and cleared-determinant Kalman gain |
| `hierarchical` | static two-level hierarchical pushout presentation and composed evaluation reducts |
| `indexed` | indexed 4-D transition families (`B_regime`, `B_t`), exogenous currying, and finite-horizon non-stationary rollouts |
| `cli` | the `categorical-gnn` command |
| `data/crosswalk.yaml` | the crosswalk table |
