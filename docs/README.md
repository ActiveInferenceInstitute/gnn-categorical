# Documentation

Start with the [Markov chain counterexample](../README.md#read-a-counterexample).
Trace the differing arithmetic verdicts back to [the authored tensors](../models/markov_chain.md).
For questions about proof scope, use the [formal claim checks](../AGENTS.md#trace-a-formal-claim)
to distinguish declaration lookup, receipt verification and a new Lean build.

1. **Model input (`models/`, `gnn_io`, `factorized`).** Read [../models/README.md](../models/README.md) and [../models/factorized/README.md](../models/factorized/README.md) for the GNN corpus, axis conventions and file-specific licenses.
2. **Architecture, theories and results (`analysis`, `chase`, `ledger`).** Read [architecture.md](architecture.md) for the module layers, bounded chase scope, design decisions and build data flow.
3. **Mathematical claims.** Read [claims.md](claims.md) for the six claim statuses (`cited`, `instance-checked`, `lean-checked`, `lean-checked-upstream`, `proposition`, `analogy`) and the register of every statement.
4. **Formal audit.** Read [fep_formal_bridge.md](fep_formal_bridge.md) and [../lean/README.md](../lean/README.md) for the upstream FEP_Formal crosswalk, this repository's Lean 4 library and the build receipt.
5. **Distribution and qualification.** Read [distribution.md](distribution.md) for wheel vs. checkout support, exact-revision installation outside `uv`, hosted CI, fast-gate vs. fresh Lean build evidence and local attestations.

| File | Contents |
|:--|:--|
| [visual-abstracts.md](visual-abstracts.md) | read, regenerate and verify the cover and graphical abstracts |
| [architecture.md](architecture.md) | module layers, design decisions, bounded chase scope and the data flow of a build |
| [claims.md](claims.md) | the six claim statuses and the register of every statement with its status |
| [routed-composition.md](routed-composition.md) | qualify an ordered chain of labeled likelihoods and reproduce the manuscript result |
| [free-energy-order.md](free-energy-order.md) | reproduce the finite free-energy ordering example and identify its scope |
| [distribution.md](distribution.md) | wheel/sdist boundaries, outside-checkout installation, hosted and local Linux gate and attestation |
| [fep_formal_bridge.md](fep_formal_bridge.md) | what the crosswalk to FEP_Formal checks and how to update the pin |
| [scope_extensions.md](scope_extensions.md) | scoped mathematical definitions and validation plans for hierarchical and continuous linear-Gaussian models |
| [manuscript/](manuscript/) | the manuscript sources: numbered sections, bibliography and render configuration |

## Which claim survives a change of representation?

Follow a generative model through the
[theory construction](manuscript/03_generative.md) and identify the objects retained by
its reduct. Compare that statement with the
[formal bridge](manuscript/06_fep_formal.md) and identify the assumptions of the
corresponding theorem. A finite model example establishes only the tested instance.
