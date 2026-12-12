# Models with declared ties

GNN files authored in this repository. They are not copied from the GNN repository, and they are not part of the model list that the ledger and the manuscript's model counts use.

| File | Written by | Tensors | Sizes (outcomes, states, actions) |
|:--|:--|:--|:--|
| `tied_transition.md` | `categorical_gnn.findings.tied_document` | A B D | 2, 2, 2 |

Each file carries a `## Tying` section in the syntax of `categorical_gnn.gnn_tying`: one line per tie or fix of tensor entries. The section is an extension of this package. The pinned GNN package accepts a file that has it, keeps the text and gives it no meaning.

`tied_transition.md` is the output of the exporter for the tensors and declarations in `categorical_gnn.findings`. A test fails if the file and that output differ.
