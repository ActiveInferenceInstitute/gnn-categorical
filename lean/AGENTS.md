# Agent rules for `lean/`

- No `sorry`, `admit`, `axiom` declaration, `native_decide` or `sorryAx` in `CategoricalGnn/`.
  If a proof does not close, delete the declaration and record it as not done.
- Keep the toolchain (`lean-toolchain`) and the Mathlib tag and revision identical to
  `fep_formal/lean`. Depend on Mathlib and on FEP_Formal's `FepSketches` only, the latter
  at the commit pinned in `pyproject.toml`.
- Write only under `lean/`. Build products stay in `lean/.lake/` (git-ignored).
- Every definition and theorem has a docstring that says what it states, which manuscript
  statement or Python function it corresponds to, and its scope. Do not state more than is
  proved (single-sorted, one unary operation, equation-free, denominator two, and so on).
- In `ManySorted.lean` a recursive definition inside `namespace Translation` calls itself by
  its bare name; `ι.term` does not resolve there. Give `Term.var` and `Term.const` their
  signature through `tVar` and `tConst` in `Generative.lean`.
- Sums over an index set take a `Listing` and fold in its order. Do not fold along
  `Finset.univ.toList`, whose order is not specified.
- `archHard` codes the structure of `Payload.zero`; when applying
  `model_hardCodingTheoryOn_iff` to it, give the coded structure with `(M := …)`.
- After changes, run `lake build` (no errors; aim for no warnings), then
  `lake env lean Audit.lean > audit-output.txt`, and regenerate `build-receipt.json`. Long
  names make `#print axioms` wrap its list over several lines; read the output as a whole. Only `propext`,
  `Classical.choice` and `Quot.sound` may appear in the audit.
- The `Fintype G` instance in `Counterexample.lean` is written by hand because
  `deriving Fintype` did not elaborate on this toolchain.
- `CategoricalGnn/BoundExamples.lean` is written by the package. Do not edit it by hand: after a
  change to the binding or to the files in `models/factorized/`, run
  `uv run --locked categorical-gnn lean --write-examples`, then rebuild, audit and regenerate the
  receipt. A test compares the file with what the package writes.
