import Lake
open Lake DSL

/-- Categorical GNN Lean sketches: small, fully checked statements behind the
    manuscript's hard-coding, evaluation and arithmetic claims. Toolchain and
    Mathlib pins match FEP_Formal, whose `FepSketches` package is required at the
    commit pinned in `pyproject.toml` so `Bridge.lean` can state results about
    `FEP.GnnDenotation.DiscreteConforms` directly. -/
package «CategoricalGnn»

require mathlib from git
  "https://github.com/leanprover-community/mathlib4.git" @ "v4.36.0"

require FepSketches from git
  "https://github.com/ActiveInferenceInstitute/fep_formal.git" @
    "df800b541483e3fc8d9d65564679a32cfa5e8279" / "lean"

@[default_target]
lean_lib «CategoricalGnn» where
  globs := #[.andSubmodules `CategoricalGnn]
