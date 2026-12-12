# Free energy as an order on fibers

We examine whether the source paper's unaddressed two-cell question — natural isomorphisms may be
the wrong two-cells for realizing learning as a Kan extension, and a generative model's
fibers carry a natural order by free energy that the paper does not address — can be
answered by letting free energy enter as structure on the category of models, rather
than as a term of the signature (`docs/claims.md` already records why it cannot be the
latter: a logarithm leaves a finite arithmetic and leaves the rationals).

This note records the status of the three approaches. Direction 3 is now
part of the committed Lean library (`lean/CategoricalGnn/VariationalBridge.lean`) and the
register in `docs/claims.md`; direction 1 is instance-checked on the repository models;
direction 2 is scoped structurally with open-ended homomorphism search left as future work.

## Direction 1: evidence order as a logarithm-free surrogate

**Status: instance-checked (bounded), and scoped more narrowly than the fiber order.**

The evidence of an outcome, `e(M) = Σ_s A(o, s) · D(s)`, is already a term of this
project's signature (`inversion.evidence`); surprisal is `-log(e(M))`. Because `-log`
is a strictly decreasing bijection on the positive reals, for any two models with
positive evidence at the same outcome,

```
e(M) ≥ e(M') ↔ -log(e(M)) ≤ -log(e(M'))
```

so ordering a fiber by evidence (descending) and ordering it by surprisal (ascending)
are the same preorder, exactly, not approximately — this is an elementary fact about
monotone functions, not something that needs a model-by-model check, but it was
instance-checked anyway, on every outcome of the repository's four stochastic models
(`markov_chain`, `hmm_baseline`, `simple_mdp`, `static_perception`), computing both
orders from the same `A`/`D` tensors via `markov.py`'s `FiniteKernel.predictive` and
confirming they agree. All four agreed exactly.

**What of "learning" survives.** This gives exactly the surprisal term of expected and
variational free energy, at one outcome, with no policy, preference or recognition
model involved. It is a logarithm-free total order on a fiber by *maximum-likelihood
fit to one observation*, not the fiber order by free energy, which
also has a pragmatic-cost term (needing preferences) and, in the variational form, a
recognition-model term. "Learning" as "selecting the model in the fiber most consistent
with the data" survives, by this order, with no variational apparatus; "learning" as
risk-minimization or free-energy-minimization under a policy does not reduce to it.

## Direction 2: lax two-cells

**Status: scoped structurally; the open-ended search for a free-energy-decreasing
homomorphism is future work, not executed here.**

*Over a hard-coded arithmetic* (the carrier, its `nonneg` and `unit` predicates, and the
numeric values themselves fixed, as `HardCoding`/`fixHard` fix them), this project's own
categoricity theorems close off this direction: `model_archHard_iff`,
`model_fixHard_iff` and `fixHard_categorical` (and their factorized counterparts) give
that a model of the fixed theory is unique up to isomorphism, so the only homomorphism
between two models of the *same* fixed theory is an isomorphism (indeed, up to the
unique model, the identity). There is no room here for a non-invertible two-cell at all:
categoricity forecloses the question before a free-energy comparison is needed.

*Over a free arithmetic sort* (the architecture theory or stochastic theory, with the
carrier, `nonneg` and `unit` left as a sort and its structure, not fixed to values), the
models form a genuine category and non-isomorphism homomorphisms are possible in
principle: a many-sorted-algebra homomorphism between `Payload`s is a family of maps on
each sort (states, outcomes, controls) that commutes with the theory's operations and
preserves its relations, so the natural candidate for a non-invertible one is a
coarse-graining map that merges states or outcomes. Whether such a map can preserve the
law sequents (`IsLaw`/`IsKernel`'s `sum_eq_one`) is not obvious — merging states in the
domain generally requires summing masses in a way the signature does not provide for on
its own — and is not established either way here. Whether any resulting signature
admits a homomorphism that provably decreases free energy is exactly the open-ended
search left for future work.

## Direction 3: a recognition model as a second translation

**Status: lean-checked (`lean/CategoricalGnn/VariationalBridge.lean`)**, once "free
energy" is read as the KL-plus-surprisal quantity `markov.py`'s own
`variational_free_energy` already uses, rather than reconstructed through FEP_Formal's
full `GenerativeModel` (policies, transitions, preferences).

`lean/CategoricalGnn/VariationalBridge.lean` (audited in `lean/Audit.lean` with only the
three standard axioms `[propext, Classical.choice, Quot.sound]`, and listed in
`src/categorical_gnn/data/lean_statements.yaml`) states, for a rational law `D` and
rational column-stochastic likelihood `A` with the evidence at an outcome `o` not zero,
and a rational recognition law `Q`:

- `recognitionFreeEnergy hD hA h hQ : ℝ` — `finiteKL(Q, FEP.FiniteKernel.posterior D A o) +
  (-log(predictive D A o))`, i.e., `markov.py`'s `variational_free_energy`, with `Q`, `D`
  and `A` cast to the reals, built directly from FEP_Formal's `finiteKL`
  (`finite_information.lean`), independently of its `GenerativeModel` wrapper.
- `surprisal_le_recognitionFreeEnergy` — the surprisal term lower-bounds it, for every
  `Q`, from `finiteKL`'s non-negativity.
- `recognitionFreeEnergy_eq_surprisal_iff` — it attains that bound exactly when, for
  every state `s`, `(Q s : ℝ)` equals the posterior relation's unique value at `s`
  (`A o s * D s / Σ_t A o t * D t`, `Inversion.lean`'s `posterior_div`), via
  `InversionBridge.lean`'s `posterior_div_cast_eq_finiteKernel_posterior`.

So, at the rational, positive-evidence overlap this project already states for the
posterior relation, minimizing this free energy over rational recognition
laws is *exactly* satisfying the posterior relation — "free energy is minimized" and "Q
satisfies the posterior relation" are the same coherent statement, not merely related
ones. This checks out against FEP_Formal's own statement that variational free energy
bounds surprisal with equality at the posterior
(`active_inference.lean`'s `outcomeSurprisal_le_variationalFreeEnergy` and
`variationalFreeEnergy_eq_surprisal_iff`, over its full `GenerativeModel`): the proof
here is the same Gibbs-inequality argument (`finiteKL_nonneg`, `finiteKL_eq_zero_iff`)
specialized to the law/kernel level this project's crosswalk already bridges, rather
than a restatement of FEP_Formal's own theorem.

This reading of "free energy" does not carry a policy or preferences; extending to
expected free energy over policies and preferences or pursuing direction 2's
coarse-graining homomorphisms remains future work.
