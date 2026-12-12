# Scoped Extensions: Hierarchical and Continuous Models

This document records the scoped mathematical definitions and validation plans for two
model families present in the pinned GNN corpus outside the discrete single-level
theories. The tractable algebraic
slices are now implemented and `instance-checked` in `src/categorical_gnn/hierarchical.py`
and `src/categorical_gnn/continuous.py` (with tests in `tests/test_hierarchical.py` and
`tests/test_continuous.py`); neither is yet `lean-checked`, and the out-of-scope
boundaries (block/reset/timescale filtering, affine belief-to-preference maps, Gaussian
densities, and continuous-time semigroups) remain explicit.

## 1. Hierarchical GNN models

### 1.1 Corpus boundary

Two files in the pinned GNN corpus (`hierarchical/hierarchical_pomdp.md` and
`hierarchical/temporal_hierarchy.md`) declare per-level tensors (such as `A_level1`,
`A_level2`, `B_level1`, `B_level2`, `D_level1`, `D_level2`) whose upper-level states or
outcomes parameterize lower-level priors or transitions across distinct time scales.
`factorized.py` currently refuses both files because their `Connections` couple tensors
across levels rather than within a flat family of state factors.

### 1.2 Candidate categorical-logic presentation

A two-level hierarchical model can be presented as a **pushout of level theories along a
shared coupling sort** (using the existing `morphisms.pushout` construction, whose
set-model and homomorphism amalgamation theorems are already Lean-checked in
`ManySorted.lean`):

1. **Level theories.** Each level $k \in \{1, \dots, L\}$ carries its own discrete
   generative signature $\Sigma_k$ with state sort $S_k$, outcome sort $O_k$, optional
   control sort $U_k$, and tensor operations $A_k, B_k, D_k$ over the shared arithmetic
   signature $\Sigma_R$.
2. **Coupling sort and conditioned prior kernel.** Rather than a vector prior
   $D_k : S_k \to R$, a coupled lower level $k$ receives a **conditioned prior kernel**
   $D_k : S_k \times Z_k \to R$ where the coupling sort $Z_k$ is identified in the pushout
   with either the upper-level state sort $S_{k+1}$ or the upper-level outcome sort
   $O_{k+1}$. Formally, $D_k$ has the exact signature shape of a likelihood or passive
   transition kernel (stochastic along axis 0 for each conditioning value $z : Z_k$).
3. **Stochastic theory.** The level-wise stochastic sequents remain unchanged for $A_k$
   and $B_k$, while the lower-level prior law becomes a conditioned column-sum sequent:
   $$\forall z : Z_k.\; \mathrm{nonneg}(D_k(s, z)) \;\land\; \mathrm{unit}\!\left(\sum_{s \in S_k} D_k(s, z)\right).$$
4. **Evaluation translation across levels.** Composing the upper-level prior $D_{k+1}$
   with the conditioned prior $D_k$ yields a defined marginal prior term on $S_k$,
   $$\bar{D}_k(s) := \sum_{z \in Z_k} D_k(s, z) \cdot D_{k+1}(z),$$
   which is a polynomial term of the pushout theory; prediction on $O_k$ is therefore
   again a total term-defined interpretation over any finite commutative semiring.
5. **Temporal hierarchy scope.** Slow/fast time-scale separation (where level $k+1$
   transitions once per $T_k$ steps of level $k$) requires an explicit rollout horizon
   index $t \in \{0, \dots, T_k - 1\}$ on the fast level; this stays finite once $T_k$ is
   fixed, and is out of scope for unbounded $T_k$.

### 1.3 Validation plan (before implementation)

1. Tabulate the exact declared variables, dimensions, and `Connections` edges of
   `hierarchical/hierarchical_pomdp.md` and `hierarchical/temporal_hierarchy.md` at the
   pinned GNN revision.
2. Confirm whether the upper-to-lower link in each file maps $O_{k+1} \to D_k$,
   $S_{k+1} \to D_k$, or $S_{k+1} \to B_k$.
3. Prototype a two-level pushout presentation on a $2 \times 2$ toy hierarchy over
   $\mathbb{Z}/2$ and $\mathbb{Z}/3$, checking amalgamation, column-sum lawfulness, and
   exact agreement of the composed evaluation reduct with matrix multiplication.
4. State and prove the conditioned-prior evaluation theorem in Lean before promoting any
   hierarchical claim in `docs/claims.md`.

---

## 2. Continuous linear-Gaussian GNN models

### 2.1 Corpus boundary

Nine files in the pinned GNN corpus (`continuous/*.md`: navigation, damped oscillator,
LGSSM variants, independent and joint Gaussian agents, predictive coding, and stochastic
dynamics; the joint Gaussian agents file is new in GNN 6.0.0) specify continuous-state
linear-Gaussian models using finite parameter matrices and vectors (`F`, `H`, `Q`, `R`,
`prior_mean`, `prior_cov`). `gnn_io.load` now reports these parameter names in
`dropped_tensors` (marking mixed files such as `hybrid_discrete_continuous.md` as
`partial`) rather than silently discarding them, while keeping them outside the discrete
stochastic theories.

### 2.2 Candidate parameter-level presentation (no density integration)

Full continuous probability densities require measure theory and integration, which lie
outside coherent logic over finite carriers. However, the **parameter-level** structure
of a finite-dimensional linear-Gaussian state-space model (LGSSM) is purely algebraic:

1. **Architecture theory over an ordered field.** Fix finite index sorts $S$ (state
   dimension $n$) and $O$ (observation dimension $m$) together with an arithmetic sort
   $R$ carrying the signature of an ordered field (or real closed field). The parameter
   tensors are matrix/vector operations:
   - state transition $F : S \times S \to R$,
   - observation matrix $H : O \times S \to R$,
   - process covariance $Q : S \times S \to R$,
   - observation covariance $R_{\mathrm{obs}} : O \times O \to R$,
   - prior mean $\mu_0 : S \to R$ and prior covariance $\Sigma_0 : S \times S \to R$.
2. **Constraint theory (symmetry and positive semidefiniteness).**
   - Symmetry of $Q, R_{\mathrm{obs}}, \Sigma_0$ is purely equational:
     $\forall i, j.\; \Sigma(i, j) = \Sigma(j, i)$.
   - Positive semidefiniteness over a real closed field can be stated as an existential
     coherent sequent (Cholesky / Gram factorization):
     $$\top \vdash \exists L : S \times S \to R.\; \forall i, j.\; \Sigma(i, j) = \sum_{k \in S} L(i, k)\cdot L(j, k),$$
     or equivalently for fixed small $n$ via nonnegativity of all principal minors
     (polynomial inequalities in $\mathrm{nonneg}$).
3. **Prediction as a polynomial translation.** One-step predicted mean and covariance
   $$\mu_y = H \mu_0, \qquad \Sigma_y = H \Sigma_0 H^\top + R_{\mathrm{obs}}$$
   are finite polynomial terms in the parameter entries, defining a total interpretation
   analogous to `evalTr` without integrals or exponentials.
4. **Kalman inversion as a cleared-determinant relation.** The Kalman gain
   $K = \Sigma_0 H^\top \Sigma_y^{-1}$ uses matrix inversion, which is partial
   (defined iff $\det(\Sigma_y)$ is invertible). Clearing the inverse gives the coherent
   relation
   $$\mathrm{gain}(s, o, g) \iff \sum_{o' \in O} g(s, o') \cdot \Sigma_y(o', o) = (\Sigma_0 H^\top)(s, o),$$
   a direct multi-dimensional analog of the cleared-evidence relation `r * e = A(o,s) * D(s)`
   in `inversion.py`, well-defined exactly when $\Sigma_y$ is invertible (guaranteed when
   $R_{\mathrm{obs}}$ is positive definite).
5. **Explicit boundary.** Connecting parameter tuples $(\mu, \Sigma)$ to Gaussian
   probability measures on $\mathbb{R}^n$ and proving that Kalman updates equal Bayes'
   rule on densities stays outside coherent logic and would live in Mathlib measure theory.

### 2.3 Validation plan (before implementation)

1. Audit the exact matrix names, dimensions, and parameterization formats across the
   eight `continuous/*.md` files in the GNN 5.1.0 corpus (nine at the pinned 6.0.0).
2. Implement a small rational-matrix prototype ($n, m \in \{1, 2\}$) checking symmetry,
   Sylvester principal-minor PSD sequents, polynomial prediction translation, and
   cleared-determinant Kalman gain uniqueness vs. singular $\Sigma_y$ failure.
3. Verify exact rational agreement with `numpy`/`scipy` reference Kalman updates on a
   rational-parameter LGSSM fixture before adding any continuous claim to `docs/claims.md`.
