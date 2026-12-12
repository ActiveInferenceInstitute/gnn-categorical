module

public import CategoricalGnn.Factorized
public import CategoricalGnn.EvaluationTranslation
public import CategoricalGnn.FactorizedHardCoded
public import Mathlib.Algebra.BigOperators.Ring.Finset
public import Mathlib.Data.Fintype.Pi

/-!
# The evaluation translation of a factorized model

For a model with a family of state factors and a family of modalities
(`Factorized.lean`), each modality `m` has its own evaluation translation, from the theory
of a law on the outcomes of `m` (`EvaluationTranslation.lean`) into the factorized
signature.  It is `eq:factorizedevaluation` of `docs/manuscript/05_gnn.md`.

* `evalTr`: the translation.  It is the identity on the arithmetic and sends `p(o)` to the
  sum, over a listing of the joint states, of `A m (o, s) · D f₁ (s f₁) · … · D fₖ (s fₖ)`.
  The product is nested from the left in the order of a listing of the factors, and the sum
  is folded from the left in the order of the listing of the joint states.  Both listings
  are parameters, so the row-major order of the manuscript is one choice of them.
* `reduct_p`: over every arithmetic the reduct of a tensor assignment interprets `p` as the
  predicted values `Payload.predict`, computed with those folds.
* `model_reduct_lawTheory_iff`: the reduct models the law sequents exactly when the
  predicted values are non-negative with a unit total.
* `model_reduct_lawTheory`, `model_evalTr_lawTheory`: over a commutative semiring in which
  `unit` holds exactly of `1`, zero is non-negative and non-negative elements are closed
  under sums and products, the reduct of every model of the stochastic theory is a model of
  the law sequents, and every such model satisfies their translations.
* `model_evalTr_lawTheory_of_model_stochHard`: the same on arbitrary carriers when the
  index sets, the families of factors and modalities, and the semiring are finite. Every
  model of the factorized stochastic theory with its hard coding satisfies, for each
  modality, the translated law sequents.

* `sum_restrict_mul_prod`, `predict_liftA_restrict`: for a likelihood given over some of
  the factors, the prediction of the layout, whose product runs over the priors of all
  factors, equals the semiring sum with the priors of those factors alone, when every
  prior sums to one.

Only the laws of the likelihood of `m` and of the priors are used.  Models are tensor
assignments over the stated arithmetic.  The hard-coding sequents of the theory of a law
and the action of the reduct on homomorphisms are not treated.
-/

@[expose] public section

namespace CategoricalGnn.ManySorted.Factorized

open CategoricalGnn.ManySorted
open CategoricalGnn.ManySorted.Generative (Arithmetic Listing Two Three GPred LSort LOp lawSig
  lsig lCarrier lConst lAdd lZero lSum lP nonnegP unitP lawTheory semiringArith
  semiringArith_total)

variable {F M : Type} {S : F → Type} {O : M → Type} {U : F → Type}

/-! ## The translation -/

/-- The translation of sorts for the modality `m`: outcomes to its outcomes, values to
values. -/
def mSort (m : M) : LSort → FSort F M
  | .outcome => .outcome m
  | .value => .value

/-- An outcome or a value of the theory of a law, as an element of the factorized carrier. -/
def mEmb (S : F → Type) (O : M → Type) (U : F → Type) (R : Type) (m : M) :
    (s : LSort) → lCarrier (O m) R s → fCarrier S O U R (mSort (F := F) m s)
  | .outcome, a => a
  | .value, a => a

section Translation

variable (R : Type) (lF : Listing F) (lJ : Listing ((f : F) → S f))

/-- The summand of the prediction at one joint state: `A m (o, s)` multiplied, from the
left and in the order of the listing of the factors, by the prior of each factor at its
state. -/
def evalSummand {V : Type} {σ : V → FSort F M} (m : M)
    (o : Term (sig S O U R) σ (.outcome m)) (s : (f : F) → S f) : Term (sig S O U R) σ .value :=
  lF.list.foldl (fun t f => tMul t (tD f (tConst (.state f) (s f))))
    (tA m o fun f => tConst (.state f) (s f))

/-- The term of `eq:factorizedevaluation`: the sum of the summands over the joint states. -/
def evalTerm {V : Type} {σ : V → FSort F M} (m : M) (o : Term (sig S O U R) σ (.outcome m)) :
    Term (sig S O U R) σ .value :=
  tSum (lJ.list.map fun s => evalSummand R lF m o s)

/-- The evaluation translation of the modality `m`. -/
def evalTr (m : M) : Translation (lsig (O m) R) (sig S O U R) where
  sort := mSort m
  op f := match f with
    | .inl .add => tAdd (tVar _ Two.fst) (tVar _ Two.snd)
    | .inl .mul => tMul (tVar _ Two.fst) (tVar _ Two.snd)
    | .inl .zero => tZero
    | .inl .one => tOne
    | .inl .p => evalTerm R lF lJ m (tVar _ ())
    | .inr ⟨s, a⟩ => tConst (mSort m s) (mEmb S O U R m s a)
  pred p := match p with
    | .nonneg => fNonneg (tVar _ ())
    | .unit => fUnit (tVar _ ())

end Translation

/-! ## The reduct -/

section Reduct

variable {𝔸 : Arithmetic} (lF : Listing F) (lJ : Listing ((f : F) → S f))
  (θ : Payload S O U 𝔸)

/-- The weight of one joint state in the prediction of an outcome. -/
def Payload.weight (m : M) (o : O m) (s : (f : F) → S f) : 𝔸.R :=
  lF.list.foldl (fun r f => 𝔸.mul r (θ.D f (s f))) (θ.A m o s)

/-- The predicted value of an outcome of the modality `m`. -/
def Payload.predict (m : M) (o : O m) : 𝔸.R :=
  𝔸.total lJ fun s => θ.weight lF m o s

theorem eval_foldl_tMul {V : Type} {σ : V → FSort F M} (ρ : Val θ.toStructure σ)
    (s : (f : F) → S f) (l : List F) :
    ∀ t : Term (sig S O U 𝔸.R) σ .value,
      (l.foldl (fun t f => tMul t (tD f (tConst (.state f) (s f)))) t).eval θ.toStructure ρ =
        l.foldl (fun r f => 𝔸.mul r (θ.D f (s f))) (t.eval θ.toStructure ρ) := by
  induction l with
  | nil => intro t; rfl
  | cons f l ih => intro t; exact ih _

/-- `prop:evaluation`, first statement, for a factorized model: over every arithmetic the
reduct along the evaluation translation of `m` interprets `p` as the predicted values. -/
theorem reduct_p (m : M) (x : Unit → O m) :
    ((evalTr 𝔸.R lF lJ m).reduct θ.toStructure).fn (.inl LOp.p) x =
      θ.predict lF lJ m (x ()) :=
  (eval_tSum θ (σ := fun _ : Unit => FSort.outcome (F := F) m) x _).trans
    (congrArg 𝔸.sum (List.map_map.trans (List.map_congr_left fun s _ =>
      eval_foldl_tMul θ (σ := fun _ : Unit => FSort.outcome (F := F) m) x s lF.list _)))

variable (m : M)

theorem eval_foldl_lAdd {V : Type} {σ : V → LSort}
    (ρ : Val ((evalTr 𝔸.R lF lJ m).reduct θ.toStructure) σ)
    (l : List (Term (lsig (O m) 𝔸.R) σ .value)) :
    ∀ t : Term (lsig (O m) 𝔸.R) σ .value,
      (l.foldl lAdd t).eval ((evalTr 𝔸.R lF lJ m).reduct θ.toStructure) ρ =
        (l.map fun u => u.eval ((evalTr 𝔸.R lF lJ m).reduct θ.toStructure) ρ).foldl 𝔸.add
          (t.eval ((evalTr 𝔸.R lF lJ m).reduct θ.toStructure) ρ) := by
  induction l with
  | nil => intro t; rfl
  | cons u l ih => intro t; exact ih (lAdd t u)

theorem eval_lSum {V : Type} {σ : V → LSort}
    (ρ : Val ((evalTr 𝔸.R lF lJ m).reduct θ.toStructure) σ)
    (l : List (Term (lsig (O m) 𝔸.R) σ .value)) :
    (lSum l).eval ((evalTr 𝔸.R lF lJ m).reduct θ.toStructure) ρ =
      𝔸.sum (l.map fun u => u.eval ((evalTr 𝔸.R lF lJ m).reduct θ.toStructure) ρ) := by
  cases l with
  | nil => rfl
  | cons t l => exact eval_foldl_lAdd lF lJ θ m ρ l t

theorem satisfied_nonnegP :
    (nonnegP (O m) 𝔸.R).Satisfied ((evalTr 𝔸.R lF lJ m).reduct θ.toStructure) ↔
      ∀ o, 𝔸.nonneg (θ.predict lF lJ m o) := by
  have key : ∀ x : Unit → O m,
      (nonnegP (O m) 𝔸.R).concl.Realize ((evalTr 𝔸.R lF lJ m).reduct θ.toStructure) x ↔
        𝔸.nonneg (θ.predict lF lJ m (x ())) := fun x =>
    Iff.of_eq (congrArg 𝔸.nonneg (reduct_p lF lJ θ m x))
  exact ⟨fun h o => (key fun _ => o).1 (h (fun _ => o) trivial), fun h ρ _ => (key ρ).2 (h (ρ ()))⟩

theorem satisfied_unitP (lO : Listing (O m)) :
    (unitP (O m) 𝔸.R lO).Satisfied ((evalTr 𝔸.R lF lJ m).reduct θ.toStructure) ↔
      𝔸.unit (𝔸.total lO (θ.predict lF lJ m)) := by
  have key : ∀ ρ : Val ((evalTr 𝔸.R lF lJ m).reduct θ.toStructure)
        (Empty.elim : Empty → LSort),
      (unitP (O m) 𝔸.R lO).concl.Realize ((evalTr 𝔸.R lF lJ m).reduct θ.toStructure) ρ ↔
        𝔸.unit (𝔸.total lO (θ.predict lF lJ m)) := fun ρ => by
    show 𝔸.unit ((lSum _).eval ((evalTr 𝔸.R lF lJ m).reduct θ.toStructure) ρ) ↔ _
    refine Iff.of_eq (congrArg 𝔸.unit ((eval_lSum lF lJ θ m ρ _).trans (congrArg 𝔸.sum ?_)))
    exact List.map_map.trans (List.map_congr_left fun o _ => reduct_p lF lJ θ m fun _ => o)
  exact ⟨fun h => (key fun e => e.elim).1 (h _ trivial), fun h ρ _ => (key ρ).2 h⟩

/-- Over every arithmetic, the evaluation reduct of a factorized tensor assignment through
the modality `m` is a model of the law sequents exactly when the predicted values are
non-negative with a unit total. -/
theorem model_reduct_lawTheory_iff (lO : Listing (O m)) :
    Model ((evalTr 𝔸.R lF lJ m).reduct θ.toStructure) (lawTheory (O m) 𝔸.R lO) ↔
      (∀ o, 𝔸.nonneg (θ.predict lF lJ m o)) ∧ 𝔸.unit (𝔸.total lO (θ.predict lF lJ m)) := by
  unfold lawTheory
  rw [model_insert_iff, model_singleton_iff, satisfied_nonnegP, satisfied_unitP]

end Reduct

/-! ## Commutative semirings -/

section Semiring

variable {R : Type} [CommSemiring R] {nonneg : R → Prop}

/-- The product of a family over a listed index set is the finite product. -/
theorem listing_prod_map {I : Type} [Fintype I] (l : Listing I) (g : I → R) :
    (l.list.map g).prod = ∏ i, g i := by
  have h : (⟨l.list, Multiset.coe_nodup.2 l.nodup⟩ : Finset I) = Finset.univ :=
    Finset.eq_univ_of_forall fun i => l.complete i
  rw [← h]
  exact (Multiset.prod_coe _).symm

theorem foldl_mul_eq {I : Type} (g : I → R) (l : List I) :
    ∀ a : R, l.foldl (fun r i => r * g i) a = a * (l.map g).prod := by
  induction l with
  | nil => intro a; simp
  | cons i l ih => intro a; simp [ih, mul_assoc]

theorem nonneg_foldl_mul (hmul : ∀ a b, nonneg a → nonneg b → nonneg (a * b)) {I : Type}
    (g : I → R) (hg : ∀ i, nonneg (g i)) (l : List I) :
    ∀ a : R, nonneg a → nonneg (l.foldl (fun r i => r * g i) a) := by
  induction l with
  | nil => intro a ha; exact ha
  | cons i l ih => intro a ha; exact ih _ (hmul _ _ ha (hg i))

variable [Fintype F] [DecidableEq F] [∀ f, Fintype (S f)] [∀ m, Fintype (O m)]
  (lF : Listing F) (lJ : Listing ((f : F) → S f)) (lS : (f : F) → Listing (S f))
  (lO : (m : M) → Listing (O m)) (lU : (f : F) → Listing (U f)) (hab : F → Prop)

omit [DecidableEq F] [∀ f, Fintype (S f)] [∀ m, Fintype (O m)] in
/-- Over a commutative semiring the weight of a joint state is the likelihood entry times
the product of the priors. -/
theorem weight_eq (θ : Payload S O U (semiringArith R nonneg)) (m : M) (o : O m)
    (s : (f : F) → S f) : θ.weight lF m o s = θ.A m o s * ∏ f, θ.D f (s f) :=
  (foldl_mul_eq (fun f => θ.D f (s f)) lF.list (θ.A m o s)).trans
    (congrArg (θ.A m o s * ·) (listing_prod_map lF fun f => θ.D f (s f)))

/-- `prop:evaluation`, second statement, for a factorized model over the stated arithmetic:
over a commutative semiring in which `unit` holds exactly of `1`, zero is non-negative, and
sums and products of non-negative elements are non-negative, the evaluation reduct through
each modality of a model of the stochastic theory is a model of the law sequents. -/
theorem model_reduct_lawTheory (h0 : nonneg 0)
    (hadd : ∀ a b, nonneg a → nonneg b → nonneg (a + b))
    (hmul : ∀ a b, nonneg a → nonneg b → nonneg (a * b))
    (θ : Payload S O U (semiringArith R nonneg)) (hθ : θ.IsStochastic lS lO lU hab) (m : M) :
    Model ((evalTr R lF lJ m).reduct θ.toStructure) (lawTheory (O m) R (lO m)) := by
  have hp : ∀ o, θ.predict lF lJ m o = ∑ s, θ.weight lF m o s :=
    fun o => semiringArith_total lJ _
  refine (model_reduct_lawTheory_iff lF lJ θ m (lO m)).2 ⟨fun o => ?_, ?_⟩
  · show nonneg (θ.predict lF lJ m o)
    rw [hp]
    exact Finset.sum_induction _ nonneg hadd h0 fun s _ =>
      nonneg_foldl_mul hmul (fun f => θ.D f (s f)) (fun f => hθ.nonnegD f (s f)) lF.list _
        (hθ.nonnegA m o s)
  · show (semiringArith R nonneg).total (lO m) (θ.predict lF lJ m) = 1
    have hA : ∀ s, ∑ o, θ.A m o s = 1 :=
      fun s => (semiringArith_total (lO m) _).symm.trans (hθ.unitA m s)
    have hD : ∀ f, ∑ x, θ.D f x = 1 :=
      fun f => (semiringArith_total (lS f) _).symm.trans (hθ.unitD f)
    rw [semiringArith_total]
    simp_rw [hp, weight_eq]
    rw [Finset.sum_comm]
    simp_rw [← Finset.sum_mul, hA, one_mul]
    have hprod := Finset.prod_univ_sum (fun (_ : F) => Finset.univ) fun f (x : S f) => θ.D f x
    rw [Fintype.piFinset_univ] at hprod
    rw [← hprod]
    exact Finset.prod_eq_one fun f _ => hD f

/-- The same statement about translated sequents: under the same hypotheses every model of
the factorized stochastic theory over the stated arithmetic satisfies the translations of
the law sequents of each modality. -/
theorem model_evalTr_lawTheory (h0 : nonneg 0)
    (hadd : ∀ a b, nonneg a → nonneg b → nonneg (a + b))
    (hmul : ∀ a b, nonneg a → nonneg b → nonneg (a * b))
    (θ : Payload S O U (semiringArith R nonneg))
    (hθ : Model θ.toStructure (stochTheory S O U R lS lO lU hab)) (m : M) :
    Model θ.toStructure ((evalTr R lF lJ m).theory (lawTheory (O m) R (lO m))) :=
  ((evalTr R lF lJ m).satisfaction_theory _ _).2
    (model_reduct_lawTheory lF lJ lS lO lU hab h0 hadd hmul θ
      ((model_stochTheory_iff θ lS lO lU hab).1 hθ) m)

/-- The same statement on arbitrary carriers: for finite index sets, finitely many factors
and modalities, and a finite semiring, every model of the factorized stochastic theory with
its hard coding satisfies, for each modality, the translated law sequents. Transports along
the isomorphism `FactorizedHardCoded.model_stochHard_iff` gives between the model and the
structure of a tensor assignment, then reuses `model_evalTr_lawTheory` on the assignment. -/
theorem model_evalTr_lawTheory_of_model_stochHard [∀ f, Fintype (U f)] [Fintype R]
    (h0 : nonneg 0) (hadd : ∀ a b, nonneg a → nonneg b → nonneg (a + b))
    (hmul : ∀ a b, nonneg a → nonneg b → nonneg (a * b))
    (N : Structure (sig S O U R))
    (hN : Model N (archHard S O U (semiringArith R nonneg) ∪
      stochTheory S O U R lS lO lU hab)) (m : M) :
    Model N ((evalTr R lF lJ m).theory (lawTheory (O m) R (lO m))) := by
  obtain ⟨θ, ⟨e⟩, hθ⟩ := (model_stochHard_iff (𝔸 := semiringArith R nonneg) N lS lO lU hab).1 hN
  exact (e.model_iff _).1
    (model_evalTr_lawTheory lF lJ lS lO lU hab h0 hadd hmul θ
      ((model_stochTheory_iff θ lS lO lU hab).2 hθ) m)

/-! ### A likelihood over some of the factors -/

omit [∀ m, Fintype (O m)] in
/-- Summing out the factors a likelihood does not name.  If the priors of the factors
outside `J` each sum to one, then the sum over joint states of a function of the `J`-part,
weighted by the product of all priors, is the sum over the `J`-part weighted by the product
of the priors of the factors in `J`. -/
theorem sum_restrict_mul_prod (J : F → Prop) [DecidablePred J] (D : (f : F) → S f → R)
    (hD : ∀ f, ¬J f → ∑ x, D f x = 1) (g : ((f : { f // J f }) → S f.1) → R) :
    ∑ s : (f : F) → S f, g (restrict J s) * ∏ f, D f (s f) =
      ∑ x : (f : { f // J f }) → S f.1, g x * ∏ f : { f // J f }, D f.1 (x f) := by
  have hrest : ∑ y : (f : { f // ¬J f }) → S f.1, ∏ f : { f // ¬J f }, D f.1 (y f) = 1 := by
    have h := Finset.prod_univ_sum (fun (_ : { f // ¬J f }) => Finset.univ)
      fun f (x : S f.1) => D f.1 x
    rw [Fintype.piFinset_univ] at h
    rw [← h]
    exact Finset.prod_eq_one fun f _ => hD f.1 f.2
  rw [Fintype.sum_equiv (Equiv.piEquivPiSubtypeProd J S) _
    (fun p => g p.1 * (∏ f : { f // J f }, D f.1 (p.1 f)) * ∏ f : { f // ¬J f }, D f.1 (p.2 f))
    fun s => by
      rw [← Fintype.prod_subtype_mul_prod_subtype J fun f => D f (s f), mul_assoc]
      rfl]
  rw [Fintype.sum_prod_type]
  simp_rw [← Finset.mul_sum, hrest, mul_one]

omit [∀ m, Fintype (O m)] in
/-- Take a tensor assignment over a commutative semiring whose likelihood for `m` is given
over the factors in `J m` and read in the layout through the restriction to those factors.
If every prior sums to one, the layout's prediction, whose product runs over the priors of
all factors, equals the semiring sum over the states of the factors in `J m` of the
likelihood entry times the priors of those factors alone.  The right-hand side is a sum
and a product in the semiring, not a fold along a listing. -/
theorem predict_liftA_restrict (J : M → F → Prop) [∀ m, DecidablePred (J m)]
    (A' : (m : M) → O m → ((f : { f // J m f }) → S f.1) → R)
    (B : (f : F) → S f → S f → U f → R) (C : (m : M) → O m → R) (D : (f : F) → S f → R)
    (E : (f : F) → U f → R) (hD : ∀ f, ∑ x, D f x = 1) (m : M) (o : O m) :
    Payload.predict (𝔸 := semiringArith R nonneg) lF lJ
        ⟨liftA (fun m => restrict (J m)) A', B, C, D, E⟩ m o =
      ∑ x : (f : { f // J m f }) → S f.1, A' m o x * ∏ f : { f // J m f }, D f.1 (x f) := by
  refine (semiringArith_total lJ _).trans ?_
  simp_rw [weight_eq]
  exact sum_restrict_mul_prod (J m) D (fun f _ => hD f) (A' m o)

end Semiring

end CategoricalGnn.ManySorted.Factorized
