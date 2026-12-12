module

public import CategoricalGnn.Bound
public import CategoricalGnn.FactorizedBridge

/-!
# A conformance predicate for factorized documents

FEP_Formal's `FEP.GnnDenotation.DiscreteConforms` relates a GNN document to a payload with
one state space, one outcome space and one policy space: the document declares variables
named `A` to `E` with the dimensions of the carriers, parameterizes them and binds them to
fixed ontology terms, and the payload tables are laws.  A factorized document declares one
tensor for each likelihood and each state factor, under names of its own.

`FactorizedConforms` is a predicate of the same kind for the description of a bound file.
FEP_Formal's module `FEP.GnnFactorized` has a predicate of the same name for a factorized
payload.  The two differ.  FEP_Formal's asks that every likelihood be declared with every
state factor in one order, that every transition tensor have an action axis, that every
factor have a habit, and that the preference vectors be declared, parameterized and laws.
The predicate here follows a bound file: a likelihood is declared with the factors it reads,
a transition tensor may lack an action axis, a habit is asked for only where the description
records one, and nothing is asked of the preferences.  Under extra hypotheses that supply
FEP_Formal's missing shape — one order every likelihood reads, an action axis on every
transition, a habit for every factor, and a declared, parameterized, lawful preference
vector for every modality — `FactorizedConforms.upstream` derives FEP_Formal's predicate from
this one; the converse is not proved, since this predicate asks strictly less.

* `Naming`: for a description of a bound file, the name of each tensor in the document, the
  factors each likelihood reads in the order of its axes, and whether each transition
  tensor has an action axis.
* `hasOntology`: whether `doc` binds a variable name to some non-empty term in
  `ActInfOntologyAnnotation` (issue 11, option C: coverage without fixing term names).
* `Binds`: the decidable document-to-description certificate (axis agreement, declared
  dimensions, parameterization, and non-empty ontology annotation coverage).
* `FactorizedConforms`: the document is well formed; each likelihood, transition tensor
  and prior, and each habit the description records, is declared with the dimensions the
  description gives, is parameterized, and carries a non-empty ontology annotation; and the
  tensors are lawful.
* `FactorizedConforms.model`: the tensors, read in the layout, are then a model of the
  stochastic theory.
* `FactorizedConforms.joint`: FEP_Formal's joint payload of the tensors, cast to the reals,
  then meets the likelihood, transition and initial-state payload fields of
  `DiscreteConforms`.
* `FactorizedConforms.upstream`: under the extra hypotheses above, FEP_Formal's own
  `FEP.GnnFactorized.FactorizedConforms` holds of the cast tensors.

`DiscreteConforms` fixes one ontology term for each of `A` to `E`; a factorized file binds
each tensor to a domain term of its own, so `FactorizedConforms` enforces option C of
issue 11 (every tensor the predicate names has a non-empty `ActInfOntologyAnnotation`
entry, with no constraint on which term).  It asks nothing of the preference tensors, which
the stochastic theory leaves free.  Concrete conforming-document witnesses live in
`BoundConforms.lean`.
-/

@[expose] public section

namespace CategoricalGnn.ManySorted.Factorized

open CategoricalGnn.ManySorted
open CategoricalGnn.ManySorted.Generative (Listing ratArith)
open FEP.GnnDocument FEP.GnnDenotation

/-- Whether `doc` binds `name` to some non-empty term in `ActInfOntologyAnnotation`
(issue 11, option C: ontology coverage without fixing term names). -/
def hasOntology (doc : GnnDocument) (name : String) : Bool :=
  (ontologyBindings doc).any fun b => b.varName == name && !b.term.isEmpty

namespace BoundDesc

/-- The names and axis conventions that tie a description to a document. -/
structure Naming (d : BoundDesc) where
  /-- The name of each likelihood tensor. -/
  nameA : Fin d.nM → String
  /-- The name of each transition tensor. -/
  nameB : Fin d.nF → String
  /-- The name of each prior. -/
  nameD : Fin d.nF → String
  /-- The name of the habit of each factor's control. -/
  nameE : Fin d.nF → String
  /-- The factors a likelihood reads, in the order of its axes after the outcome axis. -/
  axes : Fin d.nM → List (Fin d.nF)
  /-- Whether a transition tensor has an action axis. -/
  action : Fin d.nF → Bool

variable {d : BoundDesc}

/-- The dimensions a likelihood is declared with: its outcomes, then the factors it reads. -/
def Naming.dimsA (n : d.Naming) (m : Fin d.nM) : List ℕ :=
  d.sO m :: (n.axes m).map d.sS

/-- The dimensions a transition tensor is declared with: next state, previous state, and
the action when it has one. -/
def Naming.dimsB (n : d.Naming) (f : Fin d.nF) : List ℕ :=
  if n.action f then [d.sS f, d.sS f, d.sU f] else [d.sS f, d.sS f]

/-- Structural binding certificate relating a parsed `GnnDocument` to a `BoundDesc` under `n`
(issue 10, certificate-checking option, with issue 11 option C ontology coverage).
Separates the decidable document-to-description binding conditions from `WellFormed doc`
and tensor `Lawful`; each field is discharged by `decide` on concrete generated files. -/
structure Binds (doc : GnnDocument) (n : d.Naming) : Prop where
  /-- The axes of a likelihood are the factors the description says it reads. -/
  axesRead : ∀ m f, d.reads m f = true ↔ f ∈ n.axes m
  /-- No likelihood repeats a state factor in its axis list. -/
  axesNodup : ∀ m, (n.axes m).Nodup
  /-- A transition tensor without an action axis has a control of size one. -/
  noAction : ∀ f, n.action f = false → d.sU f = 1
  /-- Every state factor has a state. -/
  positive : ∀ f, 0 < d.sS f
  /-- Each likelihood is declared with its dimensions. -/
  declA : ∀ m, declDims doc (n.nameA m) = some (n.dimsA m)
  /-- Each transition tensor is declared with its dimensions. -/
  declB : ∀ f, declDims doc (n.nameB f) = some (n.dimsB f)
  /-- Each prior is declared with the size of its factor. -/
  declD : ∀ f, declDims doc (n.nameD f) = some [d.sS f]
  /-- Each habit the description records is declared with the size of its control. -/
  declE : ∀ f, d.habit f = true → declDims doc (n.nameE f) = some [d.sU f]
  /-- Each likelihood is parameterized. -/
  paramA : ∀ m, parameterizes doc (n.nameA m) = true
  /-- Each transition tensor is parameterized. -/
  paramB : ∀ f, parameterizes doc (n.nameB f) = true
  /-- Each prior is parameterized. -/
  paramD : ∀ f, parameterizes doc (n.nameD f) = true
  /-- Each habit the description records is parameterized. -/
  paramE : ∀ f, d.habit f = true → parameterizes doc (n.nameE f) = true
  /-- Each likelihood carries a non-empty ontology annotation. -/
  ontoA : ∀ m, hasOntology doc (n.nameA m) = true
  /-- Each transition tensor carries a non-empty ontology annotation. -/
  ontoB : ∀ f, hasOntology doc (n.nameB f) = true
  /-- Each prior carries a non-empty ontology annotation. -/
  ontoD : ∀ f, hasOntology doc (n.nameD f) = true
  /-- Each habit the description records carries a non-empty ontology annotation. -/
  ontoE : ∀ f, d.habit f = true → hasOntology doc (n.nameE f) = true

/-- Conformance of a factorized document and rational tensors to a description. -/
structure FactorizedConforms (doc : GnnDocument) (n : d.Naming) (t : d.Tensors) : Prop where
  /-- The document is well formed. -/
  docWellFormed : WellFormed doc
  /-- The axes of a likelihood are the factors the description says it reads. -/
  axesRead : ∀ m f, d.reads m f = true ↔ f ∈ n.axes m
  /-- A transition tensor without an action axis has a control of size one. -/
  noAction : ∀ f, n.action f = false → d.sU f = 1
  /-- Every state factor has a state. -/
  positive : ∀ f, 0 < d.sS f
  /-- Each likelihood is declared with its dimensions. -/
  declA : ∀ m, declDims doc (n.nameA m) = some (n.dimsA m)
  /-- Each transition tensor is declared with its dimensions. -/
  declB : ∀ f, declDims doc (n.nameB f) = some (n.dimsB f)
  /-- Each prior is declared with the size of its factor. -/
  declD : ∀ f, declDims doc (n.nameD f) = some [d.sS f]
  /-- Each habit the description records is declared with the size of its control. -/
  declE : ∀ f, d.habit f = true → declDims doc (n.nameE f) = some [d.sU f]
  /-- Each likelihood is parameterized. -/
  paramA : ∀ m, parameterizes doc (n.nameA m) = true
  /-- Each transition tensor is parameterized. -/
  paramB : ∀ f, parameterizes doc (n.nameB f) = true
  /-- Each prior is parameterized. -/
  paramD : ∀ f, parameterizes doc (n.nameD f) = true
  /-- Each habit the description records is parameterized. -/
  paramE : ∀ f, d.habit f = true → parameterizes doc (n.nameE f) = true
  /-- Each likelihood carries a non-empty ontology annotation. -/
  ontoA : ∀ m, hasOntology doc (n.nameA m) = true
  /-- Each transition tensor carries a non-empty ontology annotation. -/
  ontoB : ∀ f, hasOntology doc (n.nameB f) = true
  /-- Each prior carries a non-empty ontology annotation. -/
  ontoD : ∀ f, hasOntology doc (n.nameD f) = true
  /-- Each habit the description records carries a non-empty ontology annotation. -/
  ontoE : ∀ f, d.habit f = true → hasOntology doc (n.nameE f) = true
  /-- The tensors are lawful. -/
  lawful : t.Lawful

variable {doc : GnnDocument} {n : d.Naming} {t : d.Tensors}

/-- A verified `Binds` certificate together with `WellFormed doc` and `t.Lawful` yields
`FactorizedConforms doc n t`. -/
theorem Binds.toConforms (hb : Binds doc n) (hwf : WellFormed doc) (hl : t.Lawful) :
    FactorizedConforms doc n t where
  docWellFormed := hwf
  axesRead := hb.axesRead
  noAction := hb.noAction
  positive := hb.positive
  declA := hb.declA
  declB := hb.declB
  declD := hb.declD
  declE := hb.declE
  paramA := hb.paramA
  paramB := hb.paramB
  paramD := hb.paramD
  paramE := hb.paramE
  ontoA := hb.ontoA
  ontoB := hb.ontoB
  ontoD := hb.ontoD
  ontoE := hb.ontoE
  lawful := hl

/-- The tensors of a conforming factorized document, read in the layout, are a model of the
layout's stochastic theory. -/
theorem FactorizedConforms.model (h : FactorizedConforms doc n t) :
    Model t.payload.toStructure d.stoch :=
  (model_payload_iff h.positive t).2 h.lawful

/-- FEP_Formal's joint payload of the tensors of a conforming factorized document meets the
likelihood, transition and initial-state payload fields of `DiscreteConforms`. -/
theorem FactorizedConforms.joint (h : FactorizedConforms doc n t) :
    LikelihoodPayload t.payload.toFactorized.joint.aLikelihood ∧
      KernelPayload t.payload.toFactorized.joint.bTransition ∧
      VectorLaw t.payload.toFactorized.joint.dInitialState :=
  joint_payload_of_isStochastic_abd (fun f => Listing.fin (d.sS f))
    (fun m => Listing.fin (d.sO m)) (fun f => Listing.fin (d.sU f)) t.payload
    ((model_stochTheory_iff t.payload _ _ _ _).1 h.model)

/-- Under the extra hypotheses that make a bound file have FEP_Formal's shape — one order
listing the factors every likelihood reads, an action axis on every transition, a habit for
every factor, and a declared, parameterized, lawful preference vector for every modality —
this project's `FactorizedConforms` gives FEP_Formal's `FEP.GnnFactorized.FactorizedConforms`
for the cast tensors. -/
theorem FactorizedConforms.upstream (h : FactorizedConforms doc n t) (order : List (Fin d.nF))
    (hax : ∀ m, n.axes m = order) (hact : ∀ f, n.action f = true)
    (hhab : ∀ f, d.habit f = true) (nameC : Fin d.nM → String)
    (hdeclC : ∀ m, declDims doc (nameC m) = some [d.sO m])
    (hparC : ∀ m, parameterizes doc (nameC m) = true) (hC : ∀ m, IsLaw (t.C m)) :
    FEP.GnnFactorized.FactorizedConforms doc
      ⟨n.nameA, n.nameB, nameC, n.nameD, n.nameE, order⟩ t.payload.toFactorized := by
  have hstoch := (model_stochTheory_iff t.payload (fun f => Listing.fin (d.sS f))
    (fun m => Listing.fin (d.sO m)) (fun f => Listing.fin (d.sU f)) _).1 h.model
  refine
    { docWellFormed := h.docWellFormed
      declA := fun m => by simpa [Naming.dimsA, hax m, Fintype.card_fin] using h.declA m
      declB := fun f => by simpa [Naming.dimsB, hact f, Fintype.card_fin] using h.declB f
      declC := fun m => by simpa [Fintype.card_fin] using hdeclC m
      declD := fun f => by simpa [Fintype.card_fin] using h.declD f
      declE := fun f => by simpa [Fintype.card_fin] using h.declE f (hhab f)
      paramA := h.paramA
      paramB := h.paramB
      paramC := hparC
      paramD := h.paramD
      paramE := fun f => h.paramE f (hhab f)
      lawful := ?_ }
  exact (toFactorized_lawful_iff (fun f => Listing.fin (d.sS f)) (fun m => Listing.fin (d.sO m))
    (fun f => Listing.fin (d.sU f)) t.payload).2
    ⟨{ nonnegA := hstoch.nonnegA, unitA := hstoch.unitA, nonnegB := hstoch.nonnegB
       unitB := hstoch.unitB, nonnegD := hstoch.nonnegD, unitD := hstoch.unitD
       nonnegE := fun f _ => hstoch.nonnegE f (hhab f)
       unitE := fun f _ => hstoch.unitE f (hhab f) }, hC⟩

end BoundDesc

end CategoricalGnn.ManySorted.Factorized
