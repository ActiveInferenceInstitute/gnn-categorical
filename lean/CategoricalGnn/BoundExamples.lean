module

public import CategoricalGnn.Bound

/-!
# The descriptions of the bound example files

Written by `categorical_gnn.lean_library.bound_examples_source` from the binding of the
files in `models/factorized/`.  Do not edit: run `categorical-gnn lean --write-examples`.
A test compares this file with what the package writes.

Each description comes with the proof that every factor has a state and with
`BoundDesc.model_payload_iff` at that description: for any rational tensors in its
slots, the reading in the layout is a model of the stochastic theory exactly when the
tensors are lawful.  The entries of the files are not in this file.
-/

@[expose] public section

namespace CategoricalGnn.ManySorted.Factorized.BoundExamples

open CategoricalGnn.ManySorted

/-- `factorized_posterior`: factors S_f0, S_f1; likelihoods
A_m0, A_m1; controls U, none. -/
def factorizedPosterior : BoundDesc where
  nF := 2
  nM := 2
  sS := ![4, 2]
  sO := ![3, 2]
  sU := ![3, 1]
  reads := ![![true, true], ![true, false]]
  habit := ![false, false]

theorem factorizedPosterior_pos : ∀ f, 0 < factorizedPosterior.sS f := by decide

/-- The reading of `factorized_posterior`: for any rational tensors in the slots of its
description, the layout payload is a model of the stochastic theory exactly when the
tensors are lawful. -/
theorem factorizedPosterior_model_iff (t : factorizedPosterior.Tensors) :
    Model t.payload.toStructure factorizedPosterior.stoch ↔ t.Lawful :=
  BoundDesc.model_payload_iff factorizedPosterior_pos t

/-- `multi_agent_coordination`: factors S_agent1, S_agent2; likelihoods
A_agent1, A_agent2; controls U_agent1, U_agent2. -/
def multiAgentCoordination : BoundDesc where
  nF := 2
  nM := 2
  sS := ![4, 4]
  sO := ![4, 4]
  sU := ![3, 3]
  reads := ![![true, false], ![false, true]]
  habit := ![false, false]

theorem multiAgentCoordination_pos : ∀ f, 0 < multiAgentCoordination.sS f := by decide

/-- The reading of `multi_agent_coordination`: for any rational tensors in the slots of its
description, the layout payload is a model of the stochastic theory exactly when the
tensors are lawful. -/
theorem multiAgentCoordination_model_iff (t : multiAgentCoordination.Tensors) :
    Model t.payload.toStructure multiAgentCoordination.stoch ↔ t.Lawful :=
  BoundDesc.model_payload_iff multiAgentCoordination_pos t

/-- `tmaze_epistemic`: factors S_loc, S_ctx; likelihoods
A_loc, A_rew; controls U_loc, U_ctx. -/
def tmazeEpistemic : BoundDesc where
  nF := 2
  nM := 2
  sS := ![4, 2]
  sO := ![4, 3]
  sU := ![4, 1]
  reads := ![![true, false], ![true, true]]
  habit := ![false, false]

theorem tmazeEpistemic_pos : ∀ f, 0 < tmazeEpistemic.sS f := by decide

/-- The reading of `tmaze_epistemic`: for any rational tensors in the slots of its
description, the layout payload is a model of the stochastic theory exactly when the
tensors are lawful. -/
theorem tmazeEpistemic_model_iff (t : tmazeEpistemic.Tensors) :
    Model t.payload.toStructure tmazeEpistemic.stoch ↔ t.Lawful :=
  BoundDesc.model_payload_iff tmazeEpistemic_pos t

end CategoricalGnn.ManySorted.Factorized.BoundExamples
