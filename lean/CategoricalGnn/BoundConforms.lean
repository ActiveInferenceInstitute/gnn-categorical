module

public import CategoricalGnn.FactorizedConforms
public import CategoricalGnn.BoundExamples

/-!
# Conformance proofs for `multi_agent_coordination`, `tmaze_epistemic`

Written by `categorical_gnn.lean_library.bound_conforms` from the bindings of the
conforming well-formed files in `models/factorized/`.  Do not edit: run
`categorical-gnn lean --write-conforms`.  A test compares this file with what the
package writes.
-/

@[expose] public section

namespace CategoricalGnn.ManySorted.Factorized.BoundConforms

open CategoricalGnn.ManySorted
open FEP.GnnDocument
open CategoricalGnn.ManySorted.Factorized (BoundDesc)
open CategoricalGnn.ManySorted.Factorized.BoundExamples

def multiAgentCoordinationDoc : GnnDocument where
  sections :=
    [ .gnnSection "ActInfPOMDP_MultiAgent"
    , .gnnVersionAndFlags .v1 []
    , .modelName "Multi-Agent Cooperative Active Inference"
    , .modelAnnotation "Two Active Inference agents cooperating on a joint task:\n\n- Agent 1 and Agent 2 each maintain independent beliefs\n- Shared observation space: agents observe each other's actions\n- Joint task state includes both agents' positions (4x4 = 16 joint states)\n- Cooperative preferences: both agents prefer the same goal configuration\n- Models social cognition and coordination without explicit communication"
    , .stateSpaceBlock
        [ ⟨"A_agent1", [.lit 4, .lit 4], .floatT, none⟩
        , ⟨"B_agent1", [.lit 4, .lit 4, .lit 3], .floatT, none⟩
        , ⟨"C_agent1", [.lit 4], .floatT, none⟩
        , ⟨"D_agent1", [.lit 4], .floatT, none⟩
        , ⟨"s_agent1", [.lit 4, .lit 1], .floatT, none⟩
        , ⟨"x_next1", [.lit 4, .lit 1], .floatT, none⟩
        , ⟨"o_agent1", [.lit 4, .lit 1], .intT, none⟩
        , ⟨"π1", [.lit 3], .floatT, none⟩
        , ⟨"u1", [.lit 1], .intT, none⟩
        , ⟨"G1", [.ref "π1"], .floatT, none⟩
        , ⟨"A_agent2", [.lit 4, .lit 4], .floatT, none⟩
        , ⟨"B_agent2", [.lit 4, .lit 4, .lit 3], .floatT, none⟩
        , ⟨"C_agent2", [.lit 4], .floatT, none⟩
        , ⟨"D_agent2", [.lit 4], .floatT, none⟩
        , ⟨"s_agent2", [.lit 4, .lit 1], .floatT, none⟩
        , ⟨"x_next2", [.lit 4, .lit 1], .floatT, none⟩
        , ⟨"o_agent2", [.lit 4, .lit 1], .intT, none⟩
        , ⟨"π2", [.lit 3], .floatT, none⟩
        , ⟨"u2", [.lit 1], .intT, none⟩
        , ⟨"G2", [.ref "π2"], .floatT, none⟩
        , ⟨"s_joint", [.lit 16, .lit 1], .floatT, none⟩
        , ⟨"o_joint", [.lit 4, .lit 1], .intT, none⟩
        , ⟨"t", [.lit 1], .intT, none⟩ ]
    , .connections
        [ ⟨"D_agent1", .directed, "s_agent1", none⟩
        , ⟨"s_agent1", .undirected, "A_agent1", none⟩
        , ⟨"A_agent1", .undirected, "o_agent1", none⟩
        , ⟨"s_agent1", .directed, "x_next1", none⟩
        , ⟨"C_agent1", .directed, "G1", none⟩
        , ⟨"G1", .directed, "π1", none⟩
        , ⟨"π1", .directed, "u1", none⟩
        , ⟨"B_agent1", .directed, "u1", none⟩
        , ⟨"D_agent2", .directed, "s_agent2", none⟩
        , ⟨"s_agent2", .undirected, "A_agent2", none⟩
        , ⟨"A_agent2", .undirected, "o_agent2", none⟩
        , ⟨"s_agent2", .directed, "x_next2", none⟩
        , ⟨"C_agent2", .directed, "G2", none⟩
        , ⟨"G2", .directed, "π2", none⟩
        , ⟨"π2", .directed, "u2", none⟩
        , ⟨"B_agent2", .directed, "u2", none⟩
        , ⟨"u1", .directed, "s_joint", none⟩
        , ⟨"u2", .directed, "s_joint", none⟩
        , ⟨"s_joint", .undirected, "o_joint", none⟩
        , ⟨"o_agent1", .undirected, "s_joint", none⟩
        , ⟨"o_agent2", .undirected, "s_joint", none⟩ ]
    , .initialParameterization
        [ ⟨"A_agent1", "{ (0.85, 0.05, 0.05, 0.05), (0.05, 0.85, 0.05, 0.05), (0.05, 0.05, 0.85, 0.05), (0.05, 0.05, 0.05, 0.85) }"⟩
        , ⟨"A_agent2", "{ (0.85, 0.05, 0.05, 0.05), (0.05, 0.85, 0.05, 0.05), (0.05, 0.05, 0.85, 0.05), (0.05, 0.05, 0.05, 0.85) }"⟩
        , ⟨"C_agent1", "{(-1.0, -1.0, -1.0, 2.0)}"⟩
        , ⟨"C_agent2", "{(-1.0, -1.0, -1.0, 2.0)}"⟩
        , ⟨"D_agent1", "{(0.25, 0.25, 0.25, 0.25)}"⟩
        , ⟨"D_agent2", "{(0.25, 0.25, 0.25, 0.25)}"⟩
        , ⟨"B_agent1", "{ ( (0.9,0.1,0.0,0.0), (0.0,0.9,0.1,0.0), (0.0,0.0,0.9,0.1), (0.1,0.0,0.0,0.9) ), ( (0.9,0.0,0.0,0.1), (0.1,0.9,0.0,0.0), (0.0,0.1,0.9,0.0), (0.0,0.0,0.1,0.9) ), ( (0.8,0.1,0.1,0.0), (0.1,0.8,0.0,0.1), (0.1,0.0,0.8,0.1), (0.0,0.1,0.1,0.8) ) }"⟩
        , ⟨"B_agent2", "{ ( (0.9,0.1,0.0,0.0), (0.0,0.9,0.1,0.0), (0.0,0.0,0.9,0.1), (0.1,0.0,0.0,0.9) ), ( (0.9,0.0,0.0,0.1), (0.1,0.9,0.0,0.0), (0.0,0.1,0.9,0.0), (0.0,0.0,0.1,0.9) ), ( (0.8,0.1,0.1,0.0), (0.1,0.8,0.0,0.1), (0.1,0.0,0.8,0.1), (0.0,0.1,0.1,0.8) ) }"⟩ ]
    , .equations "# Each agent independently minimizes their own VFE\n\n# Coordination emerges from shared observation space and aligned preferences\n\n# Agent 1 observes both own state and Agent 2's last action\n\n# No explicit communication channel — implicit coordination only"
    , .time
        [ ⟨"Time", some "t"⟩
        , ⟨"Dynamic", none⟩
        , ⟨"Discrete", none⟩
        , ⟨"ModelTimeHorizon", some "20"⟩ ]
    , .actInfOntologyAnnotation
        [ ⟨"A_agent1", "LikelihoodMatrix"⟩
        , ⟨"B_agent1", "TransitionMatrix"⟩
        , ⟨"C_agent1", "LogPreferenceVector"⟩
        , ⟨"D_agent1", "PriorOverHiddenStates"⟩
        , ⟨"s_agent1", "Agent1HiddenState"⟩
        , ⟨"x_next1", "Agent1NextHiddenState"⟩
        , ⟨"o_agent1", "Agent1Observation"⟩
        , ⟨"π1", "Agent1PolicyVector"⟩
        , ⟨"u1", "Agent1Action"⟩
        , ⟨"G1", "Agent1ExpectedFreeEnergy"⟩
        , ⟨"A_agent2", "LikelihoodMatrix"⟩
        , ⟨"B_agent2", "TransitionMatrix"⟩
        , ⟨"C_agent2", "LogPreferenceVector"⟩
        , ⟨"D_agent2", "PriorOverHiddenStates"⟩
        , ⟨"s_agent2", "Agent2HiddenState"⟩
        , ⟨"x_next2", "Agent2NextHiddenState"⟩
        , ⟨"o_agent2", "Agent2Observation"⟩
        , ⟨"π2", "Agent2PolicyVector"⟩
        , ⟨"u2", "Agent2Action"⟩
        , ⟨"G2", "Agent2ExpectedFreeEnergy"⟩
        , ⟨"s_joint", "JointState"⟩
        , ⟨"o_joint", "JointObservation"⟩
        , ⟨"t", "Time"⟩ ]
    , .modelParameters
        [ ⟨"b_tensor_order", "action_next_state_previous_state"⟩
        , ⟨"num_hidden_states", "16"⟩
        , ⟨"num_obs", "16"⟩
        , ⟨"num_actions", "3"⟩
        , ⟨"num_agents", "2"⟩
        , ⟨"num_hidden_states_per_agent", "4"⟩
        , ⟨"num_obs_per_agent", "4"⟩
        , ⟨"num_actions_per_agent", "3"⟩
        , ⟨"num_timesteps", "20"⟩ ]
    , .footer "Multi-Agent Cooperative Active Inference v1 - GNN Representation.\nImplicit coordination via shared observation space.\nNo explicit communication — emergent cooperation from aligned preferences."
    , .signature "Cryptographic signature goes here" ]

theorem multiAgentCoordinationDoc_wellFormed : WellFormed multiAgentCoordinationDoc := by decide

def aVal0 : Fin 4 → Fin 4 → ℚ
  | i, j => match i.val, j.val with
    | 0, 0 => 17/20
    | 0, 1 => 1/20
    | 0, 2 => 1/20
    | 0, 3 => 1/20
    | 1, 0 => 1/20
    | 1, 1 => 17/20
    | 1, 2 => 1/20
    | 1, 3 => 1/20
    | 2, 0 => 1/20
    | 2, 1 => 1/20
    | 2, 2 => 17/20
    | 2, 3 => 1/20
    | 3, 0 => 1/20
    | 3, 1 => 1/20
    | 3, 2 => 1/20
    | 3, 3 => 17/20
    | _, _ => 0

theorem aVal0_lawful (s : Fin 4) :
    (∀ o : Fin 4, 0 ≤ aVal0 o s) ∧ ∑ o : Fin 4, aVal0 o s = 1 := by
  refine ⟨fun o => ?_, ?_⟩
  · fin_cases s <;> fin_cases o <;> norm_num [aVal0]
  · fin_cases s <;> simp [aVal0, Fin.sum_univ_four] <;> norm_num

def aVal1 : Fin 4 → Fin 4 → ℚ
  | i, j => match i.val, j.val with
    | 0, 0 => 17/20
    | 0, 1 => 1/20
    | 0, 2 => 1/20
    | 0, 3 => 1/20
    | 1, 0 => 1/20
    | 1, 1 => 17/20
    | 1, 2 => 1/20
    | 1, 3 => 1/20
    | 2, 0 => 1/20
    | 2, 1 => 1/20
    | 2, 2 => 17/20
    | 2, 3 => 1/20
    | 3, 0 => 1/20
    | 3, 1 => 1/20
    | 3, 2 => 1/20
    | 3, 3 => 17/20
    | _, _ => 0

theorem aVal1_lawful (s : Fin 4) :
    (∀ o : Fin 4, 0 ≤ aVal1 o s) ∧ ∑ o : Fin 4, aVal1 o s = 1 := by
  refine ⟨fun o => ?_, ?_⟩
  · fin_cases s <;> fin_cases o <;> norm_num [aVal1]
  · fin_cases s <;> simp [aVal1, Fin.sum_univ_four] <;> norm_num

def bVal0 : Fin 4 → Fin 4 → Fin 3 → ℚ
  | i, j, k => match i.val, j.val, k.val with
    | 0, 0, 0 => 9/10
    | 0, 0, 1 => 9/10
    | 0, 0, 2 => 4/5
    | 0, 1, 0 => 1/10
    | 0, 1, 1 => 0
    | 0, 1, 2 => 1/10
    | 0, 2, 0 => 0
    | 0, 2, 1 => 0
    | 0, 2, 2 => 1/10
    | 0, 3, 0 => 0
    | 0, 3, 1 => 1/10
    | 0, 3, 2 => 0
    | 1, 0, 0 => 0
    | 1, 0, 1 => 1/10
    | 1, 0, 2 => 1/10
    | 1, 1, 0 => 9/10
    | 1, 1, 1 => 9/10
    | 1, 1, 2 => 4/5
    | 1, 2, 0 => 1/10
    | 1, 2, 1 => 0
    | 1, 2, 2 => 0
    | 1, 3, 0 => 0
    | 1, 3, 1 => 0
    | 1, 3, 2 => 1/10
    | 2, 0, 0 => 0
    | 2, 0, 1 => 0
    | 2, 0, 2 => 1/10
    | 2, 1, 0 => 0
    | 2, 1, 1 => 1/10
    | 2, 1, 2 => 0
    | 2, 2, 0 => 9/10
    | 2, 2, 1 => 9/10
    | 2, 2, 2 => 4/5
    | 2, 3, 0 => 1/10
    | 2, 3, 1 => 0
    | 2, 3, 2 => 1/10
    | 3, 0, 0 => 1/10
    | 3, 0, 1 => 0
    | 3, 0, 2 => 0
    | 3, 1, 0 => 0
    | 3, 1, 1 => 0
    | 3, 1, 2 => 1/10
    | 3, 2, 0 => 0
    | 3, 2, 1 => 1/10
    | 3, 2, 2 => 1/10
    | 3, 3, 0 => 9/10
    | 3, 3, 1 => 9/10
    | 3, 3, 2 => 4/5
    | _, _, _ => 0

set_option maxHeartbeats 2000000 in
theorem bVal0_lawful (p : Fin 4) (u : Fin 3) :
    (∀ n : Fin 4, 0 ≤ bVal0 n p u) ∧ ∑ n : Fin 4, bVal0 n p u = 1 := by
  refine ⟨fun n => ?_, ?_⟩
  · fin_cases p <;> fin_cases u <;> fin_cases n <;> norm_num [bVal0]
  · fin_cases p <;> fin_cases u <;> simp [bVal0, Fin.sum_univ_four] <;> norm_num

def dVal0 : Fin 4 → ℚ
  | i => match i.val with
    | 0 => 1/4
    | 1 => 1/4
    | 2 => 1/4
    | 3 => 1/4
    | _ => 0

theorem dVal0_lawful :
    (∀ s : Fin 4, 0 ≤ dVal0 s) ∧ ∑ s : Fin 4, dVal0 s = 1 := by
  refine ⟨fun s => ?_, ?_⟩
  · fin_cases s <;> norm_num [dVal0]
  · simp [dVal0, Fin.sum_univ_four]; norm_num

def bVal1 : Fin 4 → Fin 4 → Fin 3 → ℚ
  | i, j, k => match i.val, j.val, k.val with
    | 0, 0, 0 => 9/10
    | 0, 0, 1 => 9/10
    | 0, 0, 2 => 4/5
    | 0, 1, 0 => 1/10
    | 0, 1, 1 => 0
    | 0, 1, 2 => 1/10
    | 0, 2, 0 => 0
    | 0, 2, 1 => 0
    | 0, 2, 2 => 1/10
    | 0, 3, 0 => 0
    | 0, 3, 1 => 1/10
    | 0, 3, 2 => 0
    | 1, 0, 0 => 0
    | 1, 0, 1 => 1/10
    | 1, 0, 2 => 1/10
    | 1, 1, 0 => 9/10
    | 1, 1, 1 => 9/10
    | 1, 1, 2 => 4/5
    | 1, 2, 0 => 1/10
    | 1, 2, 1 => 0
    | 1, 2, 2 => 0
    | 1, 3, 0 => 0
    | 1, 3, 1 => 0
    | 1, 3, 2 => 1/10
    | 2, 0, 0 => 0
    | 2, 0, 1 => 0
    | 2, 0, 2 => 1/10
    | 2, 1, 0 => 0
    | 2, 1, 1 => 1/10
    | 2, 1, 2 => 0
    | 2, 2, 0 => 9/10
    | 2, 2, 1 => 9/10
    | 2, 2, 2 => 4/5
    | 2, 3, 0 => 1/10
    | 2, 3, 1 => 0
    | 2, 3, 2 => 1/10
    | 3, 0, 0 => 1/10
    | 3, 0, 1 => 0
    | 3, 0, 2 => 0
    | 3, 1, 0 => 0
    | 3, 1, 1 => 0
    | 3, 1, 2 => 1/10
    | 3, 2, 0 => 0
    | 3, 2, 1 => 1/10
    | 3, 2, 2 => 1/10
    | 3, 3, 0 => 9/10
    | 3, 3, 1 => 9/10
    | 3, 3, 2 => 4/5
    | _, _, _ => 0

set_option maxHeartbeats 2000000 in
theorem bVal1_lawful (p : Fin 4) (u : Fin 3) :
    (∀ n : Fin 4, 0 ≤ bVal1 n p u) ∧ ∑ n : Fin 4, bVal1 n p u = 1 := by
  refine ⟨fun n => ?_, ?_⟩
  · fin_cases p <;> fin_cases u <;> fin_cases n <;> norm_num [bVal1]
  · fin_cases p <;> fin_cases u <;> simp [bVal1, Fin.sum_univ_four] <;> norm_num

def dVal1 : Fin 4 → ℚ
  | i => match i.val with
    | 0 => 1/4
    | 1 => 1/4
    | 2 => 1/4
    | 3 => 1/4
    | _ => 0

theorem dVal1_lawful :
    (∀ s : Fin 4, 0 ≤ dVal1 s) ∧ ∑ s : Fin 4, dVal1 s = 1 := by
  refine ⟨fun s => ?_, ?_⟩
  · fin_cases s <;> norm_num [dVal1]
  · simp [dVal1, Fin.sum_univ_four]; norm_num

/-- The factors of `multiAgentCoordination` that each likelihood reads. -/
theorem hfA0 : multiAgentCoordination.reads (0 : Fin 2) (0 : Fin 2) = true := by decide
theorem hfA1 : multiAgentCoordination.reads (1 : Fin 2) (1 : Fin 2) = true := by decide

def multiAgentCoordinationTensors : multiAgentCoordination.Tensors where
  A := fun m o x => match m, o, x with
    | ⟨0, _⟩, o, x => aVal0 o (x ⟨(0 : Fin 2), hfA0⟩)
    | ⟨1, _⟩, o, x => aVal1 o (x ⟨(1 : Fin 2), hfA1⟩)
  B := fun f n p u => match f, n, p, u with
    | ⟨0, _⟩, n, p, u => bVal0 n p u
    | ⟨1, _⟩, n, p, u => bVal1 n p u
  C := fun _ _ => 0
  D := fun f s => match f, s with
    | ⟨0, _⟩, s => dVal0 s
    | ⟨1, _⟩, s => dVal1 s
  E := fun _ _ => 0

theorem multiAgentCoordinationTensors_lawful : multiAgentCoordinationTensors.Lawful where
  A := fun m x => match m, x with
    | ⟨0, _⟩, x => aVal0_lawful (x ⟨(0 : Fin 2), hfA0⟩)
    | ⟨1, _⟩, x => aVal1_lawful (x ⟨(1 : Fin 2), hfA1⟩)
  B := fun f p u => match f, p, u with
    | ⟨0, _⟩, p, u => bVal0_lawful p u
    | ⟨1, _⟩, p, u => bVal1_lawful p u
  D := fun f => match f with
    | ⟨0, _⟩ => dVal0_lawful
    | ⟨1, _⟩ => dVal1_lawful
  E := fun f hf => absurd hf (by fin_cases f <;> decide)

def multiAgentCoordinationNaming : multiAgentCoordination.Naming where
  nameA := !["A_agent1", "A_agent2"]
  nameB := !["B_agent1", "B_agent2"]
  nameD := !["D_agent1", "D_agent2"]
  nameE := !["", ""]
  axes := ![[(0 : Fin 2)], [(1 : Fin 2)]]
  action := ![true, true]

theorem multiAgentCoordinationBinds :
    BoundDesc.Binds multiAgentCoordinationDoc multiAgentCoordinationNaming where
  axesRead := by decide
  axesNodup := by decide
  noAction := by decide
  positive := multiAgentCoordination_pos
  declA := by decide
  declB := by decide
  declD := by decide
  declE := by decide
  paramA := by decide
  paramB := by decide
  paramD := by decide
  paramE := by decide
  ontoA := by decide
  ontoB := by decide
  ontoD := by decide
  ontoE := by decide

theorem multiAgentCoordinationConforms :
    BoundDesc.FactorizedConforms multiAgentCoordinationDoc multiAgentCoordinationNaming multiAgentCoordinationTensors :=
  multiAgentCoordinationBinds.toConforms multiAgentCoordinationDoc_wellFormed multiAgentCoordinationTensors_lawful

def tmazeEpistemicDoc : GnnDocument where
  sections :=
    [ .gnnSection "ActInfPOMDP"
    , .gnnVersionAndFlags .v1 []
    , .modelName "T-Maze Epistemic Foraging Agent"
    , .modelAnnotation "An episodic T-maze with four locations (center, left arm, right arm, cue) and\ntwo fixed reward contexts (reward_left, reward_right). Location is observed\nexactly. The second modality has three outcomes: no_reward_or_no_signal,\nreward, and left_cue_signal. At cue, a left signal has probability 0.8 in the\nleft context and 0.2 in the right context. Under the uniform prior, a signal\ntherefore yields P(reward_left)=0.8 and its absence yields 0.2.\n\nFrom center or cue, actions go_left, go_right and go_cue move directly to their\nnamed destinations. Both arms are absorbing under every action. Stay is the\nidentity at every location. Episodes reset externally to center with uniform\ncontext; no arm transition silently resets the agent.\n\nThe objective combines cumulative raw utility with information about context\nacross a contingent two-transition policy. The second action may depend on the\nfirst observed cue. Cue information can improve choice before commitment; it\ndoes not guarantee cue-first behavior for other priors, horizons or objectives.\nAdapters must implement the episodic objective and contingent policy semantics\nexplicitly or report them unsupported; corrected inputs alone do not establish\nnative support."
    , .stateSpaceBlock
        [ ⟨"s_loc", [.lit 4, .lit 1], .floatT, none⟩
        , ⟨"s_ctx", [.lit 2, .lit 1], .floatT, none⟩
        , ⟨"o_loc", [.lit 4, .lit 1], .intT, none⟩
        , ⟨"o_rew", [.lit 3, .lit 1], .intT, none⟩
        , ⟨"A_loc", [.lit 4, .lit 4], .floatT, none⟩
        , ⟨"A_rew", [.lit 3, .lit 4, .lit 2], .floatT, none⟩
        , ⟨"B_loc", [.lit 4, .lit 4, .lit 4], .floatT, none⟩
        , ⟨"B_ctx", [.lit 2, .lit 2, .lit 1], .floatT, none⟩
        , ⟨"C_loc", [.lit 4], .floatT, none⟩
        , ⟨"C_rew", [.lit 3], .floatT, none⟩
        , ⟨"D_loc", [.lit 4], .floatT, none⟩
        , ⟨"D_ctx", [.lit 2], .floatT, none⟩
        , ⟨"pi", [.lit 4], .floatT, none⟩
        , ⟨"u", [.lit 1], .intT, none⟩
        , ⟨"G", [.ref "pi"], .floatT, none⟩
        , ⟨"G_epi", [.ref "pi"], .floatT, none⟩
        , ⟨"G_ins", [.ref "pi"], .floatT, none⟩
        , ⟨"F", [.lit 1], .floatT, none⟩
        , ⟨"t", [.lit 1], .intT, none⟩ ]
    , .connections
        [ ⟨"D_loc", .directed, "s_loc", none⟩
        , ⟨"D_ctx", .directed, "s_ctx", none⟩
        , ⟨"s_loc", .undirected, "A_loc", none⟩
        , ⟨"A_loc", .undirected, "o_loc", none⟩
        , ⟨"s_loc", .undirected, "A_rew", none⟩
        , ⟨"s_ctx", .undirected, "A_rew", none⟩
        , ⟨"A_rew", .undirected, "o_rew", none⟩
        , ⟨"s_loc", .undirected, "B_loc", none⟩
        , ⟨"s_ctx", .undirected, "B_ctx", none⟩
        , ⟨"C_rew", .directed, "G_ins", none⟩
        , ⟨"G_epi", .directed, "G", none⟩
        , ⟨"G_ins", .directed, "G", none⟩
        , ⟨"G", .directed, "pi", none⟩
        , ⟨"pi", .directed, "u", none⟩
        , ⟨"B_loc", .directed, "u", none⟩
        , ⟨"s_loc", .undirected, "F", none⟩
        , ⟨"s_ctx", .undirected, "F", none⟩
        , ⟨"o_loc", .undirected, "F", none⟩
        , ⟨"o_rew", .undirected, "F", none⟩ ]
    , .initialParameterization
        [ ⟨"A_loc", "{ (1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0) }"⟩
        , ⟨"A_rew", "{ ((1.0, 1.0), (0.0, 1.0), (1.0, 0.0), (0.2, 0.8)), ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.0, 0.0)), ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.8, 0.2)) }"⟩
        , ⟨"B_loc", "{ ((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)), ((1.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 1.0), (0.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)), ((0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 1.0), (0.0, 1.0, 0.0, 0.0)), ((0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 1.0, 1.0)) }"⟩
        , ⟨"B_ctx", "{ ((1.0,), (0.0,)), ((0.0,), (1.0,)) }"⟩
        , ⟨"C_loc", "{(0.0, 0.0, 0.0, 0.0)}"⟩
        , ⟨"C_rew", "{(-1.0, 3.0, 0.0)}"⟩
        , ⟨"D_loc", "{(1.0, 0.0, 0.0, 0.0)}"⟩
        , ⟨"D_ctx", "{(0.5, 0.5)}"⟩ ]
    , .equations "A_loc[o,l]=P(o_loc=o|location=l) is identity. A_rew[o,l,c] is a\nconditional over reward/cue outcomes. B_loc[next,previous,action] has four\nactions indexed 0 (left), 1 (right), 2 (cue), 3 (stay).\nidentity = B_ctx[:,:,0].\nBayesian context updates use q'(c) ∝ q(c) A_rew[o_rew,l,c]; location is known.\n\nEnumerate contingent policies pi=(a0, a1(first observation)) for at most two\naction transitions. The three authored observation instants include the initial\ncenter observation, which is excluded from scoring. Let tau be first arm\narrival or the two-transition horizon, whichever comes first, and Y the complete\nobserved post-action trajectory through tau, including both modalities.\n\nU(pi)=E_pi[sum_{t=1}^{tau} C_rew[o_rew,t]].\nG_ins(pi)=-U(pi).\nG_epi(pi)=-I(context;Y | pi,current belief).\nG(pi)=G_ins(pi)+G_epi(pi); select the smallest G, ties by lowest action index\n(at each decision; compare contingent action tables in outcome-index order).\nInformation uses natural logarithms and coefficient one.\nI(context;Y)=sum_{c,Y} q(c) P(Y|c,pi) log(P(Y|c,pi)/P(Y|pi)).\nUse the joint trajectory information once, or conditional information increments;\nnever sum repeated marginal gains. Expected likelihood entropy alone is not\ninformation gain.\n\nC_rew=(-1,3,0) contains raw utilities, not log-softmax-normalized preferences.\nA center wait costs -1. At cue, absence costs -1 and left_cue_signal costs 0.\nFirst arm arrival gives +3 for reward or -1 otherwise; terminate scoring\nimmediately. Unused horizon steps score zero, with no terminal bonus and no\nrepeated reward from subsequent absorbing-arm observations. Per-step preference\nnormalization would change this variable-length episodic objective.\n\nAnalytic references under the uniform prior follow. Immediate arm choice has U=1;\ncue followed by left after a left signal and right after absence has U=1.7;\na fixed cue→left sequence has U=0.5. Cue information alone is\nlog(2)+0.8 log(0.8)+0.2 log(0.2)=0.192745 nats. An arm's deterministic\nreward outcome reveals context completely, giving log(2)=0.693147 nats for\nboth immediate-arm and complete cue-plus-arm trajectories. Their total scores\nU+I are respectively 1.693147 and 2.393147 (fixed cue→left has score 1.193147).\nThe cue's value is information before commitment, not extra total trajectory\ninformation. These are analytic references, not measured native results;\nacceptance must compare all contingent policy scores to independent enumeration."
    , .time
        [ ⟨"Time", some "t"⟩
        , ⟨"Dynamic", none⟩
        , ⟨"Discrete", none⟩
        , ⟨"ModelTimeHorizon", some "3"⟩ ]
    , .actInfOntologyAnnotation
        [ ⟨"A_loc", "LocationLikelihoodMatrix"⟩
        , ⟨"A_rew", "RewardLikelihoodMatrix"⟩
        , ⟨"B_loc", "LocationTransitionMatrix"⟩
        , ⟨"B_ctx", "ContextTransitionMatrix"⟩
        , ⟨"C_loc", "LocationPreferenceVector"⟩
        , ⟨"C_rew", "RewardPreferenceVector"⟩
        , ⟨"D_loc", "LocationPrior"⟩
        , ⟨"D_ctx", "ContextPrior"⟩
        , ⟨"s_loc", "LocationHiddenState"⟩
        , ⟨"s_ctx", "ContextHiddenState"⟩
        , ⟨"o_loc", "LocationObservation"⟩
        , ⟨"o_rew", "RewardObservation"⟩
        , ⟨"pi", "PolicyVector"⟩
        , ⟨"u", "Action"⟩
        , ⟨"G", "ExpectedFreeEnergy"⟩
        , ⟨"G_epi", "EpistemicValue"⟩
        , ⟨"G_ins", "InstrumentalValue"⟩
        , ⟨"F", "VariationalFreeEnergy"⟩
        , ⟨"t", "Time"⟩ ]
    , .modelParameters
        [ ⟨"execution_contract", "episodic_contingent_v1"⟩
        , ⟨"terminal_locations", "[1, 2]"⟩
        , ⟨"b_tensor_order", "next_state_previous_state_action"⟩
        , ⟨"num_locations", "4"⟩
        , ⟨"num_contexts", "2"⟩
        , ⟨"num_location_obs", "4"⟩
        , ⟨"num_reward_obs", "3"⟩
        , ⟨"num_actions", "4"⟩
        , ⟨"num_timesteps", "3"⟩
        , ⟨"policy_horizon", "2"⟩
        , ⟨"num_modalities", "2"⟩
        , ⟨"num_state_factors", "2"⟩ ]
    , .footer "T-Maze Epistemic Foraging Agent v1 - GNN Representation.\nEpisodic exploration and exploitation with a partial cue and absorbing arms.\nTwo action transitions, contingent second actions, and once-per-episode reward scoring."
    , .signature "Cryptographic signature goes here" ]

theorem tmazeEpistemicDoc_wellFormed : WellFormed tmazeEpistemicDoc := by decide

def tmazeEpistemic_aVal0 : Fin 4 → Fin 4 → ℚ
  | i, j => match i.val, j.val with
    | 0, 0 => 1
    | 0, 1 => 0
    | 0, 2 => 0
    | 0, 3 => 0
    | 1, 0 => 0
    | 1, 1 => 1
    | 1, 2 => 0
    | 1, 3 => 0
    | 2, 0 => 0
    | 2, 1 => 0
    | 2, 2 => 1
    | 2, 3 => 0
    | 3, 0 => 0
    | 3, 1 => 0
    | 3, 2 => 0
    | 3, 3 => 1
    | _, _ => 0

theorem tmazeEpistemic_aVal0_lawful (s : Fin 4) :
    (∀ o : Fin 4, 0 ≤ tmazeEpistemic_aVal0 o s) ∧ ∑ o : Fin 4, tmazeEpistemic_aVal0 o s = 1 := by
  refine ⟨fun o => ?_, ?_⟩
  · fin_cases s <;> fin_cases o <;> norm_num [tmazeEpistemic_aVal0]
  · fin_cases s <;> simp [tmazeEpistemic_aVal0, Fin.sum_univ_four]

def tmazeEpistemic_aVal1 : Fin 3 → Fin 4 → Fin 2 → ℚ
  | i, j, k => match i.val, j.val, k.val with
    | 0, 0, 0 => 1
    | 0, 0, 1 => 1
    | 0, 1, 0 => 0
    | 0, 1, 1 => 1
    | 0, 2, 0 => 1
    | 0, 2, 1 => 0
    | 0, 3, 0 => 1/5
    | 0, 3, 1 => 4/5
    | 1, 0, 0 => 0
    | 1, 0, 1 => 0
    | 1, 1, 0 => 1
    | 1, 1, 1 => 0
    | 1, 2, 0 => 0
    | 1, 2, 1 => 1
    | 1, 3, 0 => 0
    | 1, 3, 1 => 0
    | 2, 0, 0 => 0
    | 2, 0, 1 => 0
    | 2, 1, 0 => 0
    | 2, 1, 1 => 0
    | 2, 2, 0 => 0
    | 2, 2, 1 => 0
    | 2, 3, 0 => 4/5
    | 2, 3, 1 => 1/5
    | _, _, _ => 0

set_option maxHeartbeats 2000000 in
theorem tmazeEpistemic_aVal1_lawful (s0 : Fin 4) (s1 : Fin 2) :
    (∀ o : Fin 3, 0 ≤ tmazeEpistemic_aVal1 o s0 s1) ∧ ∑ o : Fin 3, tmazeEpistemic_aVal1 o s0 s1 = 1 := by
  refine ⟨fun o => ?_, ?_⟩
  · fin_cases s0 <;> fin_cases s1 <;> fin_cases o <;> norm_num [tmazeEpistemic_aVal1]
  · fin_cases s0 <;> fin_cases s1 <;> simp [tmazeEpistemic_aVal1, Fin.sum_univ_three] <;> norm_num

def tmazeEpistemic_bVal0 : Fin 4 → Fin 4 → Fin 4 → ℚ
  | i, j, k => match i.val, j.val, k.val with
    | 0, 0, 0 => 0
    | 0, 0, 1 => 0
    | 0, 0, 2 => 0
    | 0, 0, 3 => 1
    | 0, 1, 0 => 0
    | 0, 1, 1 => 0
    | 0, 1, 2 => 0
    | 0, 1, 3 => 0
    | 0, 2, 0 => 0
    | 0, 2, 1 => 0
    | 0, 2, 2 => 0
    | 0, 2, 3 => 0
    | 0, 3, 0 => 0
    | 0, 3, 1 => 0
    | 0, 3, 2 => 0
    | 0, 3, 3 => 0
    | 1, 0, 0 => 1
    | 1, 0, 1 => 0
    | 1, 0, 2 => 0
    | 1, 0, 3 => 0
    | 1, 1, 0 => 1
    | 1, 1, 1 => 1
    | 1, 1, 2 => 1
    | 1, 1, 3 => 1
    | 1, 2, 0 => 0
    | 1, 2, 1 => 0
    | 1, 2, 2 => 0
    | 1, 2, 3 => 0
    | 1, 3, 0 => 1
    | 1, 3, 1 => 0
    | 1, 3, 2 => 0
    | 1, 3, 3 => 0
    | 2, 0, 0 => 0
    | 2, 0, 1 => 1
    | 2, 0, 2 => 0
    | 2, 0, 3 => 0
    | 2, 1, 0 => 0
    | 2, 1, 1 => 0
    | 2, 1, 2 => 0
    | 2, 1, 3 => 0
    | 2, 2, 0 => 1
    | 2, 2, 1 => 1
    | 2, 2, 2 => 1
    | 2, 2, 3 => 1
    | 2, 3, 0 => 0
    | 2, 3, 1 => 1
    | 2, 3, 2 => 0
    | 2, 3, 3 => 0
    | 3, 0, 0 => 0
    | 3, 0, 1 => 0
    | 3, 0, 2 => 1
    | 3, 0, 3 => 0
    | 3, 1, 0 => 0
    | 3, 1, 1 => 0
    | 3, 1, 2 => 0
    | 3, 1, 3 => 0
    | 3, 2, 0 => 0
    | 3, 2, 1 => 0
    | 3, 2, 2 => 0
    | 3, 2, 3 => 0
    | 3, 3, 0 => 0
    | 3, 3, 1 => 0
    | 3, 3, 2 => 1
    | 3, 3, 3 => 1
    | _, _, _ => 0

set_option maxHeartbeats 2000000 in
theorem tmazeEpistemic_bVal0_lawful (p : Fin 4) (u : Fin 4) :
    (∀ n : Fin 4, 0 ≤ tmazeEpistemic_bVal0 n p u) ∧ ∑ n : Fin 4, tmazeEpistemic_bVal0 n p u = 1 := by
  refine ⟨fun n => ?_, ?_⟩
  · fin_cases p <;> fin_cases u <;> fin_cases n <;> norm_num [tmazeEpistemic_bVal0]
  · fin_cases p <;> fin_cases u <;> simp [tmazeEpistemic_bVal0, Fin.sum_univ_four]

def tmazeEpistemic_dVal0 : Fin 4 → ℚ
  | i => match i.val with
    | 0 => 1
    | 1 => 0
    | 2 => 0
    | 3 => 0
    | _ => 0

theorem tmazeEpistemic_dVal0_lawful :
    (∀ s : Fin 4, 0 ≤ tmazeEpistemic_dVal0 s) ∧ ∑ s : Fin 4, tmazeEpistemic_dVal0 s = 1 := by
  refine ⟨fun s => ?_, ?_⟩
  · fin_cases s <;> norm_num [tmazeEpistemic_dVal0]
  · simp [tmazeEpistemic_dVal0, Fin.sum_univ_four]

def tmazeEpistemic_bVal1 : Fin 2 → Fin 2 → Fin 1 → ℚ
  | i, j, k => match i.val, j.val, k.val with
    | 0, 0, 0 => 1
    | 0, 1, 0 => 0
    | 1, 0, 0 => 0
    | 1, 1, 0 => 1
    | _, _, _ => 0

set_option maxHeartbeats 2000000 in
theorem tmazeEpistemic_bVal1_lawful (p : Fin 2) (u : Fin 1) :
    (∀ n : Fin 2, 0 ≤ tmazeEpistemic_bVal1 n p u) ∧ ∑ n : Fin 2, tmazeEpistemic_bVal1 n p u = 1 := by
  refine ⟨fun n => ?_, ?_⟩
  · fin_cases p <;> fin_cases u <;> fin_cases n <;> norm_num [tmazeEpistemic_bVal1]
  · fin_cases p <;> fin_cases u <;> simp [tmazeEpistemic_bVal1, Fin.sum_univ_two]

def tmazeEpistemic_dVal1 : Fin 2 → ℚ
  | i => match i.val with
    | 0 => 1/2
    | 1 => 1/2
    | _ => 0

theorem tmazeEpistemic_dVal1_lawful :
    (∀ s : Fin 2, 0 ≤ tmazeEpistemic_dVal1 s) ∧ ∑ s : Fin 2, tmazeEpistemic_dVal1 s = 1 := by
  refine ⟨fun s => ?_, ?_⟩
  · fin_cases s <;> norm_num [tmazeEpistemic_dVal1]
  · simp [tmazeEpistemic_dVal1, Fin.sum_univ_two]; norm_num

/-- The factors of `tmazeEpistemic` that each likelihood reads. -/
theorem tmazeEpistemic_hfA0 : tmazeEpistemic.reads (0 : Fin 2) (0 : Fin 2) = true := by decide
theorem tmazeEpistemic_hfA1_0 : tmazeEpistemic.reads (1 : Fin 2) (0 : Fin 2) = true := by decide
theorem tmazeEpistemic_hfA1_1 : tmazeEpistemic.reads (1 : Fin 2) (1 : Fin 2) = true := by decide

def tmazeEpistemicTensors : tmazeEpistemic.Tensors where
  A := fun m o x => match m, o, x with
    | ⟨0, _⟩, o, x => tmazeEpistemic_aVal0 o (x ⟨(0 : Fin 2), tmazeEpistemic_hfA0⟩)
    | ⟨1, _⟩, o, x => tmazeEpistemic_aVal1 o (x ⟨(0 : Fin 2), tmazeEpistemic_hfA1_0⟩) (x ⟨(1 : Fin 2), tmazeEpistemic_hfA1_1⟩)
  B := fun f n p u => match f, n, p, u with
    | ⟨0, _⟩, n, p, u => tmazeEpistemic_bVal0 n p u
    | ⟨1, _⟩, n, p, u => tmazeEpistemic_bVal1 n p u
  C := fun _ _ => 0
  D := fun f s => match f, s with
    | ⟨0, _⟩, s => tmazeEpistemic_dVal0 s
    | ⟨1, _⟩, s => tmazeEpistemic_dVal1 s
  E := fun _ _ => 0

theorem tmazeEpistemicTensors_lawful : tmazeEpistemicTensors.Lawful where
  A := fun m x => match m, x with
    | ⟨0, _⟩, x => tmazeEpistemic_aVal0_lawful (x ⟨(0 : Fin 2), tmazeEpistemic_hfA0⟩)
    | ⟨1, _⟩, x => tmazeEpistemic_aVal1_lawful (x ⟨(0 : Fin 2), tmazeEpistemic_hfA1_0⟩) (x ⟨(1 : Fin 2), tmazeEpistemic_hfA1_1⟩)
  B := fun f p u => match f, p, u with
    | ⟨0, _⟩, p, u => tmazeEpistemic_bVal0_lawful p u
    | ⟨1, _⟩, p, u => tmazeEpistemic_bVal1_lawful p u
  D := fun f => match f with
    | ⟨0, _⟩ => tmazeEpistemic_dVal0_lawful
    | ⟨1, _⟩ => tmazeEpistemic_dVal1_lawful
  E := fun f hf => absurd hf (by fin_cases f <;> decide)

def tmazeEpistemicNaming : tmazeEpistemic.Naming where
  nameA := !["A_loc", "A_rew"]
  nameB := !["B_loc", "B_ctx"]
  nameD := !["D_loc", "D_ctx"]
  nameE := !["", ""]
  axes := ![[(0 : Fin 2)], [(0 : Fin 2), (1 : Fin 2)]]
  action := ![true, true]

theorem tmazeEpistemicBinds :
    BoundDesc.Binds tmazeEpistemicDoc tmazeEpistemicNaming where
  axesRead := by decide
  axesNodup := by decide
  noAction := by decide
  positive := tmazeEpistemic_pos
  declA := by decide
  declB := by decide
  declD := by decide
  declE := by decide
  paramA := by decide
  paramB := by decide
  paramD := by decide
  paramE := by decide
  ontoA := by decide
  ontoB := by decide
  ontoD := by decide
  ontoE := by decide

theorem tmazeEpistemicConforms :
    BoundDesc.FactorizedConforms tmazeEpistemicDoc tmazeEpistemicNaming tmazeEpistemicTensors :=
  tmazeEpistemicBinds.toConforms tmazeEpistemicDoc_wellFormed tmazeEpistemicTensors_lawful

end CategoricalGnn.ManySorted.Factorized.BoundConforms
