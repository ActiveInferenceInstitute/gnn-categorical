# GNN Example: Tied Transition
# GNN Version: 1.0
# Written by categorical_gnn.gnn_export; every number is a decimal that reads back exactly.

## GNNSection
ActInfPOMDP

## GNNVersionAndFlags
GNN v1

## ModelName
Tied Transition

## ModelAnnotation
Discrete generative model written by categorical_gnn:
- 2 outcomes and 2 hidden states.
- 2 actions.
- Tensors: A, B, D.
- B is stored in the order next_state_previous_state_action.

## StateSpaceBlock
A[2,2,type=float]   # Likelihood matrix: A[outcome, state]
B[2,2,2,type=float]   # Transition matrix: B[next_state, previous_state, actions]
D[2,type=float]   # Prior over hidden states
s[2,1,type=float]   # Hidden state
s_prime[2,1,type=float]   # Next hidden state
o[2,1,type=int]   # Observation
u[1,type=int]   # Action taken
t[1,type=int]   # Discrete time step

## Connections
D>s
s-A
A-o
s>s_prime
s-B
B>u
u>s_prime

## InitialParameterization
# A
A={
  (1.0, 0.0),
  (0.0, 1.0)
}

# B: stored as next_state_previous_state_action
# rows are next states, columns are previous states.
B={
  ((1.0, 1.0), (0.5, 0.5)),
  ((0.0, 0.0), (0.5, 0.5))
}

# D
D={(0.5, 0.5)}

## Equations
# No equations are written: the tensors above are the whole specification.

## Time
Time=t
Dynamic
Discrete
ModelTimeHorizon=Unbounded

## ActInfOntologyAnnotation
A=LikelihoodMatrix
B=TransitionMatrix
D=PriorOverHiddenStates
s=HiddenState
o=Observation
t=Time
s_prime=NextHiddenState
u=Action

## ModelParameters
num_hidden_states: 2
num_obs: 2
num_actions: 2
num_timesteps: 10
b_tensor_order: next_state_previous_state_action

## Tying
# The transition does not depend on the action.
B[0,0,0] = B[0,0,1]
B[0,1,0] = B[0,1,1]
B[1,0,0] = B[1,0,1]
B[1,1,0] = B[1,1,1]
# The likelihood never reports one state as the other.
A[0,1] = A[1,0] = 0.0

## Footer
Tied Transition - GNN representation written by categorical_gnn.

## Signature
Cryptographic signature goes here
