## GNNSection
ActInfPOMDP

## GNNVersionAndFlags
GNN v1

## ModelName
Two-phase counterexample for a warming sensor

## ModelAnnotation
A sensor can be cold or warm and report low, medium or high. After the first transition it stays in the second phase. Its second-phase boost command deliberately undercounts the probability of a warm successor for a cold sensor. This file exercises the exact column diagnostic.
The indexed transitions use the axes (index, next state, previous state, action).

## StateSpaceBlock
s[2,type=float]
o[3,type=int]
u[2,type=int]
A[3,2,type=float]
D[2,type=float]
B_t[2,2,2,2,type=float]

## Connections
D>s
s>A
A>o
s>B_t
u>B_t

## InitialParameterization
A=((0.625, 0.125), (0.25, 0.375), (0.125, 0.5))
D=(1, 0)
B_t=((((0.875, 0.5), (0.25, 0.125)), ((0.125, 0.5), (0.75, 0.875))), (((0.75, 0.375), (0.125, 0)), ((0.25, 0.5), (0.875, 1))))

## ModelParameters
num_timesteps: 4
