## GNNSection
ActInfPOMDP

## GNNVersionAndFlags
GNN v1

## ModelName
Work lamp under three power modes

## ModelAnnotation
The hidden lamp state is dark or lit. A power controller selects standby, mains or battery. A command selects idle or switch. Each mode supplies a stochastic transition kernel.
The indexed transitions use the axes (index, next state, previous state, action).

## StateSpaceBlock
s[2,type=float]
o[2,type=int]
u[2,type=int]
A[2,2,type=float]
D[2,type=float]
B_regime[3,2,2,2,type=float]

## Connections
D>s
s>A
A>o
s>B_regime
u>B_regime

## InitialParameterization
A=((0.875, 0.125), (0.125, 0.875))
D=(0.75, 0.25)
B_regime=((((1, 0), (0.75, 0.25)), ((0, 1), (0.25, 0.75))), (((0.875, 0.125), (0.625, 0.375)), ((0.125, 0.875), (0.375, 0.625))), (((0.625, 0.375), (0.25, 0.75)), ((0.375, 0.625), (0.75, 0.25))))

## ModelParameters
num_timesteps: 5
b_regime_schedule: 2,0,1,2,1
