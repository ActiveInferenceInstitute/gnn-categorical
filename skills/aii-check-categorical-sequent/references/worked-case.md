# Worked case for check a finite categorical sequent

In the residue classes modulo 5, check that every nonzero class has a multiplicative inverse. Enumerate the candidate inverses.

Changing the carrier to the classes modulo 4 produces a counterexample. The class of 2 is nonzero and its products never equal 1.

```pycon
>>> def nonunits(modulus):
...     return [x for x in range(1, modulus) if all(x * y % modulus != 1 for y in range(modulus))]
>>> nonunits(5)
[]
>>> nonunits(4)
[2]
>>> tuple(2 * y % 4 for y in range(4))
(0, 2, 0, 2)

```

This is an original, synthetic exercise. The [pinned public entry point](https://github.com/ActiveInferenceInstitute/gnn-categorical/blob/f8aa7f372328054a85ead23ae86a330e4251f191/docs/claims.md) supplies project context for the method. Execute a native path separately if a claim depends on that path.
