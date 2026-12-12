"""Static two-level hierarchical pushout presentations.

This module implements the tractable static cross-level prior link scoped in
``docs/scope_extensions.md`` Section 1 (the ``D_level1 = A_level2 · D_level2`` coupling of
``hierarchical/hierarchical_pomdp.md``):

* **Shared coupling subtheory.** The arithmetic signature together with a finite coupling
  sort ``Z`` (the upper-level context sort) and its named element constants.
* **Upper-level theory.** Adds the upper-level prior ``D_upper : Z → R`` and its law
  sequents (non-negativity and unit sum over ``Z``).
* **Lower-level theory.** Adds lower-level state sort ``S``, outcome sort ``O``,
  conditioned prior kernel ``D_cond : S × Z → R`` (a column-stochastic map from upper
  context to lower state), and lower likelihood ``A_lower : O × S → R``, with their law
  sequents.
* **Pushout presentation.** Glues the upper- and lower-level theories along the shared
  coupling subtheory using :func:`categorical_gnn.morphisms.pushout`.
* **Composed evaluation translations.** Translates the theory of a law on ``S`` via the
  defined marginal prior term ``D̄₁(s) := Σ_z D_cond(s, z) · D_upper(z)``, and translates
  the theory of a law on ``O`` via ``p(o) := Σ_s A_lower(o, s) · D̄₁(s)``. Both are
  polynomial terms over any finite commutative semiring.

Scope. Every check here is ``instance-checked`` over exact rationals or small finite
modular arithmetics. Block-length filtering, state resets across blocks, multi-timescale
clocks, and unnormalized affine belief-to-preference maps (``temporal_hierarchy.md``) are
outside this static pushout presentation (see ``docs/scope_extensions.md``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from .arithmetic import ARITHMETIC, Arithmetic, R, decimal_rationals
from .logic import (
    TOP,
    App,
    Operation,
    Pred,
    Sequent,
    Signature,
    Term,
    Theory,
    Var,
)
from .morphisms import Interpretation, inclusion, pushout
from .structures import Element, Structure

Z_SORT = "Z"
S_SORT = "S"
O_SORT = "O"


class HierarchicalError(ValueError):
    """A two-level hierarchical shape or tensor assignment is invalid."""


@dataclass(frozen=True)
class TwoLevelShape:
    """Sizes of a static two-level hierarchical presentation."""

    n_context: int
    n_state: int
    n_obs: int

    def __post_init__(self) -> None:
        if self.n_context < 1 or self.n_state < 1 or self.n_obs < 1:
            raise HierarchicalError("context, state, and observation sizes must be positive")


def _const_name(sort: str, index: int) -> str:
    return f"{sort}_{index}"


def _sum_terms(terms: Sequence[Term]) -> Term:
    if not terms:
        return App("zero", ())
    acc = terms[0]
    for term in terms[1:]:
        acc = App("add", (acc, term))
    return acc


def _const_ops(sort: str, size: int) -> tuple[Operation, ...]:
    return tuple(Operation(_const_name(sort, i), (), sort) for i in range(size))


def shared_coupling_theory(shape: TwoLevelShape) -> Theory:
    """Shared subtheory: arithmetic signature plus the coupling sort ``Z`` and its constants."""
    sig = Signature(
        (*ARITHMETIC.sorts, Z_SORT),
        (*ARITHMETIC.operations, *_const_ops(Z_SORT, shape.n_context)),
        ARITHMETIC.predicates,
    )
    return Theory("hierarchical_shared", sig, ())


def upper_level_theory(shape: TwoLevelShape) -> Theory:
    """Upper-level theory over the coupling sort ``Z`` with prior ``D_upper : Z → R``."""
    shared = shared_coupling_theory(shape)
    z = Var("z", Z_SORT)
    d_sum = _sum_terms(
        [App("D_upper", (App(_const_name(Z_SORT, k), ()),)) for k in range(shape.n_context)]
    )
    return shared.extend(
        "upper_level",
        operations=(Operation("D_upper", (Z_SORT,), R),),
        sequents=(
            Sequent((z,), TOP, Pred("nonneg", (App("D_upper", (z,)),)), "nonneg:D_upper"),
            Sequent((), TOP, Pred("unit", (d_sum,)), "unit:D_upper"),
        ),
    )


def lower_level_theory(shape: TwoLevelShape) -> Theory:
    """Lower-level theory with conditioned prior ``D_cond`` and likelihood ``A_lower``."""
    shared = shared_coupling_theory(shape)
    s = Var("s", S_SORT)
    o = Var("o", O_SORT)
    z = Var("z", Z_SORT)
    d_cond_sum = _sum_terms(
        [App("D_cond", (App(_const_name(S_SORT, i), ()), z)) for i in range(shape.n_state)]
    )
    a_sum = _sum_terms(
        [App("A_lower", (App(_const_name(O_SORT, j), ()), s)) for j in range(shape.n_obs)]
    )
    return shared.extend(
        "lower_level",
        sorts=(S_SORT, O_SORT),
        operations=(
            *_const_ops(S_SORT, shape.n_state),
            *_const_ops(O_SORT, shape.n_obs),
            Operation("D_cond", (S_SORT, Z_SORT), R),
            Operation("A_lower", (O_SORT, S_SORT), R),
        ),
        sequents=(
            Sequent(
                (s, z),
                TOP,
                Pred("nonneg", (App("D_cond", (s, z)),)),
                "nonneg:D_cond",
            ),
            Sequent((z,), TOP, Pred("unit", (d_cond_sum,)), "unit:D_cond"),
            Sequent(
                (o, s),
                TOP,
                Pred("nonneg", (App("A_lower", (o, s)),)),
                "nonneg:A_lower",
            ),
            Sequent((s,), TOP, Pred("unit", (a_sum,)), "unit:A_lower"),
        ),
    )


def hierarchical_pushout_theory(shape: TwoLevelShape) -> Theory:
    """Glue upper- and lower-level theories along the shared coupling sort via ``pushout``."""
    return pushout(
        "hierarchical_two_level",
        upper_level_theory(shape),
        lower_level_theory(shape),
        shared_coupling_theory(shape),
    )


def law_theory(sort: str, size: int, name: str = "law") -> Theory:
    """Theory of a probability law ``p : sort → R`` over a finite index sort."""
    sig = Signature(
        (*ARITHMETIC.sorts, sort),
        (*ARITHMETIC.operations, *_const_ops(sort, size), Operation("p", (sort,), R)),
        ARITHMETIC.predicates,
    )
    v = Var("v", sort)
    total = _sum_terms([App("p", (App(_const_name(sort, i), ()),)) for i in range(size)])
    return Theory(
        name,
        sig,
        (
            Sequent((v,), TOP, Pred("nonneg", (App("p", (v,)),)), "nonneg:p"),
            Sequent((), TOP, Pred("unit", (total,)), "unit:p"),
        ),
    )


def marginal_prior_interpretation(shape: TwoLevelShape) -> Interpretation:
    """Polynomial translation sending ``p(s)`` to ``Σ_z D_cond(s, z) · D_upper(z)``."""
    target = hierarchical_pushout_theory(shape)
    source = law_theory(S_SORT, shape.n_state, name="lower_marginal_prior")
    s = Var("s", S_SORT)
    terms = [
        App(
            "mul",
            (
                App("D_cond", (s, App(_const_name(Z_SORT, k), ()))),
                App("D_upper", (App(_const_name(Z_SORT, k), ()),)),
            ),
        )
        for k in range(shape.n_context)
    ]
    return Interpretation(source, target, operations={"p": ((s,), _sum_terms(terms))})


def composed_prediction_interpretation(shape: TwoLevelShape) -> Interpretation:
    """Polynomial translation sending ``p(o)`` to ``Σ_s A_lower(o, s) · D̄₁(s)``."""
    target = hierarchical_pushout_theory(shape)
    source = law_theory(O_SORT, shape.n_obs, name="lower_predicted_outcome")
    o = Var("o", O_SORT)
    s_terms: list[Term] = []
    for i in range(shape.n_state):
        s_const = App(_const_name(S_SORT, i), ())
        d_bar_i = _sum_terms(
            [
                App(
                    "mul",
                    (
                        App("D_cond", (s_const, App(_const_name(Z_SORT, k), ()))),
                        App("D_upper", (App(_const_name(Z_SORT, k), ()),)),
                    ),
                )
                for k in range(shape.n_context)
            ]
        )
        s_terms.append(App("mul", (App("A_lower", (o, s_const)), d_bar_i)))
    return Interpretation(source, target, operations={"p": ((o,), _sum_terms(s_terms))})


def hierarchical_structure(
    shape: TwoLevelShape,
    arithmetic: Arithmetic,
    *,
    d_upper: Sequence[Element],
    d_cond: Sequence[Sequence[Element]],
    a_lower: Sequence[Sequence[Element]],
) -> Structure:
    """Build a structure for ``hierarchical_pushout_theory(shape)`` from explicit tables."""
    if len(d_upper) != shape.n_context:
        raise HierarchicalError(f"d_upper length {len(d_upper)} != n_context {shape.n_context}")
    if len(d_cond) != shape.n_state or any(len(row) != shape.n_context for row in d_cond):
        raise HierarchicalError(f"d_cond must have shape ({shape.n_state}, {shape.n_context})")
    if len(a_lower) != shape.n_obs or any(len(row) != shape.n_state for row in a_lower):
        raise HierarchicalError(f"a_lower must have shape ({shape.n_obs}, {shape.n_state})")

    theory = hierarchical_pushout_theory(shape)
    arith_struct = arithmetic.structure()
    ops: dict[str, Any] = dict(arith_struct.operations)
    for sort, size in (
        (Z_SORT, shape.n_context),
        (S_SORT, shape.n_state),
        (O_SORT, shape.n_obs),
    ):
        for idx in range(size):
            ops[_const_name(sort, idx)] = lambda _args, val=idx: val

    d_upper_t = tuple(d_upper)
    d_cond_t = tuple(tuple(row) for row in d_cond)
    a_lower_t = tuple(tuple(row) for row in a_lower)
    ops["D_upper"] = lambda args: d_upper_t[int(args[0])]
    ops["D_cond"] = lambda args: d_cond_t[int(args[0])][int(args[1])]
    ops["A_lower"] = lambda args: a_lower_t[int(args[0])][int(args[1])]

    return Structure(
        theory.signature,
        {
            R: arithmetic.carrier,
            Z_SORT: tuple(range(shape.n_context)),
            S_SORT: tuple(range(shape.n_state)),
            O_SORT: tuple(range(shape.n_obs)),
        },
        ops,
        dict(arith_struct.predicates),
    )


def evaluate_two_level(
    shape: TwoLevelShape,
    arithmetic: Arithmetic,
    *,
    d_upper: Sequence[Element],
    d_cond: Sequence[Sequence[Element]],
    a_lower: Sequence[Sequence[Element]],
) -> dict[str, Any]:
    """Check pushout amalgamation and both composed evaluation reducts on one assignment."""
    push = hierarchical_pushout_theory(shape)
    upper = upper_level_theory(shape)
    lower = lower_level_theory(shape)
    shared = shared_coupling_theory(shape)

    struct = hierarchical_structure(
        shape, arithmetic, d_upper=d_upper, d_cond=d_cond, a_lower=a_lower
    )
    upper_reduct = inclusion(upper, push).reduct(struct)
    lower_reduct = inclusion(lower, push).reduct(struct)
    shared_from_upper = inclusion(shared, upper).reduct(upper_reduct)
    shared_from_lower = inclusion(shared, lower).reduct(lower_reduct)
    shared_agree = shared_from_upper.carriers[Z_SORT] == shared_from_lower.carriers[Z_SORT]

    is_push_model = struct.is_model(push)
    is_amalgam_model = upper_reduct.is_model(upper) and lower_reduct.is_model(lower)

    prior_interp = marginal_prior_interpretation(shape)
    pred_interp = composed_prediction_interpretation(shape)
    prior_reduct = prior_interp.reduct(struct)
    pred_reduct = pred_interp.reduct(struct)

    marginal_prior = tuple(prior_reduct.apply("p", (i,)) for i in range(shape.n_state))
    predicted_obs = tuple(pred_reduct.apply("p", (j,)) for j in range(shape.n_obs))

    # Direct matrix-product reference using the same arithmetic operations.
    def _arith_sum(vals: Sequence[Element]) -> Element:
        acc = vals[0]
        for val in vals[1:]:
            acc = arithmetic.add(acc, val)
        return acc

    ref_prior = tuple(
        _arith_sum([arithmetic.mul(d_cond[i][k], d_upper[k]) for k in range(shape.n_context)])
        for i in range(shape.n_state)
    )
    ref_obs = tuple(
        _arith_sum([arithmetic.mul(a_lower[j][i], ref_prior[i]) for i in range(shape.n_state)])
        for j in range(shape.n_obs)
    )

    return {
        "is_pushout_model": is_push_model,
        "is_amalgam_model": is_amalgam_model,
        "amalgam_iff_holds": is_push_model == is_amalgam_model and shared_agree,
        "marginal_prior": marginal_prior,
        "predicted_obs": predicted_obs,
        "marginal_prior_is_law": prior_reduct.is_model(prior_interp.source),
        "predicted_obs_is_law": pred_reduct.is_model(pred_interp.source),
        "prior_unpreserved": [s.name for s in prior_interp.unpreserved(struct)],
        "prediction_unpreserved": [s.name for s in pred_interp.unpreserved(struct)],
        "matches_matrix_product": marginal_prior == ref_prior and predicted_obs == ref_obs,
    }


def hierarchical_pomdp_static_exemplar() -> Mapping[str, Any]:
    """Static prior link ``D_level1 = A_level2 · D_level2`` from ``hierarchical_pomdp.md``."""
    shape = TwoLevelShape(n_context=2, n_state=4, n_obs=4)
    d_upper = (Fraction(1, 2), Fraction(1, 2))
    # A_level2[4, 2] maps 2 contexts to 4 lower-level states (each column sums to 1).
    d_cond = (
        (Fraction(7, 10), Fraction(1, 10)),
        (Fraction(1, 10), Fraction(1, 10)),
        (Fraction(1, 10), Fraction(7, 10)),
        (Fraction(1, 10), Fraction(1, 10)),
    )
    a_lower = (
        (Fraction(85, 100), Fraction(5, 100), Fraction(5, 100), Fraction(5, 100)),
        (Fraction(5, 100), Fraction(85, 100), Fraction(5, 100), Fraction(5, 100)),
        (Fraction(5, 100), Fraction(5, 100), Fraction(85, 100), Fraction(5, 100)),
        (Fraction(5, 100), Fraction(5, 100), Fraction(5, 100), Fraction(85, 100)),
    )
    return evaluate_two_level(
        shape,
        decimal_rationals(),
        d_upper=d_upper,
        d_cond=d_cond,
        a_lower=a_lower,
    )


__all__ = [
    "HierarchicalError",
    "O_SORT",
    "S_SORT",
    "TwoLevelShape",
    "Z_SORT",
    "composed_prediction_interpretation",
    "evaluate_two_level",
    "hierarchical_pomdp_static_exemplar",
    "hierarchical_pushout_theory",
    "hierarchical_structure",
    "law_theory",
    "lower_level_theory",
    "marginal_prior_interpretation",
    "shared_coupling_theory",
    "upper_level_theory",
]
