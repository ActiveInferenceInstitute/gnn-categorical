"""Bayesian inversion as a translation of theories.

Prediction is the reduct along a translation that sends a function symbol to a defined
term (:meth:`categorical_gnn.generative.GenerativeTheories.evaluation`). Inversion is the
posterior ``post(s) = A(o, s) · D(s) / Σ_s' A(o, s') · D(s')`` for an observed outcome
``o``. The signature of arithmetic has no division, and division is partial, so the
posterior is not a term. It is still definable, as a relation. Cross-multiplying Bayes'
rule gives a formula with no division:

    ``post(s, r)``  is sent to  ``r · (A(o, s_1) · D(s_1) + ... ) = A(o, s) · D(s)``.

:func:`posterior_theory` is the theory of a posterior as a relation: ``post`` relates each
state to exactly one value, the values are non-negative, and they sum to a unit.
:func:`inversion` is the translation above. Whether it sends the sequents of the posterior
theory to consequences of the stochastic theory depends on the arithmetic and on the
evidence ``Σ_s' A(o, s') · D(s')``:

* when the evidence has a multiplicative inverse, each state has exactly one posterior
  value, and over a field with every value non-negative the values sum to one;
* when the evidence is zero, every value satisfies the formula for a state whose joint
  mass is zero, so ``post`` is not single-valued;
* when the evidence is a zero divisor, some state can have no posterior value.

So inversion is a translation of theories that is an interpretation only after the
stochastic theory is extended by the hypothesis that the evidence is invertible, which a
coherent sequent can state as ``⊤ ⊢ ∃ r. r · evidence = one``. :func:`report` decides the
translated sequents in one model and :func:`field_check` lists every model over a small
arithmetic. Deciding ``∃ r`` means listing the values, so both need a finite arithmetic.

Over the rationals the values cannot be listed, so uniqueness for an invertible evidence
is not checked by listing: it is the Lean theorem ``inversion_field_iff`` of
``lean/CategoricalGnn/Inversion.lean``, which also proves the finite statement
(``inversion_iff``). :func:`rational_posterior` computes the posterior by division when
the evidence is not zero and checks, by evaluating the translated formula, that each
value satisfies it (``uniqueness == "unique"``). When the evidence is zero, non-negative
masses force every mass to be zero (``uniqueness == "every"``), ``post`` relates every
state to every value, and the translated sequents follow without listing: totality and
the choice of a unit sum hold, and single-valuedness and non-negativity fail, since more
than one value, and a negative one, relate to every state. A mass that is not zero while
the evidence is still zero (``uniqueness == "none"``) needs a negative mass and is
reported as an inconsistency, not interpreted as a case the theory predicts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from itertools import product
from typing import Any

from .arithmetic import ARITHMETIC, Arithmetic, R
from .generative import OUTCOME, STATE, GenerativeTheories, Tensor, exact, fold_add
from .hardcode import constant_operations, hard_coding_sequents
from .logic import (
    TOP,
    And,
    App,
    Eq,
    Exists,
    Formula,
    Pred,
    Predicate,
    Sequent,
    Term,
    Theory,
    Var,
)
from .morphisms import Interpretation


class InversionError(ValueError):
    """The posterior theory or the inversion translation cannot be built."""


def _require(theories: GenerativeTheories) -> None:
    if not theories.arithmetic.finite:
        raise InversionError(
            "the posterior theory quantifies over values, so it needs a finite arithmetic"
        )
    theories.shape.parameter("A")
    theories.shape.parameter("D")


def posterior_theory(theories: GenerativeTheories) -> Theory:
    """The theory of a posterior on states, with the posterior as a relation.

    Sorts ``S`` and ``R`` with their hard coding, a predicate ``post(s, r)``, and four
    sequents: ``post`` is single-valued, ``post`` is total, posterior values are
    non-negative, and for some choice of one value for each state the values sum to a
    unit, with the sum folded from the left in index order.
    """
    _require(theories)
    signature = ARITHMETIC.extend(sorts=(STATE,))
    states = theories.shape.indices(STATE)
    base = theories.arithmetic.structure().expand(signature, carriers={STATE: states})
    s, r, other = Var("s", STATE), Var("r", R), Var("r2", R)
    values = [Var(f"r{i}", R) for i in range(len(states))]
    chosen: Formula = And(
        (
            *(Pred("post", (theories.index(STATE, i), value)) for i, value in enumerate(values)),
            Pred("unit", (fold_add(values),)),
        )
    )
    for value in reversed(values):
        chosen = Exists(value, chosen)
    return Theory("Posterior", signature).extend(
        "Posterior",
        operations=constant_operations(base, (STATE, R)),
        predicates=[Predicate("post", (STATE, R))],
        sequents=[
            *hard_coding_sequents(base, (STATE, R)),
            Sequent(
                (s, r, other),
                And((Pred("post", (s, r)), Pred("post", (s, other)))),
                Eq(r, other),
                "post:single",
            ),
            Sequent((s,), TOP, Exists(r, Pred("post", (s, r))), "post:total"),
            Sequent((s, r), Pred("post", (s, r)), Pred("nonneg", (r,)), "post:nonneg"),
            Sequent((), TOP, chosen, "post:unit"),
        ],
    )


def evidence(theories: GenerativeTheories, outcome: int) -> Term:
    """The term ``A(o, s_1) · D(s_1) + ...`` for one outcome, folded from the left."""
    theories.shape.parameter("A")
    theories.shape.parameter("D")
    if not 0 <= outcome < theories.shape.sizes[OUTCOME]:
        raise InversionError(f"there is no outcome {outcome}")
    o = theories.index(OUTCOME, outcome)
    return fold_add(
        [
            App(
                "mul",
                (App("A", (o, theories.index(STATE, i))), App("D", (theories.index(STATE, i),))),
            )
            for i in range(theories.shape.sizes[STATE])
        ]
    )


def inversion(theories: GenerativeTheories, outcome: int) -> Interpretation:
    """The translation of the posterior theory into the stochastic theory, for one outcome.

    It is the identity on the shared symbols and sends ``post(s, r)`` to
    ``r · evidence = A(o, s) · D(s)``.
    """
    total = evidence(theories, outcome)
    s, r = Var("s", STATE), Var("r", R)
    o = theories.index(OUTCOME, outcome)
    joint = App("mul", (App("A", (o, s)), App("D", (s,))))
    return Interpretation(
        posterior_theory(theories),
        theories.stochastic,
        predicates={"post": ((s, r), Eq(App("mul", (r, total)), joint))},
    )


def invertible(theories: GenerativeTheories, outcome: int) -> Sequent:
    """The coherent sequent ``⊤ ⊢ ∃ r. r · evidence = one`` for one outcome."""
    r = Var("r", R)
    return Sequent(
        (),
        TOP,
        Exists(r, Eq(App("mul", (r, evidence(theories, outcome))), App("one", ()))),
        "evidence:invertible",
    )


def report(
    theories: GenerativeTheories, tensors: Mapping[str, Tensor], outcome: int
) -> dict[str, Any]:
    """Decide the translated posterior sequents in the model of one tensor assignment.

    ``evidence`` is the value of the evidence term. ``invertible`` says whether the model
    satisfies :func:`invertible`. ``unpreserved`` names the sequents of the posterior
    theory whose translations fail. ``posterior`` gives, for each state, the values the
    translated relation holds of.
    """
    translation = inversion(theories, outcome)
    model = theories.model(tensors)
    reduct = translation.reduct(model)
    values = theories.base.elements(R)
    return {
        "evidence": model.evaluate(evidence(theories, outcome), {}),
        "invertible": model.satisfies(invertible(theories, outcome)),
        "unpreserved": [sequent.name for sequent in translation.unpreserved(model)],
        "posterior": {
            state: [value for value in values if reduct.holds("post", (state, value))]
            for state in theories.shape.indices(STATE)
        },
    }


def field_check(arithmetic: Arithmetic, shape_tensors: Mapping[str, Tensor]) -> dict[str, int]:
    """List every stochastic model of a shape over a finite arithmetic and invert each.

    For each stochastic model and each outcome the result counts the cases by whether
    the evidence is invertible and whether every translated sequent holds.
    ``invertible_preserved`` and ``not_invertible_failed`` are the cases that agree with
    "the translation preserves the posterior theory exactly when the evidence is
    invertible". The other two counts are the exceptions.
    """
    from .generative import shape_of

    theories = GenerativeTheories(shape_of(shape_tensors), exact(arithmetic))
    counts = {
        "models": 0,
        "cases": 0,
        "invertible_preserved": 0,
        "invertible_failed": 0,
        "not_invertible_preserved": 0,
        "not_invertible_failed": 0,
    }
    for tensors in theories.enumerate_architecture():
        if not theories.model(tensors).is_model(theories.stochastic):
            continue
        counts["models"] += 1
        for outcome in range(theories.shape.sizes[OUTCOME]):
            result = report(theories, tensors, outcome)
            counts["cases"] += 1
            key = ("invertible" if result["invertible"] else "not_invertible") + (
                "_failed" if result["unpreserved"] else "_preserved"
            )
            counts[key] += 1
    return counts


def _zero_evidence_result(joint: Mapping[Any, Fraction]) -> dict[str, Any]:
    """Classify a zero-evidence case by the translated relation ``r · 0 = mass(s)``.

    This relates every ``r`` to a state whose mass is zero and no ``r`` to one whose mass
    is not, so ``post:single`` and ``post:nonneg`` hold exactly when no state has a zero
    mass (the sequent is vacuously true), and ``post:total`` and ``post:unit`` hold
    exactly when every state does. With non-negative masses the evidence (their sum) is
    zero only when every mass is, which is ``uniqueness == "every"``. Some mass not zero
    while the evidence is still zero needs a negative mass, which cannot happen for a
    lawful tensor assignment: ``uniqueness == "none"`` reports that as an inconsistency.
    """
    zero_states = [state for state, mass in joint.items() if mass == 0]
    nonzero_states = [state for state, mass in joint.items() if mass != 0]
    return {
        "uniqueness": "every" if not nonzero_states else "none",
        "inconsistent": bool(nonzero_states),
        "solvable": {state: mass == 0 for state, mass in joint.items()},
        "sequents": {
            "post:single": not zero_states,
            "post:nonneg": not zero_states,
            "post:total": not nonzero_states,
            "post:unit": not nonzero_states,
        },
    }


def rational_posterior(
    theories: GenerativeTheories, tensors: Mapping[str, Tensor], outcome: int
) -> dict[str, Any]:
    """The posterior of one outcome over the exact rationals, by division.

    ``evidence`` is the value of the evidence term. When it is zero, ``defined`` is
    false, ``uniqueness`` is ``"every"`` or ``"none"`` and ``solvable``, ``inconsistent``
    and ``sequents`` are those of :func:`_zero_evidence_result`. Otherwise ``uniqueness``
    is ``"unique"``, ``posterior`` gives the joint mass of each state divided by the
    evidence, ``witnessed`` says that each of these values satisfies the translated
    formula ``r · evidence = A(o, s) · D(s)`` when the formula is evaluated in the model,
    ``nonneg`` that they are all non-negative, and ``unit`` that they sum to one.
    """
    total = evidence(theories, outcome)
    model = theories.model(tensors)
    amount = model.evaluate(total, {})
    if not isinstance(amount, Fraction):
        raise InversionError("the posterior by division needs the exact rationals")
    s, r = Var("s", STATE), Var("r", R)
    o = theories.index(OUTCOME, outcome)
    joint_term = App("mul", (App("A", (o, s)), App("D", (s,))))
    left = App("mul", (r, total))
    states = theories.shape.indices(STATE)
    joint: dict[Any, Fraction] = {}
    for state in states:
        mass = model.evaluate(joint_term, {s: state})
        if not isinstance(mass, Fraction):
            raise InversionError("the posterior by division needs the exact rationals")
        joint[state] = mass
    if amount == 0:
        return {"evidence": amount, "defined": False, **_zero_evidence_result(joint)}
    posterior = {state: joint[state] / amount for state in states}
    return {
        "evidence": amount,
        "defined": True,
        "uniqueness": "unique",
        "posterior": posterior,
        "witnessed": all(
            model.evaluate(left, {s: state, r: posterior[state]}) == joint[state]
            for state in states
        ),
        "nonneg": all(value >= 0 for value in posterior.values()),
        "unit": sum(posterior.values(), Fraction(0)) == 1,
    }


# Several state factors ---------------------------------------------------------------


def _likelihood(theories: GenerativeTheories, likelihood: str) -> tuple[str, tuple[str, ...]]:
    """The outcome sort and the state sorts of a likelihood, each with one prior."""
    tensor = theories.shape.parameter(likelihood)
    if tensor.law_axis != 0 or len(tensor.axes) < 2:
        raise InversionError(f"{likelihood} is not a likelihood with an outcome axis first")
    states = tensor.axes[1:]
    if len(set(states)) != len(states):
        raise InversionError(f"{likelihood} lists a state sort twice")
    for sort in states:
        theories.prior_of(sort)
    return tensor.axes[0], states


def _joint_mass(
    theories: GenerativeTheories, likelihood: str, o: Term, cell: Sequence[Term]
) -> Term:
    """``L(o, s_1, ..., s_k) · D_1(s_1) · ... · D_k(s_k)``, nested from the left."""
    _outcome, states = _likelihood(theories, likelihood)
    term: Term = App(likelihood, (o, *cell))
    for sort, index in zip(states, cell, strict=True):
        term = App("mul", (term, App(theories.prior_of(sort).name, (index,))))
    return term


def _cells(theories: GenerativeTheories, states: Sequence[str]) -> list[tuple[int, ...]]:
    return list(product(*(range(theories.shape.sizes[sort]) for sort in states)))


def joint_evidence(theories: GenerativeTheories, likelihood: str, outcome: int) -> Term:
    """The evidence of one outcome through a likelihood over several state factors.

    It is the sum over joint states of the likelihood entry times the priors of the
    factors, folded from the left in row-major order: the predicted value of
    :meth:`~categorical_gnn.generative.GenerativeTheories.evaluation_of` at the outcome.
    """
    out_sort, states = _likelihood(theories, likelihood)
    if not 0 <= outcome < theories.shape.sizes[out_sort]:
        raise InversionError(f"there is no outcome {outcome}")
    o = theories.index(out_sort, outcome)
    return fold_add(
        [
            _joint_mass(
                theories,
                likelihood,
                o,
                [theories.index(sort, i) for sort, i in zip(states, cell, strict=True)],
            )
            for cell in _cells(theories, states)
        ]
    )


def _relation_theory(
    theories: GenerativeTheories, name: str, sorts: tuple[str, ...]
) -> tuple[Theory, tuple[Var, ...], Var]:
    """The theory of a relation ``post(s_1, ..., s_k, r)`` that is a law on the tuples.

    A pure function of ``(theories, name, sorts)``, memoized on ``theories`` since
    every case of the same likelihood and factor rebuilds the identical theory.
    """
    cache_key = (name, sorts)
    cached: tuple[Theory, tuple[Var, ...], Var] | None = theories._theory_cache.get(cache_key)
    if cached is not None:
        return cached
    if not theories.arithmetic.finite:
        raise InversionError(
            "the posterior theory quantifies over values, so it needs a finite arithmetic"
        )
    signature = ARITHMETIC.extend(sorts=sorts)
    carriers = {sort: theories.shape.indices(sort) for sort in sorts}
    base = theories.arithmetic.structure().expand(signature, carriers=carriers)
    variables = tuple(Var(f"s{i}", sort) for i, sort in enumerate(sorts))
    r, other = Var("r", R), Var("r2", R)
    cells = _cells(theories, sorts)
    values = [Var(f"r{i}", R) for i in range(len(cells))]
    chosen: Formula = And(
        (
            *(
                Pred(
                    "post",
                    (*(theories.index(sort, i) for sort, i in zip(sorts, cell, strict=True)), v),
                )
                for cell, v in zip(cells, values, strict=True)
            ),
            Pred("unit", (fold_add(values),)),
        )
    )
    for value in reversed(values):
        chosen = Exists(value, chosen)
    theory = Theory(name, signature).extend(
        name,
        operations=constant_operations(base, (*sorts, R)),
        predicates=[Predicate("post", (*sorts, R))],
        sequents=[
            *hard_coding_sequents(base, (*sorts, R)),
            Sequent(
                (*variables, r, other),
                And((Pred("post", (*variables, r)), Pred("post", (*variables, other)))),
                Eq(r, other),
                "post:single",
            ),
            Sequent(variables, TOP, Exists(r, Pred("post", (*variables, r))), "post:total"),
            Sequent(
                (*variables, r), Pred("post", (*variables, r)), Pred("nonneg", (r,)), "post:nonneg"
            ),
            Sequent((), TOP, chosen, "post:unit"),
        ],
    )
    result = (theory, variables, r)
    theories._theory_cache[cache_key] = result
    return result


def joint_inversion(theories: GenerativeTheories, likelihood: str, outcome: int) -> Interpretation:
    """The inversion translation for a likelihood over several state factors.

    The posterior is a relation on joint states: ``post(s_1, ..., s_k, r)`` is sent to
    ``r · e = L(o, s_1, ..., s_k) · D_1(s_1) · ... · D_k(s_k)`` with ``e`` the evidence
    of :func:`joint_evidence`. With one state factor this is :func:`inversion`.
    """
    out_sort, states = _likelihood(theories, likelihood)
    total = joint_evidence(theories, likelihood, outcome)
    source, variables, r = _relation_theory(theories, f"Posterior({likelihood})", states)
    o = theories.index(out_sort, outcome)
    joint = _joint_mass(theories, likelihood, o, variables)
    return Interpretation(
        source,
        theories.stochastic,
        predicates={"post": ((*variables, r), Eq(App("mul", (r, total)), joint))},
    )


def _marginal_mass(
    theories: GenerativeTheories, likelihood: str, o: Term, factor: str, state: Term
) -> Term:
    """The joint masses summed over the states of the other factors, folded from the left."""
    _outcome, states = _likelihood(theories, likelihood)
    others = [sort for sort in states if sort != factor]
    summands = []
    for cell in _cells(theories, others):
        fixed = dict(zip(others, cell, strict=True))
        summands.append(
            _joint_mass(
                theories,
                likelihood,
                o,
                [state if sort == factor else theories.index(sort, fixed[sort]) for sort in states],
            )
        )
    return fold_add(summands)


def marginal_inversion(
    theories: GenerativeTheories, likelihood: str, outcome: int, factor: str
) -> Interpretation:
    """The posterior marginal of one state factor, as a translation into a relation.

    ``post(s, r)`` on the states of ``factor`` is sent to ``r · e = m(s)``, where ``m(s)``
    is the sum of the joint masses over the states of the other factors, folded from the
    left in row-major order, and ``e`` is the evidence.
    """
    out_sort, states = _likelihood(theories, likelihood)
    if factor not in states:
        raise InversionError(f"{factor} is not a state sort of {likelihood}")
    total = joint_evidence(theories, likelihood, outcome)
    source, variables, r = _relation_theory(
        theories, f"PosteriorMarginal({likelihood}, {factor})", (factor,)
    )
    (s,) = variables
    o = theories.index(out_sort, outcome)
    return Interpretation(
        source,
        theories.stochastic,
        predicates={
            "post": (
                (s, r),
                Eq(App("mul", (r, total)), _marginal_mass(theories, likelihood, o, factor, s)),
            )
        },
    )


def joint_report(
    theories: GenerativeTheories, tensors: Mapping[str, Tensor], likelihood: str, outcome: int
) -> dict[str, Any]:
    """Decide the joint and marginal posterior sequents in the model of one assignment.

    ``unpreserved`` names the sequents of the joint posterior theory whose translations
    fail, and ``marginals`` does the same for each state factor. ``posterior`` gives the
    values the joint relation holds of at each joint state. ``marginals_are_sums`` says
    that, for every factor and state at which both relations are single-valued, the
    marginal value is the sum, in the arithmetic and in row-major order, of the joint
    values over the states of the other factors.
    """
    _out_sort, states = _likelihood(theories, likelihood)
    model = theories.model(tensors)
    translation = joint_inversion(theories, likelihood, outcome)
    reduct = translation.reduct(model)
    values = theories.base.elements(R)
    names = [theories.shape.indices(sort) for sort in states]
    posterior = {
        cell: [v for v in values if reduct.holds("post", (*cell, v))] for cell in product(*names)
    }
    total = joint_evidence(theories, likelihood, outcome)
    r = Var("r", R)
    marginals: dict[str, dict[str, Any]] = {}
    sums = True
    for position, sort in enumerate(states):
        marginal = marginal_inversion(theories, likelihood, outcome, sort)
        reduced = marginal.reduct(model)
        table = {
            state: [v for v in values if reduced.holds("post", (state, v))]
            for state in theories.shape.indices(sort)
        }
        marginals[sort] = {
            "unpreserved": [q.name for q in marginal.unpreserved(model)],
            "posterior": table,
        }
        for state, found in table.items():
            parts = [posterior[cell] for cell in posterior if cell[position] == state]
            if len(found) == 1 and all(len(part) == 1 for part in parts):
                summed = parts[0][0]
                for part in parts[1:]:
                    summed = model.apply("add", (summed, part[0]))
                sums = sums and summed == found[0]
    return {
        "evidence": model.evaluate(total, {}),
        "invertible": model.satisfies(
            Sequent((), TOP, Exists(r, Eq(App("mul", (r, total)), App("one", ()))), "invertible")
        ),
        "unpreserved": [q.name for q in translation.unpreserved(model)],
        "posterior": posterior,
        "marginals": marginals,
        "marginals_are_sums": sums,
    }


def joint_field_check(theories: GenerativeTheories, likelihood: str) -> dict[str, int]:
    """List every stochastic model of a shape and invert each outcome through a likelihood.

    The counts are those of :func:`field_check` for the joint posterior, with
    ``marginals_agree`` the number of cases in which every marginal theory is preserved
    exactly when the joint one is and the marginal values are the sums of the joint ones.

    Generates only stochastic models directly
    (:meth:`~categorical_gnn.generative.GenerativeTheories.enumerate_stochastic_architecture`),
    rather than filtering every tensor assignment, which is overwhelmingly not a model once
    there is more than one probability tensor.
    """
    out_sort, _states = _likelihood(theories, likelihood)
    counts = {
        "models": 0,
        "cases": 0,
        "invertible_preserved": 0,
        "invertible_failed": 0,
        "not_invertible_preserved": 0,
        "not_invertible_failed": 0,
        "marginals_agree": 0,
    }
    for tensors in theories.enumerate_stochastic_architecture():
        counts["models"] += 1
        for outcome in range(theories.shape.sizes[out_sort]):
            result = joint_report(theories, tensors, likelihood, outcome)
            counts["cases"] += 1
            key = ("invertible" if result["invertible"] else "not_invertible") + (
                "_failed" if result["unpreserved"] else "_preserved"
            )
            counts[key] += 1
            same = all(
                bool(m["unpreserved"]) == bool(result["unpreserved"])
                for m in result["marginals"].values()
            )
            counts["marginals_agree"] += same and result["marginals_are_sums"]
    return counts


def rational_joint_posterior(
    theories: GenerativeTheories, tensors: Mapping[str, Tensor], likelihood: str, outcome: int
) -> dict[str, Any]:
    """The joint posterior and its marginals over the exact rationals, by division.

    When the evidence is not zero, ``posterior`` gives the joint mass of each joint
    state divided by the evidence and ``marginals`` gives, for each state factor, the
    sums of those values over the other factors. ``witnessed`` says that every joint
    value satisfies the translated formula when it is evaluated in the model, ``nonneg``
    that the values are non-negative and ``unit`` that they sum to one.
    ``marginals_witnessed`` says that each marginal value satisfies the translated
    formula of :func:`marginal_inversion`, in which the joint masses are summed as terms
    of the theory: this compares the sum of the quotients with the quotient of the sum.
    ``marginals_unit`` says that each marginal sums to one, which follows from ``unit``.
    With zero evidence ``defined`` is false and ``uniqueness``, ``solvable``,
    ``inconsistent`` and ``sequents`` are those of :func:`_zero_evidence_result`;
    otherwise ``uniqueness`` is ``"unique"``.
    """
    out_sort, states = _likelihood(theories, likelihood)
    total = joint_evidence(theories, likelihood, outcome)
    model = theories.model(tensors)
    amount = model.evaluate(total, {})
    if not isinstance(amount, Fraction):
        raise InversionError("the posterior by division needs the exact rationals")
    variables = tuple(Var(f"s{i}", sort) for i, sort in enumerate(states))
    r = Var("r", R)
    o = theories.index(out_sort, outcome)
    joint_term = _joint_mass(theories, likelihood, o, variables)
    left = App("mul", (r, total))
    names = [theories.shape.indices(sort) for sort in states]
    joint: dict[tuple[Any, ...], Fraction] = {}
    for cell in product(*names):
        mass = model.evaluate(joint_term, dict(zip(variables, cell, strict=True)))
        if not isinstance(mass, Fraction):
            raise InversionError("the posterior by division needs the exact rationals")
        joint[cell] = mass
    if amount == 0:
        return {"evidence": amount, "defined": False, **_zero_evidence_result(joint)}
    posterior = {cell: mass / amount for cell, mass in joint.items()}
    marginals = {
        sort: {
            state: sum((v for cell, v in posterior.items() if cell[position] == state), Fraction(0))
            for state in theories.shape.indices(sort)
        }
        for position, sort in enumerate(states)
    }
    return {
        "evidence": amount,
        "defined": True,
        "uniqueness": "unique",
        "posterior": posterior,
        "marginals": marginals,
        "witnessed": all(
            model.evaluate(left, {**dict(zip(variables, cell, strict=True)), r: value})
            == joint[cell]
            for cell, value in posterior.items()
        ),
        "nonneg": all(value >= 0 for value in posterior.values()),
        "unit": sum(posterior.values(), Fraction(0)) == 1,
        "marginals_witnessed": all(
            model.evaluate(left, {r: value})
            == model.evaluate(
                _marginal_mass(theories, likelihood, o, sort, Var("s", sort)),
                {Var("s", sort): state},
            )
            for sort, table in marginals.items()
            for state, value in table.items()
        ),
        "marginals_unit": all(
            sum(table.values(), Fraction(0)) == 1 for table in marginals.values()
        ),
    }


__all__ = [
    "InversionError",
    "evidence",
    "field_check",
    "inversion",
    "invertible",
    "joint_evidence",
    "joint_field_check",
    "joint_inversion",
    "joint_report",
    "marginal_inversion",
    "posterior_theory",
    "rational_joint_posterior",
    "rational_posterior",
    "report",
]
