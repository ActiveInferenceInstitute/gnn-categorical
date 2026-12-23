"""Property tests of the kernel against the mathematics it claims to implement.

Each test states one claim in its docstring and checks it on randomly generated finite
data: small many-sorted signatures, finite structures, coherent formulae, presentations
with path equations, instances, interpretations with random term and formula images, and
discrete generative models over four arithmetics. Validity is decided by exhaustive
enumeration of finite carriers (the decimal float64 case deliberately uses IEEE rounding),
so every pass is an instance check on the generated cases and not a proof.

Claim status labels used below: "cited" is a theorem of the source paper or of the cited
literature, "instance-checked" is verified here on generated finite cases, "analogy" is a
reading without a verification.

Naming discipline of the generators: free variables are ``x<sort><i>``, bound variables
are ``e<sort><i>`` in source formulae and ``b...`` in image formulae, and formal
parameters are ``p<k>``. A variable name therefore determines its sort, and no
generated substitution can capture. The cases where that discipline is broken are the
deterministic tests of ``test_kernel_adversarial.py``.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache, reduce
from itertools import product

import pytest
from hypothesis import HealthCheck, event, given, settings
from hypothesis import strategies as st

from categorical_gnn.arithmetic import (
    OVERFLOW,
    Arithmetic,
    decimal_rationals,
    float64,
    grid,
    modular,
)
from categorical_gnn.category import (
    Arrow,
    Instance,
    Path,
    Presentation,
    enumerate_instances,
    natural_transformations,
)
from categorical_gnn.generative import (
    ACTION,
    OUTCOME,
    STATE,
    GenerativeTheories,
    Parameter,
    Shape,
    entry,
    exact,
    shape_of,
)
from categorical_gnn.hardcode import (
    constant_name,
    constant_operations,
    hard_code,
    with_constants,
)
from categorical_gnn.logic import (
    BOTTOM,
    TOP,
    And,
    App,
    Eq,
    Exists,
    Formula,
    LogicError,
    Operation,
    Or,
    Pred,
    Predicate,
    Sequent,
    Signature,
    Term,
    Theory,
    Var,
    check_sequent,
    fragment,
    free_variables,
)
from categorical_gnn.morphisms import (
    Interpretation,
    impose_equation,
    inclusion,
    pushout,
    reduct_map,
    substitute,
    substitute_formula,
)
from categorical_gnn.schema import instance_to_model, model_to_instance, schema_theory
from categorical_gnn.structures import (
    Element,
    Structure,
    enumerate_structures,
    homomorphisms,
    is_homomorphism,
    isomorphic,
    operation_table,
    predicate_extent,
    table_structure,
)

ALL_CHECKS = list(HealthCheck)
SCALE = 4


def cfg(examples: int) -> Callable[[Callable[..., None]], Callable[..., None]]:
    """Hypothesis settings: deterministic, no database, no deadline."""
    return settings(
        max_examples=examples * SCALE,
        deadline=None,
        derandomize=True,
        database=None,
        suppress_health_check=ALL_CHECKS,
    )


# ---------------------------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------------------------


@st.composite
def signatures(draw: st.DrawFn, sorts: tuple[str, ...] = ("A", "B"), prefix: str = "") -> Signature:
    """A small signature with a constant of every sort, so every term sort is inhabited."""
    chosen = sorts[: draw(st.integers(1, len(sorts)))]
    operations = [Operation(f"{prefix}c_{s}", (), s) for s in chosen]
    for i in range(draw(st.integers(0, 2))):
        args = tuple(draw(st.sampled_from(chosen)) for _ in range(draw(st.integers(1, 2))))
        operations.append(Operation(f"{prefix}f{i}", args, draw(st.sampled_from(chosen))))
    predicates = []
    for i in range(draw(st.integers(0, 2))):
        args = tuple(draw(st.sampled_from(chosen)) for _ in range(draw(st.integers(0, 2))))
        predicates.append(Predicate(f"{prefix}P{i}", args))
    return Signature(chosen, tuple(operations), tuple(predicates))


def pool(signature: Signature, prefix: str, count: int = 2) -> tuple[Var, ...]:
    """Variables named by sort and position, so a name fixes the sort."""
    return tuple(Var(f"{prefix}{s}{i}", s) for s in signature.sorts for i in range(count))


@st.composite
def terms(
    draw: st.DrawFn, signature: Signature, sort: str, scope: Sequence[Var], depth: int = 2
) -> Term:
    """A well-sorted term of the given sort over the variables in scope."""
    leaves: list[Term] = [v for v in scope if v.sort == sort]
    leaves += [App(op.name) for op in signature.operations if op.result == sort and not op.args]
    inner = [op for op in signature.operations if op.result == sort and op.args]
    if depth > 0 and inner and draw(st.booleans()):
        op = draw(st.sampled_from(inner))
        return App(op.name, tuple(draw(terms(signature, s, scope, depth - 1)) for s in op.args))
    return draw(st.sampled_from(leaves))


@st.composite
def formulas(
    draw: st.DrawFn,
    signature: Signature,
    scope: Sequence[Var],
    bound: str = "e",
    depth: int = 2,
) -> Formula:
    """A well-sorted coherent formula whose free variables lie in scope."""
    kinds = ["top", "bottom", "eq"]
    if signature.predicates:
        kinds += ["pred", "pred"]
    if depth > 0:
        kinds += ["and", "or", "exists", "exists"]
    kind = draw(st.sampled_from(kinds))
    if kind == "top":
        return TOP
    if kind == "bottom":
        return BOTTOM
    if kind == "eq":
        sort = draw(st.sampled_from(signature.sorts))
        return Eq(draw(terms(signature, sort, scope, 2)), draw(terms(signature, sort, scope, 2)))
    if kind == "pred":
        pred = draw(st.sampled_from(signature.predicates))
        return Pred(pred.name, tuple(draw(terms(signature, s, scope, 2)) for s in pred.args))
    if kind in {"and", "or"}:
        parts = tuple(
            draw(formulas(signature, scope, bound, depth - 1))
            for _ in range(draw(st.integers(0, 3)))
        )
        return And(parts) if kind == "and" else Or(parts)
    sort = draw(st.sampled_from(signature.sorts))
    var = Var(f"{bound}{sort}{draw(st.integers(0, 1))}", sort)
    return Exists(var, draw(formulas(signature, (*scope, var), bound, depth - 1)))


@st.composite
def sequents(
    draw: st.DrawFn, signature: Signature, scope: Sequence[Var], bound: str = "e"
) -> Sequent:
    """A well-formed sequent whose context is a random subset of the scope."""
    context = tuple(draw(st.lists(st.sampled_from(list(scope)), unique=True, max_size=3)))
    premise = draw(formulas(signature, context, bound, 2))
    conclusion = draw(formulas(signature, context, bound, 2))
    sequent = Sequent(context, premise, conclusion, "s")
    check_sequent(signature, sequent)
    return sequent


@st.composite
def structures(
    draw: st.DrawFn,
    signature: Signature,
    min_size: int = 1,
    max_size: int = 3,
    sizes: dict[str, int] | None = None,
    label: Callable[[str, int], Element] = lambda _sort, i: i,
) -> Structure:
    """A random finite structure: arbitrary operation tables and predicate extents."""
    counts = sizes or {s: draw(st.integers(min_size, max_size)) for s in signature.sorts}
    carriers = {s: tuple(label(s, i) for i in range(counts[s])) for s in signature.sorts}
    rng = random.Random(draw(st.integers(0, 2**32 - 1)))
    tables = {
        op.name: {
            args: rng.choice(carriers[op.result])
            for args in product(*(carriers[s] for s in op.args))
        }
        for op in signature.operations
    }
    extents = {
        pred.name: {
            args for args in product(*(carriers[s] for s in pred.args)) if rng.random() < 0.5
        }
        for pred in signature.predicates
    }
    return table_structure(signature, carriers, tables, extents)


@st.composite
def interpretations(
    draw: st.DrawFn,
    source: Signature | None = None,
    target: Signature | None = None,
    bound: str = "b",
) -> Interpretation:
    """An interpretation with a random sort map and random term and formula images.

    Source sorts are ``A, B`` and target sorts are ``X, Y`` (or the sorts given), so the
    sort map is never the identity. It may collapse both source sorts onto one target sort.
    """
    src = source or draw(signatures(("A", "B"), "s_"))
    tgt = target or draw(signatures(("X", "Y"), "t_"))
    sort_map = {s: draw(st.sampled_from(tgt.sorts)) for s in src.sorts}
    operations = {}
    for op in src.operations:
        params = tuple(Var(f"p{k}", sort_map[s]) for k, s in enumerate(op.args))
        operations[op.name] = (params, draw(terms(tgt, sort_map[op.result], params, 2)))
    predicates = {}
    for pred in src.predicates:
        params = tuple(Var(f"p{k}", sort_map[s]) for k, s in enumerate(pred.args))
        predicates[pred.name] = (params, draw(formulas(tgt, params, bound, 2)))
    return Interpretation(Theory("Src", src), Theory("Tgt", tgt), sort_map, operations, predicates)


def bound_variables(formula: Formula) -> set[Var]:
    """Every variable bound by a quantifier inside a formula."""
    match formula:
        case And(parts) | Or(parts):
            return {v for part in parts for v in bound_variables(part)}
        case Exists(var, body):
            return {var} | bound_variables(body)
        case _:
            return set()


def term_vars(term: Term) -> set[Var]:
    if isinstance(term, Var):
        return {term}
    return {v for arg in term.args for v in term_vars(arg)}


def same_structure(left: Structure, right: Structure) -> bool:
    """Extensional equality of two finite structures for one signature."""
    signature = left.signature
    return (
        signature == right.signature
        and all(left.elements(s) == right.elements(s) for s in signature.sorts)
        and all(
            operation_table(left, op.name) == operation_table(right, op.name)
            for op in signature.operations
        )
        and all(
            predicate_extent(left, p.name) == predicate_extent(right, p.name)
            for p in signature.predicates
        )
    )


def terminal(model: Structure) -> tuple[Structure, dict[str, dict[Element, Element]]]:
    """The one-point structure with every predicate true, and the unique map into it."""
    signature = model.signature
    carriers = {s: (0,) for s in signature.sorts}
    tables = {op.name: {(0,) * len(op.args): 0} for op in signature.operations}
    extents = {p.name: {(0,) * len(p.args)} for p in signature.predicates}
    maps = {s: dict.fromkeys(model.elements(s), 0) for s in signature.sorts}
    return table_structure(signature, carriers, tables, extents), maps


@st.composite
def relabeled(
    draw: st.DrawFn, model: Structure, enlarge: bool
) -> tuple[Structure, dict[str, dict[Element, Element]]]:
    """A relabeled copy of a structure and the relabeling, optionally with more predicates.

    Without enlargement the relabeling is an isomorphism. With it, each predicate gains
    random extra tuples, so the relabeling is a homomorphism and not an isomorphism.
    """
    signature = model.signature
    maps: dict[str, dict[Element, Element]] = {}
    for sort in signature.sorts:
        elements = model.elements(sort)
        order = draw(st.permutations(range(len(elements))))
        maps[sort] = {e: f"{sort}'{order[i]}" for i, e in enumerate(elements)}
    carriers = {s: tuple(maps[s][e] for e in model.elements(s)) for s in signature.sorts}
    tables = {
        op.name: {
            tuple(maps[s][a] for s, a in zip(op.args, args, strict=True)): maps[op.result][value]
            for args, value in operation_table(model, op.name).items()
        }
        for op in signature.operations
    }
    extents: dict[str, set[tuple[Element, ...]]] = {}
    for pred in signature.predicates:
        mapped = {
            tuple(maps[s][a] for s, a in zip(pred.args, args, strict=True))
            for args in predicate_extent(model, pred.name)
        }
        if enlarge:
            everything = list(product(*(carriers[s] for s in pred.args)))
            mapped |= {t for t in everything if draw(st.booleans())}
        extents[pred.name] = mapped
    return table_structure(signature, carriers, tables, extents), maps


@st.composite
def related(
    draw: st.DrawFn, model: Structure
) -> tuple[Structure, dict[str, dict[Element, Element]]]:
    """A structure with a known homomorphism from ``model``.

    Either the terminal structure, a relabeled copy (an isomorphism), or a relabeled
    copy whose predicates are enlarged by random extra tuples.
    """
    mode = draw(st.sampled_from(["terminal", "relabel", "enlarge"]))
    if mode == "terminal":
        return terminal(model)
    return draw(relabeled(model, mode == "enlarge"))


def compose_maps(
    first: dict[str, dict[Element, Element]], second: dict[str, dict[Element, Element]]
) -> dict[str, dict[Element, Element]]:
    return {s: {x: second[s][y] for x, y in first[s].items()} for s in first}


# ---------------------------------------------------------------------------------------
# Interpretations: satisfaction, substitution, functoriality
# ---------------------------------------------------------------------------------------


def reference_truth(model: Structure, formula: Formula, env: dict[Var, Element]) -> bool:
    """An independent evaluator of coherent formulae, written from the Tarski clauses.

    It shares no code with ``Structure.satisfies_formula``: terms are folded by hand, a
    conjunction is the absence of a false part, a disjunction the presence of a true part,
    and an existential is a search over the carrier with the binding added to a copy.
    """

    def value(term: Term) -> Element:
        if isinstance(term, Var):
            return env[term]
        return model.operations[term.op](tuple(value(a) for a in term.args))

    match formula:
        case Eq(left, right):
            return bool(value(left) == value(right))
        case Pred(name, args):
            return bool(model.predicates[name](tuple(value(a) for a in args)))
        case And(parts):
            return not [p for p in parts if not reference_truth(model, p, env)]
        case Or(parts):
            return bool([p for p in parts if reference_truth(model, p, env)])
        case Exists(var, body):
            return bool(
                [
                    e
                    for e in model.elements(var.sort)
                    if reference_truth(model, body, {**env, var: e})
                ]
            )
        case _:
            return formula == TOP


@cfg(120)
@given(st.data())
def test_formula_semantics_agree_with_an_independent_evaluator(data: st.DataObject) -> None:
    """``satisfies_formula`` follows the Tarski clauses (instance-checked).

    Truth is conjunction of parts, disjunction of parts, an existential witness in the
    carrier, equality of values and membership of the value tuple in the predicate. The
    satisfaction-condition tests compare two uses of one evaluator and would not notice a
    change of meaning of a connective, so the connectives are pinned against a second,
    independently written evaluator here.
    """
    sig = data.draw(signatures(("A", "B"), ""))
    model = data.draw(structures(sig, max_size=2))
    phi = data.draw(formulas(sig, pool(sig, "x"), "e", 3))
    context = tuple(sorted(free_variables(phi), key=lambda v: v.name))
    for a in model.assignments(context):
        verdict = reference_truth(model, phi, a)
        event(f"truth={verdict}")
        assert model.satisfies_formula(phi, a) == verdict


def test_connectives_have_their_standard_meaning() -> None:
    """Units and absorbers of the connectives on a fixed two-element structure."""
    signature = Signature(("S",), (), (Predicate("P", ("S",)),))
    model = table_structure(signature, {"S": (0, 1)}, None, {"P": {(0,)}})
    s = Var("s", "S")
    atom = Pred("P", (s,))
    assert model.satisfies_formula(And(()), {}) and not model.satisfies_formula(Or(()), {})
    assert model.satisfies_formula(TOP, {}) and not model.satisfies_formula(BOTTOM, {})
    assert not model.satisfies_formula(And((TOP, BOTTOM)), {})
    assert not model.satisfies_formula(And((BOTTOM, TOP)), {})
    assert model.satisfies_formula(And((TOP, TOP)), {})
    assert model.satisfies_formula(Or((BOTTOM, TOP)), {})
    assert not model.satisfies_formula(Or((BOTTOM, BOTTOM)), {})
    assert model.satisfies_formula(atom, {s: 0}) and not model.satisfies_formula(atom, {s: 1})
    assert model.satisfies_formula(Exists(s, atom), {})
    assert not model.satisfies_formula(Exists(s, And((atom, Eq(s, s), BOTTOM))), {})
    assert not model.satisfies_formula(Exists(s, And((atom, Pred("P", (s,)), Or(())))), {})
    assert model.satisfies(Sequent((s,), atom, atom))
    assert not model.satisfies(Sequent((s,), TOP, atom))
    assert not model.satisfies(Sequent((s,), atom, BOTTOM))
    assert model.satisfies(Sequent((s,), BOTTOM, BOTTOM))


@cfg(120)
@given(st.data())
def test_satisfaction_condition_for_formulas(data: st.DataObject) -> None:
    """Satisfaction condition (cited: standard many-sorted model theory; instance-checked).

    For an interpretation I of T in U and a structure M for U, the reduct I*(M)
    satisfies a source formula phi under an assignment a exactly when M satisfies I(phi)
    under a with each variable sent to its translation. Source and target have different
    sorts, the sort map may collapse sorts, images contain existential quantifiers.
    """
    interp = data.draw(interpretations())
    src = interp.source.signature
    model = data.draw(structures(interp.target.signature))
    reduct = interp.reduct(model)
    phi = data.draw(formulas(src, pool(src, "x"), "e", 3))
    translated = interp.formula(phi)
    context = tuple(sorted(free_variables(phi), key=lambda v: v.name))
    for a in reduct.assignments(context):
        image = {interp.variable(v): e for v, e in a.items()}
        verdict = reduct.satisfies_formula(phi, a)
        event(f"formula holds={verdict}")
        assert verdict == model.satisfies_formula(translated, image)


@cfg(120)
@given(st.data())
def test_satisfaction_condition_for_terms(data: st.DataObject) -> None:
    """Term form of the satisfaction condition (instance-checked).

    The value of a source term in the reduct equals the value of its translation in the
    target structure, under corresponding assignments.
    """
    interp = data.draw(interpretations())
    src = interp.source.signature
    model = data.draw(structures(interp.target.signature))
    reduct = interp.reduct(model)
    sort = data.draw(st.sampled_from(src.sorts))
    term = data.draw(terms(src, sort, pool(src, "x"), 3))
    context = tuple(sorted(term_vars(term), key=lambda v: v.name))
    translated = interp.term(term)
    for a in reduct.assignments(context):
        image = {interp.variable(v): e for v, e in a.items()}
        assert reduct.evaluate(term, a) == model.evaluate(translated, image)


@cfg(120)
@given(st.data())
def test_satisfaction_condition_for_sequents(data: st.DataObject) -> None:
    """Satisfaction condition for sequents (instance-checked).

    A structure for the target satisfies the translation of a source sequent exactly
    when its reduct satisfies the sequent. ``unpreserved`` agrees with this verdict.
    """
    interp = data.draw(interpretations())
    src = interp.source.signature
    model = data.draw(structures(interp.target.signature))
    sequent = data.draw(sequents(src, pool(src, "x")))
    reduct = interp.reduct(model)
    event(f"sequent valid={reduct.satisfies(sequent)}")
    assert reduct.satisfies(sequent) == model.satisfies(interp.sequent(sequent))
    with_sequent = replace(interp, source=Theory("Src", src, (sequent,)))
    assert (with_sequent.unpreserved(model) == []) == reduct.satisfies(sequent)


@cfg(80)
@given(st.data())
def test_translation_commutes_with_substitution(data: st.DataObject) -> None:
    """Translating a substitution instance equals substituting the translations.

    ``I(phi[t/x]) = I(phi)[I(t)/x]`` for terms and for formulae whose bound variables are
    not mentioned by the substituted terms (instance-checked, syntactic equality).
    """
    interp = data.draw(interpretations())
    src = interp.source.signature
    scope = pool(src, "x")
    chosen = data.draw(st.lists(st.sampled_from(scope), unique=True, max_size=3))
    sigma = {v: data.draw(terms(src, v.sort, scope, 2)) for v in chosen}
    sigma_t = {interp.variable(v): interp.term(t) for v, t in sigma.items()}
    sort = data.draw(st.sampled_from(src.sorts))
    term = data.draw(terms(src, sort, scope, 3))
    assert interp.term(substitute(term, sigma)) == substitute(interp.term(term), sigma_t)
    phi = data.draw(formulas(src, scope, "e", 3))
    left = interp.formula(substitute_formula(phi, sigma))
    assert left == substitute_formula(interp.formula(phi), sigma_t)


@cfg(400)
@given(st.data())
def test_substitute_formula_never_captures(data: st.DataObject) -> None:
    """Substitution lemma (cited): M |= phi[t/x] under a iff M |= phi under a[x := t(a)].

    Whenever ``substitute_formula`` returns, the result must have this meaning, even when
    a substituted term mentions a variable that phi binds, and when phi binds a variable
    that is also a free variable (so quantifiers shadow substitution keys). Refusing with
    ``LogicError`` is allowed only when some substituted term mentions a bound variable.
    """
    sig = data.draw(signatures(("A", "B"), ""))
    model = data.draw(structures(sig, max_size=2))
    free_pool = pool(sig, "x")
    bound_prefix = data.draw(st.sampled_from(["e", "x"]))
    bound_pool = pool(sig, bound_prefix)
    phi = data.draw(formulas(sig, free_pool, bound_prefix, 3))
    keys = data.draw(st.lists(st.sampled_from(free_pool), unique=True, max_size=3))
    sigma = {v: data.draw(terms(sig, v.sort, (*free_pool, *bound_pool), 2)) for v in keys}
    mentioned = {v for t in sigma.values() for v in term_vars(t)}
    try:
        result = substitute_formula(phi, sigma)
    except LogicError:
        assert mentioned & bound_variables(phi)
        return
    context = tuple(
        sorted(free_variables(result) | free_variables(phi), key=lambda v: (v.name, v.sort))
    )
    for a in model.assignments(context):
        shifted = {
            v: model.evaluate(sigma[v], a) if v in sigma else a[v] for v in free_variables(phi)
        }
        assert model.satisfies_formula(result, a) == model.satisfies_formula(phi, shifted)


@cfg(60)
@given(st.data())
def test_substitute_formula_refuses_only_for_a_reason(data: st.DataObject) -> None:
    """Completeness of substitution (instance-checked).

    When no substituted term mentions a variable that phi binds, there is nothing to
    capture and ``substitute_formula`` must return.
    """
    sig = data.draw(signatures(("A", "B"), ""))
    free_pool = pool(sig, "x")
    phi = data.draw(formulas(sig, free_pool, "e", 3))
    keys = data.draw(st.lists(st.sampled_from(free_pool), unique=True, max_size=3))
    sigma = {v: data.draw(terms(sig, v.sort, free_pool, 2)) for v in keys}
    result = substitute_formula(phi, sigma)
    # The call must not merely return: it must substitute exactly the keys that
    # occur free in phi, leaving phi's other free variables in place and adding
    # the variables of the terms substituted for those keys.
    occurring = set(keys) & free_variables(phi)
    introduced = {v for key in occurring for v in term_vars(sigma[key])}
    assert free_variables(result) == (free_variables(phi) - occurring) | introduced


@cfg(60)
@given(st.data())
def test_reduct_along_composite_is_the_iterated_reduct(data: st.DataObject) -> None:
    """Functoriality of the evaluation reduct (instance-checked).

    For interpretations I: T1 -> T2 and J: T2 -> T3 and a structure M for T3, the reduct
    along the composite interpretation equals I*(J*(M)). The satisfaction condition then
    holds for the composite as well.
    """
    s1 = data.draw(signatures(("A", "B"), "a_"))
    s2 = data.draw(signatures(("X", "Y"), "b_"))
    s3 = data.draw(signatures(("U", "V"), "c_"))
    first = data.draw(interpretations(s1, s2, "bq"))
    second = data.draw(interpretations(s2, s3, "br"))
    model = data.draw(structures(s3))
    composite = Interpretation(
        first.source,
        second.target,
        {s: second.sort(first.sort(s)) for s in s1.sorts},
        {
            op.name: (
                tuple(second.variable(p) for p in first.operation(op.name)[0]),
                second.term(first.operation(op.name)[1]),
            )
            for op in s1.operations
        },
        {
            pred.name: (
                tuple(second.variable(p) for p in first.predicate(pred.name)[0]),
                second.formula(first.predicate(pred.name)[1]),
            )
            for pred in s1.predicates
        },
    )
    iterated = first.reduct(second.reduct(model))
    direct = composite.reduct(model)
    assert same_structure(direct, iterated)
    phi = data.draw(formulas(s1, pool(s1, "x"), "e", 2))
    context = tuple(sorted(free_variables(phi), key=lambda v: v.name))
    translated = composite.formula(phi)
    for a in direct.assignments(context):
        image = {composite.variable(v): e for v, e in a.items()}
        assert direct.satisfies_formula(phi, a) == model.satisfies_formula(translated, image)


@cfg(60)
@given(st.data())
def test_inclusion_reduct_is_the_forgetful_reduct(data: st.DataObject) -> None:
    """The reduct along an inclusion of theories is the reduct of structures.

    ``inclusion(T, U).reduct(M)`` forgets the symbols of U that T lacks (instance-checked).
    This exercises the default image of every symbol, including its default parameters.
    """
    small = data.draw(signatures(("A", "B"), ""))
    extra_op = Operation("extra", (small.sorts[0],), small.sorts[0])
    extra_pred = Predicate("Extra", (small.sorts[-1], small.sorts[0]))
    big = small.extend(operations=[extra_op], predicates=[extra_pred])
    model = data.draw(structures(big))
    reduct = inclusion(Theory("Small", small), Theory("Big", big)).reduct(model)
    assert same_structure(reduct, model.reduct(small))


@cfg(60)
@given(st.data())
def test_reduct_map_sends_homomorphisms_to_homomorphisms(data: st.DataObject) -> None:
    """The reduct is a functor on morphisms (instance-checked).

    A homomorphism h: M -> N of target structures yields a homomorphism
    I*(M) -> I*(N) with components h at the image sorts, and the identity goes to the
    identity.
    """
    interp = data.draw(interpretations())
    model = data.draw(structures(interp.target.signature, max_size=2))
    other, maps = data.draw(related(model))
    assert is_homomorphism(model, other, maps)
    image = reduct_map(interp, maps)
    assert is_homomorphism(interp.reduct(model), interp.reduct(other), image)
    identity = {s: {e: e for e in model.elements(s)} for s in model.signature.sorts}
    for sort, mapping in reduct_map(interp, identity).items():
        assert all(k == v for k, v in mapping.items()), sort


# ---------------------------------------------------------------------------------------
# Homomorphisms and isomorphisms
# ---------------------------------------------------------------------------------------


@cfg(120)
@given(st.data())
def test_homomorphisms_preserve_coherent_formulae(data: st.DataObject) -> None:
    """Coherent formulae are preserved by homomorphisms (cited; instance-checked).

    If M satisfies phi under a and h: M -> N, then N satisfies phi under h after a.
    Covers equations, predicates, finite conjunction and disjunction, falsity and
    existential quantification. The homomorphisms tested are the constructed ones and,
    for a random second structure, every one found by exhaustive search.
    """
    sig = data.draw(signatures(("A", "B"), ""))
    model = data.draw(structures(sig, max_size=2))
    other, maps = data.draw(related(model))
    random_other = data.draw(structures(sig, max_size=2))
    candidates = [(other, maps)] + [(random_other, h) for h in homomorphisms(model, random_other)]
    phi = data.draw(formulas(sig, pool(sig, "x"), "e", 3))
    context = tuple(sorted(free_variables(phi), key=lambda v: v.name))
    for target, h in candidates:
        for a in model.assignments(context):
            if model.satisfies_formula(phi, a):
                moved = {v: h[v.sort][e] for v, e in a.items()}
                assert target.satisfies_formula(phi, moved)


@cfg(80)
@given(st.data())
def test_composition_of_homomorphisms_is_a_homomorphism(data: st.DataObject) -> None:
    """Homomorphisms of structures form a category (instance-checked).

    The composite of two homomorphisms is a homomorphism. Chains come from constructed
    maps and from exhaustive search between random structures.
    """
    sig = data.draw(signatures(("A", "B"), ""))
    first = data.draw(structures(sig, max_size=2))
    second, h1 = data.draw(related(first))
    third, h2 = data.draw(related(second))
    assert is_homomorphism(first, third, compose_maps(h1, h2))
    a, b, c = (data.draw(structures(sig, max_size=2)) for _ in range(3))
    for f in homomorphisms(a, b):
        for g in homomorphisms(b, c):
            assert is_homomorphism(a, c, compose_maps(f, g))


@cfg(80)
@given(st.data())
def test_isomorphic_structures_satisfy_the_same_sequents(data: st.DataObject) -> None:
    """Isomorphism invariance of validity (cited; instance-checked).

    A relabeled copy is isomorphic and validates exactly the same sequents.
    """
    sig = data.draw(signatures(("A", "B"), ""))
    model = data.draw(structures(sig, max_size=3))
    copy, maps = data.draw(relabeled(model, False))
    assert is_homomorphism(model, copy, maps)
    assert isomorphic(model, copy)
    for _ in range(3):
        sequent = data.draw(sequents(sig, pool(sig, "x")))
        assert model.satisfies(sequent) == copy.satisfies(sequent)


# ---------------------------------------------------------------------------------------
# Schemas (Theorem 3.1)
# ---------------------------------------------------------------------------------------


@st.composite
def presentations(draw: st.DrawFn) -> Presentation:
    """A presentation with up to three objects, four arrows and two path equations."""
    objects = ("P", "Q", "R")[: draw(st.integers(1, 3))]
    arrows = tuple(
        Arrow(f"a{i}", draw(st.sampled_from(objects)), draw(st.sampled_from(objects)))
        for i in range(draw(st.integers(0, 4)))
    )
    paths: list[tuple[Path, str]] = [(Path(o), o) for o in objects]
    frontier = list(paths)
    for _ in range(3):
        grown = [
            (Path(p.start, (*p.arrows, a.name)), a.target)
            for p, end in frontier
            for a in arrows
            if a.source == end
        ]
        paths += grown
        frontier = grown
    pairs = [
        (p, q) for p, pe in paths for q, qe in paths if p.start == q.start and pe == qe and p != q
    ]
    equations = tuple(draw(st.lists(st.sampled_from(pairs), max_size=2))) if pairs else ()
    return Presentation("Gen", objects, arrows, equations)


@st.composite
def carrier_sets(draw: st.DrawFn, presentation: Presentation) -> dict[str, tuple[int, ...]]:
    """Finite sets for the objects, large enough for a function along every arrow."""
    sizes = {o: draw(st.integers(0, 2)) for o in presentation.objects}
    changed = True
    while changed:
        changed = False
        for arrow in presentation.arrows:
            if sizes[arrow.source] > 0 and sizes[arrow.target] == 0:
                sizes[arrow.target] = 1
                changed = True
    return {o: tuple(range(n)) for o, n in sizes.items()}


@cfg(50)
@given(st.data())
def test_instance_model_round_trip(data: st.DataObject) -> None:
    """Theorem 3.1 on objects (cited; instance-checked on finite sets).

    ``model_to_instance(instance_to_model(I)) == I`` for every instance I of a presented
    schema, and the structure ``instance_to_model(I)`` is a model of ``Sch(D)``.
    """
    presentation = data.draw(presentations())
    sets = data.draw(carrier_sets(presentation))
    found = list(enumerate_instances(presentation, sets))
    if not found:
        return
    instance = data.draw(st.sampled_from(found))
    model = instance_to_model(instance)
    assert model.is_model(schema_theory(presentation))
    assert model_to_instance(presentation, model) == instance


@cfg(80)
@given(st.data())
def test_function_assignment_is_instance_iff_model(data: st.DataObject) -> None:
    """Theorem 3.1, converse direction (cited; instance-checked).

    A random assignment of a function to each generating arrow is an instance exactly when
    the structure it defines is a model of ``Sch(D)``.
    """
    presentation = data.draw(presentations())
    sets = data.draw(carrier_sets(presentation))
    rng = random.Random(data.draw(st.integers(0, 2**32 - 1)))
    maps = {
        a.name: {x: rng.choice(sets[a.target]) for x in sets[a.source]} for a in presentation.arrows
    }
    theory = schema_theory(presentation)
    structure = table_structure(
        theory.signature, sets, {n: {(x,): y for x, y in m.items()} for n, m in maps.items()}
    )
    try:
        Instance(presentation, sets, maps)
        is_instance = True
    except Exception as error:
        assert type(error).__name__ == "CategoryError"
        is_instance = False
    assert structure.is_model(theory) == is_instance


@cfg(40)
@given(st.data())
def test_natural_transformations_are_model_homomorphisms(data: st.DataObject) -> None:
    """Theorem 3.1 on morphisms (cited; instance-checked).

    The natural transformations between two instances are exactly the homomorphisms
    between the corresponding models.
    """
    presentation = data.draw(presentations())
    left = list(enumerate_instances(presentation, data.draw(carrier_sets(presentation))))
    right = list(enumerate_instances(presentation, data.draw(carrier_sets(presentation))))
    if not left or not right:
        return
    source, target = data.draw(st.sampled_from(left)), data.draw(st.sampled_from(right))

    def freeze(maps: dict[str, dict[Element, Element]]) -> frozenset[tuple[str, Element, Element]]:
        return frozenset((s, x, y) for s, m in maps.items() for x, y in m.items())

    natural = {freeze(m) for m in natural_transformations(source, target)}
    homs = {freeze(m) for m in homomorphisms(instance_to_model(source), instance_to_model(target))}
    assert natural == homs


# ---------------------------------------------------------------------------------------
# Hard coding (Theorem 3.7)
# ---------------------------------------------------------------------------------------


@cfg(40)
@given(st.data())
def test_hard_coding_selects_isomorphism_assignments(data: st.DataObject) -> None:
    """Theorem 3.7 for finite sets (cited; instance-checked).

    ``with_constants(M)`` is a model of ``hard_code(M)``. For a structure N of the same
    signature (a relabeled copy of M, or random with its own carrier sizes), N expanded by
    a constant assignment is a model exactly when the assignment is an isomorphism M -> N.
    Carriers of other sizes need the distinctness axioms: closure alone allows collapse.
    """
    sig = data.draw(signatures(("A", "B"), ""))
    model = data.draw(structures(sig, max_size=2))
    theory = hard_code(model, "Coded")
    assert with_constants(model).is_model(theory)
    sizes = {s: len(model.elements(s)) for s in sig.sorts}
    if data.draw(st.booleans()):
        other, _ = data.draw(relabeled(model, False))
    else:
        other_sizes = {s: data.draw(st.integers(1, 3)) for s in sig.sorts}
        other = data.draw(structures(sig, sizes=other_sizes, label=lambda s, i: f"n{s}{i}"))
    names = [constant_name(s, e) for s in sig.sorts for e in model.elements(s)]
    sort_choices = [
        [
            dict(zip(model.elements(s), image, strict=True))
            for image in product(other.elements(s), repeat=sizes[s])
        ]
        for s in sig.sorts
    ]
    signature = other.signature.extend(operations=constant_operations(model))
    for combination in product(*sort_choices):
        maps = dict(zip(sig.sorts, combination, strict=True))
        values = {constant_name(s, e): maps[s][e] for s in sig.sorts for e in model.elements(s)}
        expanded = other.expand(
            signature,
            operations={n: (lambda _a, v=values[n]: v) for n in names},
        )
        inverse = {s: {v: k for k, v in maps[s].items()} for s in sig.sorts}
        bijective = all(
            len(set(maps[s].values())) == sizes[s] == len(other.elements(s)) for s in sig.sorts
        )
        expected = (
            bijective
            and is_homomorphism(model, other, maps)
            and is_homomorphism(other, model, inverse)
        )
        assert expanded.is_model(theory) == expected


# ---------------------------------------------------------------------------------------
# Colimits of presentations (Theorem 4.14 and the pushout of theories)
# ---------------------------------------------------------------------------------------

X = "X"
SHARED = Signature((X,), (Operation("c", (), X), Operation("u", (X,), X)), ())


@cfg(25)
@given(st.data())
def test_pushout_models_are_pairs_of_models_agreeing_on_the_shared_part(
    data: st.DataObject,
) -> None:
    """A structure models pushout(L, R, S) iff its reducts model L and R (instance-checked).

    L adds a predicate and R adds an operation to the shared signature, each with random
    sequents. Every structure on a two-element carrier is checked.
    """
    shared = Theory("S", SHARED, (data.draw(sequents(SHARED, pool(SHARED, "x"))),))
    left_sig = SHARED.extend(predicates=[Predicate("P", (X,))])
    right_sig = SHARED.extend(operations=[Operation("g", (X,), X)])
    left = shared.extend("L", predicates=[Predicate("P", (X,))]).extend(
        "L", sequents=[data.draw(sequents(left_sig, pool(left_sig, "x")))]
    )
    right = shared.extend("R", operations=[Operation("g", (X,), X)]).extend(
        "R", sequents=[data.draw(sequents(right_sig, pool(right_sig, "x")))]
    )
    glued = pushout("LR", left, right, shared)
    assert glued.signature.includes(left.signature) and glued.signature.includes(right.signature)
    for model in enumerate_structures(glued.signature, {X: (0, 1)}):
        expected = model.reduct(left.signature).is_model(left) and model.reduct(
            right.signature
        ).is_model(right)
        assert model.is_model(glued) == expected
        if expected:
            assert model.reduct(SHARED).is_model(shared)


@cfg(25)
@given(st.data())
def test_impose_equation_selects_models_where_the_terms_agree(data: st.DataObject) -> None:
    """Theorem 4.14, weight tying and fixing (cited; instance-checked).

    The models of ``impose_equation(T, l, r)`` are exactly the models of T in which the
    closed terms l and r denote the same element.
    """
    sig = Signature(
        (X,),
        (Operation("c", (), X), Operation("f", (X,), X), Operation("g", (X,), X)),
        (Predicate("P", (X,)),),
    )
    theory = Theory("T", sig, tuple(data.draw(st.lists(sequents(sig, pool(sig, "x")), max_size=2))))
    left = data.draw(terms(sig, X, (), 3))
    right = data.draw(terms(sig, X, (), 3))
    imposed = impose_equation(theory, left, right)
    assert imposed.signature == sig
    for model in enumerate_structures(sig, {X: (0, 1)}):
        agree = model.evaluate(left, {}) == model.evaluate(right, {})
        assert model.is_model(imposed) == (model.is_model(theory) and agree)


# ---------------------------------------------------------------------------------------
# Fragments
# ---------------------------------------------------------------------------------------

RANK = {"schema": 0, "algebraic": 1, "horn": 2, "regular": 3, "coherent": 4}


@cfg(120)
@given(st.data())
def test_fragment_is_monotone_under_extension(data: st.DataObject) -> None:
    """``fragment`` never decreases when symbols or sequents are added (instance-checked).

    The order is schema < algebraic < horn < regular < coherent. A theory is extended by
    a fresh predicate, a fresh operation and random sequents over the larger signature.
    """
    sig = data.draw(signatures(("A", "B"), ""))
    base = Theory("T", sig, tuple(data.draw(st.lists(sequents(sig, pool(sig, "x")), max_size=3))))
    sort = sig.sorts[0]
    bigger = sig.extend(
        operations=[Operation("fresh", (sort,), sort)], predicates=[Predicate("Fresh", (sort,))]
    )
    extra = tuple(data.draw(st.lists(sequents(bigger, pool(bigger, "x")), max_size=2)))
    step1 = base.extend("T1", operations=[Operation("fresh", (sort,), sort)])
    step2 = step1.extend("T2", predicates=[Predicate("Fresh", (sort,))])
    step3 = step2.extend("T3", sequents=extra)
    ranks = [RANK[fragment(t)] for t in (base, step1, step2, step3)]
    assert ranks == sorted(ranks)


def test_fragment_classifies_the_standard_examples() -> None:
    """Spot checks of the five fragments on one-sort theories (instance-checked)."""
    x = Var("x", X)
    unary = Signature((X,), (Operation("f", (X,), X),))
    eq = Sequent((x,), TOP, Eq(App("f", (App("f", (x,)),)), x), "inv")
    assert fragment(Theory("T", unary, (eq,))) == "schema"
    assert fragment(Theory("T", unary)) == "schema"
    binary = Signature((X,), (Operation("m", (X, X), X),))
    y = Var("y", X)
    comm = Sequent((x, y), TOP, Eq(App("m", (x, y)), App("m", (y, x))), "comm")
    assert fragment(Theory("T", binary, (comm,))) == "algebraic"
    constants = Signature((X,), (Operation("c", (), X),))
    assert fragment(Theory("T", constants)) == "algebraic"
    cond = Sequent((x, y), Eq(x, y), Eq(App("f", (x,)), App("f", (y,))), "cong")
    assert fragment(Theory("T", unary, (cond,))) == "horn"
    exists = Sequent((x,), TOP, Exists(y, Eq(App("f", (y,)), x)), "onto")
    assert fragment(Theory("T", unary, (exists,))) == "regular"
    either = Sequent((x,), TOP, Or((Eq(x, x), Eq(x, App("f", (x,))))), "or")
    assert fragment(Theory("T", unary, (either,))) == "coherent"
    absurd = Sequent((x,), Eq(x, App("f", (x,))), BOTTOM, "no-fixed-point")
    assert fragment(Theory("T", unary, (absurd,))) == "coherent"


# ---------------------------------------------------------------------------------------
# Arithmetic
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", range(1, 7))
def test_grid_operations_are_total_closed_and_commutative(n: int) -> None:
    """``grid(n)`` operations are total, closed and commutative (instance-checked)."""
    a = grid(n)
    carrier = list(a.carrier)  # type: ignore[call-overload]
    assert len(carrier) == n + 2
    for p, q in product(carrier, repeat=2):
        assert a.add(p, q) in carrier and a.mul(p, q) in carrier
        assert a.add(p, q) == a.add(q, p) and a.mul(p, q) == a.mul(q, p)
    a.structure().check_closed()
    for value in carrier:
        assert a.add(a.zero, value) == value and a.mul(a.one, value) == value
        assert isinstance(a.nonneg(value), bool) and isinstance(a.unit(value), bool)


@pytest.mark.parametrize("n", range(1, 7))
def test_grid_addition_is_associative_and_multiplication_is_not(n: int) -> None:
    """Exhaustive truth about ``grid(n)`` (instance-checked).

    Addition with an absorbing overflow is associative. Multiplication is associative
    only for n = 1: for n >= 2 a product that leaves the grid overflows, and overflow
    does not annihilate with zero, so (a b) 0 differs from a (b 0). Distributivity fails
    for every n: 0 (1 + 1) is the overflow element, while 0 * 1 + 0 * 1 is zero.
    """
    a = grid(n)
    carrier = list(a.carrier)  # type: ignore[call-overload]
    assert all(
        a.add(a.add(p, q), r) == a.add(p, a.add(q, r)) for p, q, r in product(carrier, repeat=3)
    )
    mul_associative = all(
        a.mul(a.mul(p, q), r) == a.mul(p, a.mul(q, r)) for p, q, r in product(carrier, repeat=3)
    )
    assert mul_associative == (n == 1)
    assert a.mul(a.zero, OVERFLOW) == OVERFLOW != a.zero
    distributive = all(
        a.mul(p, a.add(q, r)) == a.add(a.mul(p, q), a.mul(p, r))
        for p, q, r in product(carrier, repeat=3)
    )
    assert not distributive


@pytest.mark.parametrize("n", range(2, 7))
def test_modular_is_a_commutative_ring(n: int) -> None:
    """``modular(n)`` satisfies the commutative ring laws on its carrier (instance-checked)."""
    a = modular(n)
    carrier = list(a.carrier)  # type: ignore[call-overload]
    for p, q in product(carrier, repeat=2):
        assert a.add(p, q) in carrier and a.mul(p, q) in carrier
        assert a.add(p, q) == a.add(q, p) and a.mul(p, q) == a.mul(q, p)
    for p, q, r in product(carrier, repeat=3):
        assert a.add(a.add(p, q), r) == a.add(p, a.add(q, r))
        assert a.mul(a.mul(p, q), r) == a.mul(p, a.mul(q, r))
        assert a.mul(p, a.add(q, r)) == a.add(a.mul(p, q), a.mul(p, r))
    assert all(
        a.add(a.zero, p) == p and a.mul(a.one, p) == p and a.mul(a.zero, p) == 0 for p in carrier
    )
    a.structure().check_closed()
    assert sum(a.unit(p) for p in carrier) == 1


@pytest.mark.parametrize("bad", [0, -1])
def test_arithmetic_constructors_refuse_degenerate_parameters(bad: int) -> None:
    """Degenerate sizes are refused with ``ValueError`` (instance-checked)."""
    with pytest.raises(ValueError):
        grid(bad)
    with pytest.raises(ValueError):
        modular(bad)
    with pytest.raises(ValueError):
        modular(1)
    with pytest.raises(ValueError):
        float64(float("nan"))
    with pytest.raises(ValueError):
        float64(-1.0)


# ---------------------------------------------------------------------------------------
# Generative models
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Kind:
    """An arithmetic with an element pool and independent oracles for its predicates."""

    name: str
    arithmetic: Arithmetic
    elements: tuple[Element, ...]
    denominator: int
    nonneg: Callable[[Element], bool]
    unit: Callable[[Sequence[Element]], bool]

    def column(self, parts: Sequence[int]) -> list[Element]:
        """Elements for non-negative integer parts of the denominator, when defined."""
        if self.denominator == 0:
            return list(parts)
        if self.name.startswith("float"):
            return [p / self.denominator for p in parts]
        return [Fraction(p, self.denominator) for p in parts]


def _exact_sum_is_one(values: Sequence[Element]) -> bool:
    if any(v == OVERFLOW for v in values):
        return False
    return sum((Fraction(v) for v in values), Fraction(0)) == 1  # type: ignore[call-overload]


DYADIC = (-0.5, 0.0, 0.25, 0.5, 0.75, 1.0)
QUARTERS = tuple(Fraction(k, 4) for k in range(-2, 5))

KINDS = [
    Kind("modular3", exact(modular(3)), (0, 1, 2), 0, lambda _e: True, lambda xs: sum(xs) % 3 == 1),  # type: ignore[arg-type]
    Kind(
        "modular5",
        exact(modular(5)),
        (0, 1, 2, 3, 4),
        0,
        lambda _e: True,
        lambda xs: sum(xs) % 5 == 1,
    ),  # type: ignore[arg-type]
    Kind(
        "grid2",
        exact(grid(2)),
        tuple(grid(2).carrier),  # type: ignore[arg-type]
        2,
        lambda e: e != OVERFLOW,
        _exact_sum_is_one,
    ),
    Kind(
        "grid4",
        exact(grid(4)),
        tuple(grid(4).carrier),  # type: ignore[arg-type]
        4,
        lambda e: e != OVERFLOW,
        _exact_sum_is_one,
    ),
    Kind("float64", exact(float64()), DYADIC, 4, lambda e: e >= 0, _exact_sum_is_one),  # type: ignore[operator]
    Kind("rationals", exact(decimal_rationals()), QUARTERS, 4, lambda e: e >= 0, _exact_sum_is_one),  # type: ignore[operator]
]
FOLD_KINDS = [
    *KINDS,
    Kind(
        "float64dec",
        exact(float64()),
        (0.1, 0.2, 0.3, 0.4, 0.5, 0.7),
        10,
        lambda e: e >= 0,  # type: ignore[operator]
        _exact_sum_is_one,
    ),
]
kinds = st.sampled_from(KINDS)
fold_kinds = st.sampled_from(FOLD_KINDS)


@cache
def theories_for(
    sizes: tuple[tuple[str, int], ...], parameters: tuple[Parameter, ...], kind_name: str
) -> GenerativeTheories:
    """Cached theories: building the hard coding is the slow part of every example."""
    arithmetic = next(k.arithmetic for k in FOLD_KINDS if k.name == kind_name)
    return GenerativeTheories(Shape(dict(sizes), parameters), arithmetic)


def nest(draw: st.DrawFn, dims: tuple[int, ...], leaf: Callable[[], Element]) -> object:
    if not dims:
        return leaf()
    return tuple(nest(draw, dims[1:], leaf) for _ in range(dims[0]))


@st.composite
def model_tensors(draw: st.DrawFn, kind: Kind, need_d: bool = False) -> dict[str, object]:
    """Tensors for A and optionally B, C, D, E over the elements of an arithmetic.

    Probability tensors are, half of the time, built column by column so that they are
    accepted by the arithmetic's ``unit`` predicate, to reach both branches of the law
    sequents.
    """
    outcomes, states = draw(st.integers(1, 3)), draw(st.integers(1, 3))
    actions = draw(st.sampled_from([None, 1, 2]))
    normalized = draw(st.booleans())
    element = st.sampled_from(kind.elements)

    def draw_column(n: int) -> list[Element]:
        if not normalized:
            return [draw(element) for _ in range(n)]
        if kind.denominator == 0:
            modulus = len(kind.elements)
            head = [draw(element) for _ in range(n - 1)]
            return [*head, (1 - sum(head)) % modulus]  # type: ignore[call-overload]
        cuts = sorted(draw(st.integers(0, kind.denominator)) for _ in range(n - 1))
        edges = [0, *cuts, kind.denominator]
        return kind.column([b - a for a, b in zip(edges, edges[1:], strict=False)])

    def law(first: int, rest: tuple[int, ...]) -> object:
        """A tensor of shape ``(first, *rest)`` that is a law along its first axis."""
        columns = {idx: draw_column(first) for idx in product(*(range(n) for n in rest))}

        def build(i: int, prefix: tuple[int, ...]) -> object:
            if len(prefix) == len(rest):
                return columns[prefix][i]
            return tuple(build(i, (*prefix, j)) for j in range(rest[len(prefix)]))

        return tuple(build(i, ()) for i in range(first))

    tensors: dict[str, object] = {"A": law(outcomes, (states,))}
    if actions is not None and draw(st.booleans()):
        tensors["B"] = law(states, (states, actions))
    elif draw(st.booleans()):
        tensors["B"] = law(states, (states,))
    if draw(st.booleans()):
        tensors["C"] = nest(draw, (outcomes,), lambda: draw(element))
    if need_d or draw(st.booleans()):
        tensors["D"] = law(states, ())
    if actions is not None and draw(st.booleans()):
        tensors["E"] = law(actions, ())
    if "B" not in tensors and actions is not None and "E" not in tensors:
        tensors["E"] = law(actions, ())
    return tensors


def columns_of(tensor: object, parameter: Parameter, sizes: dict[str, int]) -> list[list[Element]]:
    """The entries of a probability tensor grouped along its law axis (axis zero)."""
    others = [range(sizes[s]) for s in parameter.axes[1:]]
    return [
        [entry(tensor, (i, *rest)) for i in range(sizes[parameter.axes[0]])]  # type: ignore[arg-type]
        for rest in product(*others)
    ]


@cfg(60)
@given(kinds, st.data())
def test_shape_of_recovers_the_generated_dimensions(kind: Kind, data: st.DataObject) -> None:
    """``shape_of`` reads the sizes, tensors and entry count of generated tensors."""
    tensors = data.draw(model_tensors(kind))
    shape = shape_of(tensors)  # type: ignore[arg-type]
    assert {p.name for p in shape.parameters} == set(tensors)
    total = 0
    for p in shape.parameters:
        cells = 1
        for sort in p.axes:
            cells *= shape.sizes[sort]
        total += cells
    assert shape.entry_count == total
    assert shape.sizes[OUTCOME] == len(tensors["A"])  # type: ignore[arg-type]
    assert shape.sizes[STATE] == len(tensors["A"][0])  # type: ignore[index]
    three_axis_b = "B" in tensors and len(shape_dims(tensors["B"])) == 3
    assert (ACTION in shape.sizes) == (three_axis_b or "E" in tensors)


@cfg(40)
@given(kinds, st.data())
def test_every_tensor_assignment_models_the_architecture(kind: Kind, data: st.DataObject) -> None:
    """``model(t)`` satisfies the architecture theory for every tensor t (instance-checked).

    The architecture hard codes only the index sets and the arithmetic, so every
    assignment of arithmetic values to the entries is a model, whether or not it is a
    probability law.
    """
    tensors = data.draw(model_tensors(kind))
    shape = shape_of(tensors)  # type: ignore[arg-type]
    theories = theories_for(tuple(shape.sizes.items()), shape.parameters, kind.name)
    model = theories.model(tensors)  # type: ignore[arg-type]
    assert model.violations(theories.architecture) == []
    for sort in theories.hard_coded_sorts:
        assert model.is_finite(sort)


@cfg(60)
@given(kinds, st.data())
def test_stochastic_models_are_exactly_the_unit_tensors(kind: Kind, data: st.DataObject) -> None:
    """``model(t)`` models the stochastic theory iff every law column is non-negative and unit.

    The set of violated sequent names is compared with a direct computation: tensor
    ``P`` violates ``nonneg:P`` iff some entry is not non-negative, and ``unit:P`` iff
    some column along the law axis does not sum to one. Oracles are independent of the
    sequents: exact fractions, or the modulus.
    """
    tensors = data.draw(model_tensors(kind))
    shape = shape_of(tensors)  # type: ignore[arg-type]
    theories = theories_for(tuple(shape.sizes.items()), shape.parameters, kind.name)
    model = theories.model(tensors)  # type: ignore[arg-type]
    expected = set()
    for parameter in shape.parameters:
        if parameter.law_axis is None:
            continue
        columns = columns_of(tensors[parameter.name], parameter, dict(shape.sizes))
        if not all(kind.nonneg(e) for column in columns for e in column):
            expected.add(f"nonneg:{parameter.name}")
        if not all(kind.unit(column) for column in columns):
            expected.add(f"unit:{parameter.name}")
    found = {s.name for s, _ in model.violations(theories.stochastic)}
    event(f"{kind.name} stochastic={not expected}")
    assert found == expected
    assert model.is_model(theories.stochastic) == (not expected)


@cfg(60)
@given(fold_kinds, st.data())
def test_stochastic_unit_agrees_with_the_arithmetic_fold(kind: Kind, data: st.DataObject) -> None:
    """The ``unit`` sequent folds from the left with the arithmetic's own addition.

    A second oracle for the previous test that uses the arithmetic's ``add`` and
    ``unit`` directly. It also covers decimal floats, where addition is not associative,
    so a right fold would disagree with the theory on some columns.
    """
    tensors = data.draw(model_tensors(kind))
    shape = shape_of(tensors)  # type: ignore[arg-type]
    theories = theories_for(tuple(shape.sizes.items()), shape.parameters, kind.name)
    model = theories.model(tensors)  # type: ignore[arg-type]
    a = kind.arithmetic
    failing = {
        s.name for s, _ in model.violations(theories.stochastic) if s.name.startswith("unit")
    }
    expected = set()
    for parameter in shape.parameters:
        if parameter.law_axis is None:
            continue
        for column in columns_of(tensors[parameter.name], parameter, dict(shape.sizes)):
            total = reduce(a.add, column) if column else a.zero
            if not a.unit(total):
                expected.add(f"unit:{parameter.name}")
    assert failing == expected


@cfg(60)
@given(kinds, st.data())
def test_model_of_fixed_theory_iff_tensors_agree(kind: Kind, data: st.DataObject) -> None:
    """``model(t)`` models ``fixed(u)`` iff t and u agree entry by entry (Theorem 4.14).

    The second tensor is either t itself, t with one entry replaced, or independent. The
    check is made on the architecture base and on the stochastic base. ``model`` is asked
    with ``also_naming=u`` so that, over the unlisted arithmetics (float64, rationals), it
    interprets the constants of both tensors and the question has a plain answer.
    """
    first = data.draw(model_tensors(kind))
    shape = shape_of(first)  # type: ignore[arg-type]
    theories = theories_for(tuple(shape.sizes.items()), shape.parameters, kind.name)
    mode = data.draw(st.sampled_from(["same", "tweak", "other"]))
    if mode == "same":
        second = first
    elif mode == "tweak":
        name = data.draw(st.sampled_from(sorted(first)))
        flat = _flatten(first[name])
        position = data.draw(st.integers(0, len(flat) - 1))
        flat[position] = data.draw(st.sampled_from(kind.elements))
        second = {**first, name: _unflatten(flat, shape_dims(first[name]))}
    else:
        second = data.draw(model_tensors(kind))
        if shape_of(second).parameters != shape.parameters or shape_of(second).sizes != shape.sizes:  # type: ignore[arg-type]
            return
    model = theories.model(first, also_naming=second)  # type: ignore[arg-type]
    equal = _flatten_all(first) == _flatten_all(second)  # type: ignore[arg-type]
    event(f"{mode} equal={equal}")
    arch_fixed = theories.fixed(second, theories.architecture)  # type: ignore[arg-type]
    assert model.is_model(arch_fixed) == equal
    both = theories.fixed(second)  # type: ignore[arg-type]
    stochastic = model.is_model(theories.stochastic)
    assert model.is_model(both) == (equal and stochastic)


def shape_dims(tensor: object) -> tuple[int, ...]:
    dims = []
    while isinstance(tensor, tuple):
        dims.append(len(tensor))
        tensor = tensor[0] if tensor else None
    return tuple(dims)


def _flatten(tensor: object) -> list[Element]:
    if isinstance(tensor, tuple):
        return [leaf for part in tensor for leaf in _flatten(part)]
    return [tensor]  # type: ignore[list-item]


def _flatten_all(tensors: dict[str, object]) -> list[tuple[str, Element]]:
    return [(name, leaf) for name in sorted(tensors) for leaf in _flatten(tensors[name])]


def _unflatten(flat: list[Element], dims: tuple[int, ...]) -> object:
    it = iter(flat)

    def build(rest: tuple[int, ...]) -> object:
        if not rest:
            return next(it)
        return tuple(build(rest[1:]) for _ in range(rest[0]))

    return build(dims)


def direct_prediction(kind: Kind, tensors: dict[str, object], outcome: int, states: int) -> Element:
    """``sum_s A[o, s] * D[s]`` by a left fold with the arithmetic's own operations."""
    a = kind.arithmetic
    products = [
        a.mul(entry(tensors["A"], (outcome, s)), entry(tensors["D"], (s,))) for s in range(states)
    ]  # type: ignore[arg-type]
    return reduce(a.add, products) if products else a.zero


@cfg(60)
@given(fold_kinds, st.data())
def test_evaluation_reduct_is_the_direct_fold(kind: Kind, data: st.DataObject) -> None:
    """The evaluation reduct of ``model(t)`` is the prediction ``fold_s A(o,s) D(s)``.

    Its outcome-law operation ``p`` agrees with a direct left fold computed with the
    arithmetic's own operations, and the satisfaction condition holds for every sequent
    of the outcome-law theory.
    """
    tensors = data.draw(model_tensors(kind, need_d=True))
    shape = shape_of(tensors)  # type: ignore[arg-type]
    theories = theories_for(tuple(shape.sizes.items()), shape.parameters, kind.name)
    model = theories.model(tensors)  # type: ignore[arg-type]
    reduct = theories.evaluation.reduct(model)
    outcomes = theories.shape.indices(OUTCOME)
    for o, name in enumerate(outcomes):
        got = reduct.apply("p", (name,))
        assert got == direct_prediction(kind, tensors, o, shape.sizes[STATE])
    for sequent in theories.outcome_laws.sequents:
        translated = theories.evaluation.sequent(sequent)
        assert reduct.satisfies(sequent) == model.satisfies(translated)


@cfg(60)
@given(st.sampled_from(["modular3", "modular5", "float64", "rationals"]), st.data())
def test_prediction_of_a_stochastic_model_is_a_law(kind_name: str, data: st.DataObject) -> None:
    """Over a ring or exact dyadic arithmetic the prediction is a probability law.

    If A and D are stochastic then ``p(o) = sum_s A(o,s) D(s)`` has total one, so
    ``evaluation`` preserves every sequent of the outcome-law theory in that model
    (instance-checked; it is the interpretation-of-theories property for the model).
    The ring case uses distributivity, the dyadic cases use exact arithmetic. It fails
    for ``grid(n)`` with n >= 2; see ``test_kernel_adversarial``.
    """
    kind = next(k for k in KINDS if k.name == kind_name)
    tensors = data.draw(model_tensors(kind, need_d=True))
    shape = shape_of(tensors)  # type: ignore[arg-type]
    theories = theories_for(tuple(shape.sizes.items()), shape.parameters, kind.name)
    model = theories.model(tensors)  # type: ignore[arg-type]
    event(f"stochastic={model.is_model(theories.stochastic)}")
    if not (model.is_model(theories.stochastic)):
        return
    assert theories.evaluation.unpreserved(model) == []
    assert theories.evaluation.reduct(model).is_model(theories.outcome_laws)


TINY = [exact(modular(2)), exact(modular(3)), exact(grid(1)), exact(grid(2))]


@pytest.mark.parametrize("arithmetic", TINY, ids=[a.name for a in TINY])
def test_enumerated_architecture_models_are_distinct_and_complete(arithmetic: Arithmetic) -> None:
    """``enumerate_architecture`` lists ``|R| ** entries`` distinct models (instance-checked).

    Checked on the smallest shape, one outcome and one state with a likelihood and a prior,
    over four finite arithmetics. Each listed tensor assignment models the architecture.
    """
    shape = Shape(
        {OUTCOME: 1, STATE: 1},
        (Parameter("A", (OUTCOME, STATE), 0), Parameter("D", (STATE,), 0)),
    )
    theories = GenerativeTheories(shape, arithmetic)
    carrier = theories.base.elements("R")
    produced = list(theories.enumerate_architecture())
    assert len(produced) == len(carrier) ** shape.entry_count
    assert len({repr(t) for t in produced}) == len(produced)
    for tensors in produced:
        assert theories.model(tensors).violations(theories.architecture) == []
