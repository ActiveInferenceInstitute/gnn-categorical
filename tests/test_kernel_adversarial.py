"""Hand-written edge cases that probe the kernel for defects.

Every test states the correct behavior. A test that would fail against the kernel is
marked ``xfail(strict=True)`` with a ``KERNEL DEFECT`` reason, so the suite stays green
while the defect is recorded and the strict flag makes the test fail loudly when the
kernel is fixed. The marker is then removed and the test stays as a regression test: most
tests below were such defect probes and now guard a fix. A passing test is a probed
behavior that turned out correct, or a pinned design choice whose docstring says so.

Claim status of each test: "instance-checked" (exact computation on the stated finite
case) unless the docstring says otherwise.
"""

from __future__ import annotations

import dataclasses
from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest

from categorical_gnn.arithmetic import (
    OVERFLOW,
    decimal_rationals,
    float64,
    grid,
    modular,
)
from categorical_gnn.category import (
    Arrow,
    CategoryError,
    Instance,
    Presentation,
    is_natural,
)
from categorical_gnn.category import (
    Path as CatPath,
)
from categorical_gnn.generative import (
    ACTION,
    OUTCOME,
    STATE,
    GenerativeTheories,
    Parameter,
    Shape,
    ShapeError,
    dimensions,
    exact,
    shape_of,
)
from categorical_gnn.gnn_io import MODELS, GnnError, action_outer, connection_schema, load
from categorical_gnn.hardcode import constant_name, hard_code, with_constants
from categorical_gnn.logic import (
    BOTTOM,
    TOP,
    And,
    App,
    Eq,
    Exists,
    LogicError,
    Operation,
    Pred,
    Predicate,
    Sequent,
    Signature,
    Theory,
    Var,
    check_sequent,
    free_variables,
)
from categorical_gnn.morphisms import (
    Interpretation,
    impose_equation,
    inclusion,
    pushout,
    substitute,
    substitute_formula,
)
from categorical_gnn.structures import (
    Intensional,
    Structure,
    StructureError,
    enumerate_structures,
    homomorphisms,
    isomorphic,
    operation_table,
    table_structure,
)

X = "X"
x, y = Var("x", X), Var("y", X)
UNARY = Signature((X,), (Operation("f", (X,), X),), (Predicate("P", (X,)),))
BARE = Signature((X,))

NAMES = sorted(p.stem for p in MODELS.glob("*.md") if p.stem not in {"README", "AGENTS"})


# ---------------------------------------------------------------------------------------
# Empty carriers
# ---------------------------------------------------------------------------------------


def test_closure_axiom_is_valid_exactly_on_an_empty_sort() -> None:
    """``top |- bottom`` in context x holds on an empty sort and fails on any non-empty one."""
    closure = Sequent((x,), TOP, BOTTOM, "closure")
    assert table_structure(BARE, {X: ()}).satisfies(closure)
    assert not table_structure(BARE, {X: (0,)}).satisfies(closure)


def test_empty_context_product_has_one_assignment_even_over_empty_sorts() -> None:
    """A closed sequent is evaluated once: ``top |- bottom`` fails on an empty structure.

    The empty product of carriers is a one-point set, so the empty assignment exists even
    when a sort of the signature has no elements. An existential over an empty sort is false.
    """
    empty = table_structure(BARE, {X: ()})
    assert empty.counterexample(Sequent((), TOP, BOTTOM)) == {}
    assert not empty.satisfies_formula(Exists(x, TOP), {})
    assert empty.satisfies(Sequent((), Exists(x, TOP), BOTTOM))
    assert not empty.satisfies(Sequent((), TOP, Exists(x, TOP)))
    assert list(empty.assignments(())) == [{}]
    assert list(empty.assignments((x,))) == []


def test_hard_coding_an_empty_sort() -> None:
    """The hard coding of an empty sort is ``top |- bottom``, whose models are the empty sets."""
    empty = table_structure(BARE, {X: ()})
    theory = hard_code(empty, "Empty")
    assert [s.conclusion for s in theory.sequents] == [BOTTOM]
    assert with_constants(empty).is_model(theory)
    assert not table_structure(BARE, {X: (0,)}).is_model(theory)


def test_homomorphisms_out_of_and_into_the_empty_set() -> None:
    """There is one map from the empty set, none into it from a non-empty set."""
    empty = table_structure(BARE, {X: ()})
    point = table_structure(BARE, {X: (0,)})
    assert len(list(homomorphisms(empty, point))) == 1
    assert list(homomorphisms(point, empty)) == []
    assert isomorphic(empty, empty)
    assert not isomorphic(empty, point)


def test_constants_cannot_inhabit_an_empty_sort() -> None:
    """A nullary operation into an empty sort has no value, and is refused loudly."""
    signature = Signature((X,), (Operation("c", (), X),))
    with pytest.raises(StructureError):
        table_structure(signature, {X: ()}, {"c": {(): 0}})
    with pytest.raises(StructureError):
        table_structure(signature, {X: ()}, {"c": {}})
    assert list(enumerate_structures(signature, {X: ()})) == []


def test_unary_operation_on_an_empty_sort_has_one_empty_table() -> None:
    """A function from the empty set is unique, so the enumeration finds one structure."""
    signature = Signature((X,), (Operation("f", (X,), X),))
    found = list(enumerate_structures(signature, {X: ()}))
    assert len(found) == 1 and operation_table(found[0], "f") == {}


# ---------------------------------------------------------------------------------------
# Constant names
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "elements",
    [(1, "1"), (0.5, "0.5"), (Fraction(1, 2), "Fraction(1, 2)"), ("None", None)],
    ids=["int-str", "float-str", "fraction-str", "none-str"],
)
def test_distinct_elements_with_equal_reprs_get_distinct_constants(
    elements: tuple[object, ...],
) -> None:
    """Distinct elements must get distinct constants, so the structure models its own coding.

    ``constant_name`` once formatted a non-string element with ``repr`` and a string as
    is, so the integer 1 and the string ``"1"`` both became ``"X:1"``. The duplicate
    declarations were merged silently by ``Signature.extend``, which left one constant and
    a ``distinct`` sequent ``c = c |- bottom``: the theory had no model.
    """
    model = table_structure(BARE, {X: elements})
    assert with_constants(model).is_model(hard_code(model, "Coded"))


def test_colons_in_sort_names_do_not_collide_across_sorts() -> None:
    """Element ``b`` of sort ``S:a`` and element ``a:b`` of sort ``S`` need different constants.

    Both were once named ``"S:a:b"`` and the theory could not be built (``LogicError``).
    """
    signature = Signature(("S", "S:a"))
    model = table_structure(signature, {"S": ("a:b",), "S:a": ("b",)})
    assert with_constants(model).is_model(hard_code(model, "Coded"))


def test_a_remaining_name_collision_is_refused_loudly() -> None:
    """Two elements that still map to one constant name raise ``StructureError``.

    An element of type ``T`` whose ``repr`` is ``x``, in sort ``S``, is named ``S:T:x``, and
    the string ``"x"`` in the sort ``S:T`` is named ``S:T:x`` too. The kernel does not
    merge them silently: hard coding refuses the structure.
    """

    class T:
        def __repr__(self) -> str:
            return "x"

    model = table_structure(Signature(("S", "S:T")), {"S": (T(),), "S:T": ("x",)})
    with pytest.raises(StructureError, match="not unique"):
        hard_code(model, "Coded")
    with pytest.raises(StructureError, match="not unique"):
        with_constants(model)


def test_colons_in_element_names_are_harmless() -> None:
    """Elements whose names contain the separator still get distinct constants."""
    model = table_structure(BARE, {X: ("a", "a:b", "a:b:c", ":")})
    names = {constant_name(X, e) for e in model.elements(X)}
    assert len(names) == 4
    assert with_constants(model).is_model(hard_code(model, "Coded"))


@pytest.mark.parametrize("pair", [(1, True), (1, 1.0), (1, Fraction(1)), (0.0, -0.0)])
def test_python_equal_elements_are_refused_as_duplicates(pair: tuple[object, object]) -> None:
    """Elements that compare equal and hash equal cannot share a carrier."""
    with pytest.raises(StructureError):
        table_structure(BARE, {X: pair})


def test_unicode_names_survive_hard_coding_and_translation() -> None:
    """Non-ASCII element, sort, variable and symbol names work throughout."""
    sort = "Σ"
    signature = Signature((sort,), (Operation("φ", (sort,), sort),), (Predicate("Π", (sort,)),))
    ξ = Var("ξ", sort)
    model = table_structure(
        signature, {sort: ("é", "日本")}, {"φ": {("é",): "日本", ("日本",): "é"}}, {"Π": {("é",)}}
    )
    theory = hard_code(model, "Θ")
    assert with_constants(model).is_model(theory)
    sequent = Sequent((ξ,), Pred("Π", (ξ,)), Pred("Π", (App("φ", (App("φ", (ξ,)),)),)), "σ")
    check_sequent(signature, sequent)
    assert model.satisfies(sequent)
    identity = inclusion(Theory("T", signature), Theory("T", signature))
    assert identity.sequent(sequent) == sequent
    assert identity.term(App("φ", (ξ,))) == App("φ", (ξ,))


# ---------------------------------------------------------------------------------------
# Structures built directly
# ---------------------------------------------------------------------------------------


def test_out_of_carrier_values_are_caught_by_check_closed_and_table_structure() -> None:
    """A direct ``Structure`` is unchecked until ``check_closed``; ``table_structure`` checks.

    This is a design choice of the module (its docstring points to ``table_structure``).
    An operation that returns a value outside its carrier is reported by ``check_closed``
    and by ``table_structure`` and is silently accepted by ``satisfies``.
    """
    signature = Signature((X,), (Operation("f", (X,), X),))
    direct = Structure(signature, {X: (0, 1)}, {"f": lambda _a: 5}, {})
    with pytest.raises(StructureError):
        direct.check_closed()
    assert direct.satisfies(Sequent((x,), TOP, Eq(App("f", (x,)), App("f", (x,)))))
    with pytest.raises(StructureError):
        table_structure(signature, {X: (0, 1)}, {"f": {(0,): 5, (1,): 0}})
    with pytest.raises(StructureError):
        table_structure(signature, {X: (0, 1)}, {"f": {(0,): 1}})
    with pytest.raises(StructureError):
        table_structure(UNARY, {X: (0,)}, {"f": {(0,): 0}}, {"P": {(7,)}})
    with pytest.raises(StructureError):
        table_structure(UNARY, {X: (0,)}, {"f": {(0,): 0}}, {"P": {(0, 0)}})


def test_structures_need_exactly_their_declared_symbols() -> None:
    """Missing or extra carriers, operations and predicates are refused."""
    with pytest.raises(StructureError):
        Structure(UNARY, {}, {"f": lambda a: a[0]}, {"P": lambda _a: True})
    with pytest.raises(StructureError):
        Structure(UNARY, {X: (0,)}, {}, {"P": lambda _a: True})
    with pytest.raises(StructureError):
        Structure(UNARY, {X: (0,)}, {"f": lambda a: a[0]}, {})


def test_intensional_sorts_are_never_enumerated() -> None:
    """Quantifying over or listing an intensional carrier is a ``StructureError``."""
    odd = Intensional("odd", lambda n: isinstance(n, int) and n % 2 == 1)
    structure = Structure(BARE, {X: odd}, {}, {})
    assert structure.is_finite(X) is False and 3 in odd and 4 not in odd
    with pytest.raises(StructureError):
        structure.satisfies(Sequent((x,), TOP, TOP))
    with pytest.raises(StructureError):
        structure.satisfies_formula(Exists(x, TOP), {})
    with pytest.raises(StructureError):
        hard_code(structure, "Odd")
    assert structure.satisfies(Sequent((), TOP, TOP))


# ---------------------------------------------------------------------------------------
# Theories, sequents, signatures
# ---------------------------------------------------------------------------------------


def test_theory_extend_keeps_a_repeated_sequent_once() -> None:
    """``Theory.extend`` drops a sequent equal to one already present, within and across calls."""
    sequent = Sequent((x,), TOP, Eq(x, x), "refl")
    theory = Theory("T", BARE, (sequent,))
    assert theory.extend("T", sequents=[sequent, sequent]).sequents == (sequent,)
    other = Sequent((x,), TOP, Eq(x, x), "other")
    assert theory.extend("T", sequents=[other, other]).sequents == (sequent, other)


def test_sequent_names_are_part_of_equality() -> None:
    """Two sequents equal up to their name are different, so ``extend`` keeps both.

    This is a pinned design choice, not a defect: the name is a label and the dataclass
    equality includes it. The semantic effect is nil, since validity ignores names.
    """
    one = Sequent((x,), TOP, Eq(x, x), "a")
    two = dataclasses.replace(one, name="b")
    assert one != two
    assert len(Theory("T", BARE).extend("T", sequents=[one, two]).sequents) == 2
    model = table_structure(BARE, {X: (0, 1)})
    assert model.satisfies(one) == model.satisfies(two)


def test_signature_equality_follows_declaration_order() -> None:
    """Signatures that declare the same symbols in another order compare unequal.

    Pinned design choice: ``includes`` is set based, equality is tuple based, and
    ``is_homomorphism`` demands equality, so structures for the same symbols in another
    order cannot be compared by homomorphism.
    """
    one, two = Signature(("A", "B")), Signature(("B", "A"))
    assert one != two and one.includes(two) and two.includes(one)
    left = table_structure(one, {"A": (0,), "B": (0,)})
    right = table_structure(two, {"A": (0,), "B": (0,)})
    with pytest.raises(StructureError):
        isomorphic(left, right)


def test_signature_and_sequent_validation() -> None:
    """Undeclared sorts, repeated symbols and a missing context variable are refused."""
    with pytest.raises(LogicError, match="duplicate sort"):
        Signature(("A", "A"))
    with pytest.raises(LogicError, match="undeclared sorts"):
        Signature(("A",), (Operation("f", ("A",), "B"),))
    with pytest.raises(LogicError, match="duplicate predicate"):
        Signature(("A",), (), (Predicate("P", ("A",)), Predicate("P", ())))
    with pytest.raises(LogicError, match="out of its context"):
        Theory("T", BARE, (Sequent((), TOP, Eq(x, x)),))
    with pytest.raises(LogicError, match="duplicate context variable"):
        Theory("T", BARE, (Sequent((x, x), TOP, TOP),))
    with pytest.raises(LogicError, match="undeclared sort"):
        Theory("T", BARE, (Sequent((Var("x", "Z"),), TOP, TOP),))
    with pytest.raises(LogicError, match="redeclared"):
        BARE.extend(operations=[Operation("f", (X,), X)]).extend(
            operations=[Operation("f", (X, X), X)]
        )


def test_free_variables_respect_quantifier_scope_and_sort() -> None:
    """A bound variable is not free, and variables of different sorts with one name differ."""
    other = Var("x", "Z")
    formula = And((Eq(x, x), Exists(x, Eq(x, x)), Eq(other, other)))
    assert free_variables(formula) == {x, other}
    assert free_variables(Exists(x, Eq(x, y))) == {y}


# ---------------------------------------------------------------------------------------
# Interpretations
# ---------------------------------------------------------------------------------------

SOURCE = Theory("Source", Signature((X,), (Operation("h", (X, X), X),), (Predicate("R", (X, X)),)))
TARGET = Theory("Target", Signature((X,), (Operation("m", (X, X), X),), (Predicate("Q", (X, X)),)))


def test_default_images_must_exist_in_the_target() -> None:
    """An operation, predicate or sort absent from the target is refused at construction."""
    with pytest.raises(LogicError):
        Interpretation(SOURCE, TARGET)
    with pytest.raises(LogicError):
        Interpretation(SOURCE, TARGET, operations={"h": ((x, y), App("m", (x, y)))})
    with pytest.raises(LogicError):
        Interpretation(SOURCE, TARGET, sorts={X: "Z"}, operations={"h": ((x, y), App("m", (x, y)))})
    Interpretation(
        SOURCE,
        TARGET,
        operations={"h": ((x, y), App("m", (x, y)))},
        predicates={"R": ((x, y), Pred("Q", (x, y)))},
    )


def test_explicit_images_are_checked_for_sorts_and_parameters() -> None:
    """Wrong parameter sorts, a wrong result sort and an undeclared variable are refused."""
    z = Var("z", "Z")
    two = Theory(
        "Two", Signature((X, "Z"), (Operation("m", (X, X), X),), (Predicate("Q", (X, X)),))
    )
    ok_pred = {"R": ((x, y), Pred("Q", (x, y)))}
    with pytest.raises(LogicError):
        Interpretation(
            SOURCE, two, operations={"h": ((x, z), App("m", (x, x)))}, predicates=ok_pred
        )
    with pytest.raises(LogicError):
        Interpretation(SOURCE, two, operations={"h": ((x, y), x)}, predicates={"R": ((x,), TOP)})
    with pytest.raises(LogicError):
        Interpretation(
            SOURCE, two, operations={"h": ((x, y), App("m", (x, Var("w", X))))}, predicates=ok_pred
        )
    with pytest.raises(LogicError):
        Interpretation(
            SOURCE,
            two,
            operations={"h": ((x, y), x)},
            predicates={"R": ((x, y), Pred("Q", (x, Var("w", X))))},
        )


def test_default_parameter_names_clash_with_user_variables_harmlessly() -> None:
    """User variables named like the default parameters ``_0`` and ``_1`` are not confused.

    The default image of the binary ``h`` is ``h(_0, _1)``. Translating ``h(_1, _0)`` must
    swap the arguments by simultaneous substitution, and the reduct must agree.
    """
    swap = App("h", (Var("_1", X), Var("_0", X)))
    identity = Interpretation(SOURCE, SOURCE)
    assert identity.term(swap) == swap
    model = table_structure(
        SOURCE.signature,
        {X: (0, 1, 2)},
        {"h": {(a, b): (2 * a + b) % 3 for a, b in product(range(3), repeat=2)}},
        {"R": set()},
    )
    reduct = identity.reduct(model)
    for a, b in product(range(3), repeat=2):
        env = {Var("_0", X): a, Var("_1", X): b}
        assert reduct.evaluate(swap, env) == (2 * b + a) % 3


def test_explicit_parameters_named_like_user_variables_substitute_simultaneously() -> None:
    """Formal parameters ``x, y`` and user variables ``y, x`` do not interfere.

    ``h(a, b) := m(b, a)`` with parameters named ``x`` and ``y`` translates the source
    term ``h(y, x)`` to ``m(x, y)``, not ``m(y, y)`` or ``m(x, x)``.
    """
    swap = Interpretation(
        SOURCE,
        TARGET,
        operations={"h": ((x, y), App("m", (y, x)))},
        predicates={"R": ((x, y), Pred("Q", (y, x)))},
    )
    assert swap.term(App("h", (y, x))) == App("m", (x, y))
    assert swap.formula(Pred("R", (y, x))) == Pred("Q", (x, y))
    assert swap.formula(Pred("R", (x, x))) == Pred("Q", (x, x))


def test_a_parameter_that_occurs_in_its_own_image_is_substituted_once() -> None:
    """``g(x) := f(x)`` with parameter ``x``: ``g(g(x))`` becomes ``f(f(x))`` and stops there.

    Substitution is simultaneous and not iterated, so a parameter that occurs in its own
    image does not loop or grow.
    """
    src = Theory("Src", Signature((X,), (Operation("g", (X,), X),), (Predicate("P", (X,)),)))
    tgt = Theory("Tgt", Signature((X,), (Operation("f", (X,), X),), (Predicate("Q", (X,)),)))
    interp = Interpretation(
        src,
        tgt,
        operations={"g": ((x,), App("f", (x,)))},
        predicates={"P": ((x,), And((Pred("Q", (x,)), Pred("Q", (App("f", (x,)),)))))},
    )
    gg = App("g", (App("g", (x,)),))
    assert interp.term(gg) == App("f", (App("f", (x,)),))
    once = substitute(x, {x: App("f", (x,))})
    assert once == App("f", (x,))
    assert interp.formula(Pred("P", (gg,))) == And(
        (
            Pred("Q", (App("f", (App("f", (x,)),)),)),
            Pred("Q", (App("f", (App("f", (App("f", (x,)),)),)),)),
        )
    )


def test_formulae_substitute_through_a_quantifier_that_shadows_the_key() -> None:
    """Substituting for ``x`` leaves the body of ``exists x`` alone."""
    formula = Exists(x, Pred("P", (x,)))
    assert substitute_formula(formula, {x: App("f", (y,))}) == formula
    assert substitute_formula(Pred("P", (x,)), {x: y}) == Pred("P", (y,))


def test_reduct_demands_a_model_of_the_target_signature() -> None:
    """A structure that does not interpret the target signature has no reduct."""
    interp = Interpretation(Theory("T", UNARY), Theory("T", UNARY))
    with pytest.raises(StructureError):
        interp.reduct(table_structure(BARE, {X: (0,)}))
    with pytest.raises(LogicError):
        inclusion(Theory("T", UNARY), Theory("B", BARE))


def test_pushout_and_impose_equation_refuse_ill_formed_input() -> None:
    """Unshared clashes, uncontained shared parts and open terms are refused."""
    shared = Theory("S", BARE)
    left = Theory("L", Signature((X,), (Operation("g", (X,), X),)))
    right = Theory("R", Signature((X,), (Operation("g", (X,), X),)))
    with pytest.raises(LogicError):
        pushout("LR", left, right, shared)
    with pytest.raises(LogicError):
        pushout("LR", left, shared, left)
    clash = Theory("C", Signature((X,), (Operation("g", (X, X), X),)))
    with pytest.raises(LogicError):
        pushout("LR", left, clash, Theory("S", Signature((X,), (Operation("g", (X,), X),))))
    with pytest.raises(LogicError):
        impose_equation(left, x, App("g", (x,)))
    with pytest.raises(LogicError):
        impose_equation(Theory("L", Signature((X, "Z"), (Operation("c", (), X),))), App("c"), x)


def test_pushout_keeps_both_names_of_a_shared_sequent() -> None:
    """A sequent shared by two theories under different names appears twice in the pushout.

    Pinned consequence of name-sensitive sequent equality. The glued theory has the same
    models as the one with the duplicate removed.
    """
    one = Sequent((x,), TOP, Eq(x, x), "left-name")
    two = dataclasses.replace(one, name="right-name")
    shared = Theory("S", BARE)
    left, right = Theory("L", BARE, (one,)), Theory("R", BARE, (two,))
    assert len(pushout("LR", left, right, shared).sequents) == 2


# Regression tests for defects found by probing and since fixed in the kernel.


def test_sort_collapse_does_not_identify_distinct_variables() -> None:
    """Satisfaction condition with ``A, B -> C``: ``exists x:A. R(x:A, x:B)``.

    The source variables ``x:A`` and ``x:B`` are distinct, since a variable is a name and
    a sort. ``Interpretation.variable`` once renamed only the sort, so both became ``x:C``
    and the translation was ``exists x. Q(x, x)``, in which the free variable had been
    captured. With ``Q = {(0, 1)}`` and ``x:B = 1`` the source formula holds in the reduct
    and that translation failed in the model.
    """
    src = Theory("S", Signature(("A", "B"), (), (Predicate("R", ("A", "B")),)))
    tgt = Theory("T", Signature(("C",), (), (Predicate("Q", ("C", "C")),)))
    p, q = Var("p", "C"), Var("q", "C")
    interp = Interpretation(
        src,
        tgt,
        sorts={"A": "C", "B": "C"},
        predicates={"R": ((p, q), Pred("Q", (p, q)))},
    )
    model = table_structure(tgt.signature, {"C": (0, 1)}, predicates={"Q": {(0, 1)}})
    reduct = interp.reduct(model)
    xa, xb = Var("x", "A"), Var("x", "B")
    formula = Exists(xa, Pred("R", (xa, xb)))
    for value in (0, 1):
        assert reduct.satisfies_formula(formula, {xb: value}) == model.satisfies_formula(
            interp.formula(formula), {interp.variable(xb): value}
        )


def test_translation_renames_bound_variables_instead_of_refusing() -> None:
    """``P(y)`` with ``P(_0) := exists y. Q(_0, y)`` has the translation ``exists y'. Q(y, y')``.

    Every source formula has a translation. The kernel once substituted ``_0 := y`` under
    the binder ``y`` and refused with ``LogicError`` (capture) instead of renaming the bound
    variable, so a valid source sequent that used the name ``y`` could not be translated.
    """
    src = Theory("S", Signature((X,), (), (Predicate("P", (X,)),)))
    tgt = Theory("T", Signature((X,), (), (Predicate("Q", (X, X)),)))
    param = Var("_0", X)
    interp = Interpretation(
        src, tgt, predicates={"P": ((param,), Exists(y, Pred("Q", (param, y))))}
    )
    translated = interp.formula(Pred("P", (y,)))
    model = table_structure(tgt.signature, {X: (0, 1)}, predicates={"Q": {(0, 1)}})
    reduct = interp.reduct(model)
    for value in (0, 1):
        assert reduct.satisfies_formula(Pred("P", (y,)), {y: value}) == model.satisfies_formula(
            translated, {interp.variable(y): value}
        )


def test_substitution_for_a_variable_that_does_not_occur_cannot_capture() -> None:
    """``(exists y. true)[y/x]`` is ``exists y. true``: ``x`` does not occur, so it is unchanged.

    The capture test once inspected every substituted term, including those for variables
    that do not occur free in the body, and raised ``LogicError`` without cause. When the
    variable does occur, the bound variable is renamed and the meaning is kept.
    """
    formula = Exists(y, TOP)
    assert substitute_formula(formula, {x: y}) == formula
    atom = Exists(y, Pred("Q", (x, y)))
    renamed = substitute_formula(atom, {x: y})
    assert isinstance(renamed, Exists) and renamed.var != y
    model = table_structure(
        Signature((X,), (), (Predicate("Q", (X, X)),)), {X: (0, 1)}, None, {"Q": {(0, 1)}}
    )
    for value in (0, 1):
        # (exists y'. Q(y, y')) holds at y = value exactly when some pair (value, _) is in Q.
        assert model.satisfies_formula(renamed, {y: value}) == (value == 0)


@pytest.mark.parametrize("kind", ["sorts", "operations", "predicates"])
def test_mapping_an_undeclared_source_symbol_is_refused(kind: str) -> None:
    """A mistyped symbol in an interpretation is an error, not a silent default image.

    The mapping ``{"typo": ...}`` names no source symbol. It once left the symbol it was
    meant for on its default image of the same name, and the author was never told.
    """
    theory = Theory("T", UNARY)
    extra: dict[str, dict[str, object]] = {
        "sorts": {"sorts": {"Z": X}},
        "operations": {"operations": {"typo": ((x,), x)}},
        "predicates": {"predicates": {"typo": ((x,), TOP)}},
    }
    with pytest.raises(LogicError):
        Interpretation(theory, theory, **extra[kind])  # type: ignore[arg-type]


def test_repeated_formal_parameters_are_refused() -> None:
    """``h(x, x) := x`` is ambiguous: the image of ``h(a, b)`` would be ``b``.

    The parameters are zipped into a dict, so the last argument would win and the first be
    dropped without notice. A formal parameter list must be duplicate free.
    """
    with pytest.raises(LogicError):
        Interpretation(
            SOURCE,
            TARGET,
            operations={"h": ((x, x), App("m", (x, x)))},
            predicates={"R": ((x, y), Pred("Q", (x, y)))},
        )


# ---------------------------------------------------------------------------------------
# Presentations, instances
# ---------------------------------------------------------------------------------------


def test_presentations_reject_ill_formed_data() -> None:
    """Repeated objects, dangling arrows, non-parallel equations and broken paths are refused."""
    with pytest.raises(CategoryError, match="object is listed twice"):
        Presentation("D", ("P", "P"))
    with pytest.raises(CategoryError, match="leaves the listed objects"):
        Presentation("D", ("P",), (Arrow("a", "P", "Q"),))
    with pytest.raises(CategoryError, match="arrow is listed twice"):
        Presentation("D", ("P",), (Arrow("a", "P", "P"), Arrow("a", "P", "P")))
    arrows = (Arrow("a", "P", "Q"), Arrow("b", "Q", "P"))
    with pytest.raises(CategoryError, match="not parallel"):
        Presentation("D", ("P", "Q"), arrows, ((CatPath("P", ("a",)), CatPath("P")),))
    with pytest.raises(CategoryError, match="does not compose"):
        Presentation("D", ("P", "Q"), arrows, ((CatPath("P", ("b",)), CatPath("P", ("b",))),))
    with pytest.raises(CategoryError, match="unknown object"):
        Presentation("D", ("P", "Q"), arrows, ((CatPath("Z"), CatPath("Z")),))
    ok = Presentation("D", ("P", "Q"), arrows, ((CatPath("P", ("a", "b")), CatPath("P")),))
    assert ok.end(CatPath("P", ("a",))) == "Q"


def test_instances_must_be_total_functions_that_respect_equations() -> None:
    """A partial map, a map leaving its target set and a broken equation are refused."""
    loop = Presentation(
        "Inv", ("X",), (Arrow("t", "X", "X"),), ((CatPath("X", ("t", "t")), CatPath("X")),)
    )
    sets = {"X": (0, 1)}
    Instance(loop, sets, {"t": {0: 1, 1: 0}})
    with pytest.raises(CategoryError):
        Instance(loop, sets, {"t": {0: 1}})
    with pytest.raises(CategoryError):
        Instance(loop, sets, {"t": {0: 1, 1: 5}})
    with pytest.raises(CategoryError):
        Instance(loop, sets, {"t": {0: 1, 1: 1}})
    with pytest.raises(CategoryError):
        Instance(loop, {"X": (0, 1), "Y": ()}, {"t": {0: 1, 1: 0}})


def test_naturality_is_decided_componentwise() -> None:
    """A map that breaks one square is not natural; the identity is."""
    graph = Presentation("G", ("E", "V"), (Arrow("s", "E", "V"),))
    one = Instance(graph, {"E": (0, 1), "V": (0, 1)}, {"s": {0: 0, 1: 1}})
    two = Instance(graph, {"E": (0,), "V": (0, 1)}, {"s": {0: 0}})
    identity = {"E": {0: 0, 1: 1}, "V": {0: 0, 1: 1}}
    assert is_natural(one, one, identity)
    assert not is_natural(one, one, {"E": {0: 0, 1: 1}, "V": {0: 1, 1: 0}})
    assert not is_natural(one, two, {"E": {0: 0, 1: 0}, "V": {0: 0, 1: 1}})
    with pytest.raises(CategoryError):
        is_natural(one, Instance(Presentation("H", ("E", "V")), {"E": (), "V": ()}, {}), identity)


# ---------------------------------------------------------------------------------------
# Arithmetic literals
# ---------------------------------------------------------------------------------------


def test_literals_are_read_as_decimals() -> None:
    """A float literal is read through its shortest decimal, so ``1/3`` is not a third.

    Pinned design choice, shared by ``decimal_rationals`` and ``grid``: ``grid(3)`` cannot
    read the float ``1 / 3`` and the author must pass an element of the carrier through
    ``exact``. The other literals are checked too.
    """
    assert grid(4).literal(0.25) == Fraction(1, 4)
    assert grid(10).literal(0.3) == Fraction(3, 10)
    with pytest.raises(ValueError):
        grid(3).literal(1 / 3)
    with pytest.raises(ValueError):
        grid(2).literal(2.0)
    assert decimal_rationals().literal(0.1) == Fraction(1, 10)
    assert modular(5).literal(7.0) == 2
    with pytest.raises(ValueError):
        modular(5).literal(0.5)
    assert exact(grid(3)).literal(Fraction(1, 3)) == Fraction(1, 3)


def test_float_addition_order_is_part_of_the_theory() -> None:
    """``unit`` is evaluated on a left fold, and float addition is not associative.

    ``(0.1 + 0.2) + 0.7`` is exactly 1.0 and ``(0.7 + 0.2) + 0.1`` is not, so the
    distribution ``(0.1, 0.2, 0.7)`` is a model of the stochastic theory and its
    reversal is not. This pins the fold order that ``fold_add`` documents.
    """
    shape = Shape({STATE: 3}, (Parameter("D", (STATE,), 0),))
    theories = GenerativeTheories(shape, float64())
    forward = theories.model({"D": (0.1, 0.2, 0.7)})
    backward = theories.model({"D": (0.7, 0.2, 0.1)})
    assert forward.is_model(theories.stochastic)
    assert [s.name for s, _ in backward.violations(theories.stochastic)] == ["unit:D"]


# ---------------------------------------------------------------------------------------
# Shapes and tensors
# ---------------------------------------------------------------------------------------


def test_dimensions_of_scalars_and_empties() -> None:
    """Scalars have no axes, an empty sequence has length zero, strings are scalars."""
    assert dimensions(3.0) == () and dimensions("abc") == ()
    assert dimensions(()) == (0,) and dimensions([]) == (0,)
    assert dimensions([[], []]) == (2, 0)
    assert dimensions(((1, 2), (3, 4), (5, 6))) == (3, 2)


@pytest.mark.parametrize("a", [3.0, (0.5, 0.5), ()])
def test_shape_of_requires_a_matrix_likelihood(a: object) -> None:
    """A scalar, a vector or an empty sequence is not a likelihood ``A[outcome, state]``."""
    with pytest.raises(ShapeError):
        shape_of({"A": a})  # type: ignore[dict-item]
    with pytest.raises(ShapeError):
        shape_of({"B": ((1.0,),)})


def test_shape_of_checks_action_axis_against_the_policy_prior() -> None:
    """``B`` with three actions and ``E`` of length two cannot both hold."""
    a = ((0.5, 0.5), (0.5, 0.5))
    b = tuple(tuple((0.5,) * 3 for _ in range(2)) for _ in range(2))
    assert shape_of({"A": a, "B": b, "E": (0.2, 0.3, 0.5)}).sizes[ACTION] == 3
    with pytest.raises(ShapeError):
        shape_of({"A": a, "B": b, "E": (0.5, 0.5)})
    with pytest.raises(ShapeError):
        shape_of({"A": a, "B": (((0.5,),),)})
    with pytest.raises(ShapeError):
        shape_of({"A": a, "B": b, "Z": (1.0,)})


def test_one_state_model_is_a_stochastic_model() -> None:
    """A one-state model with two outcomes: shapes, tensors, prediction and law agree."""
    tensors = {
        "A": ((Fraction(1, 4),), (Fraction(3, 4),)),
        "B": (((Fraction(1),),),),
        "C": (Fraction(0), Fraction(0)),
        "D": (Fraction(1),),
    }
    shape = shape_of(tensors)
    assert shape.sizes == {OUTCOME: 2, STATE: 1, ACTION: 1}
    theories = GenerativeTheories(shape, exact(decimal_rationals()))
    model = theories.model(tensors)
    assert model.is_model(theories.stochastic)
    reduct = theories.evaluation.reduct(model)
    assert reduct.apply("p", ("o0",)) == Fraction(1, 4)
    assert reduct.is_model(theories.outcome_laws)


def test_a_state_space_with_no_states_has_no_prior() -> None:
    """With zero states a likelihood column does not exist and a prior cannot sum to one.

    ``A = [[]]`` has one outcome and no states, so the likelihood laws hold vacuously, while
    a prior ``D = []`` is an empty sum, which is zero and not one.
    """
    shape = shape_of({"A": ((),), "D": ()})
    assert shape.sizes == {OUTCOME: 1, STATE: 0}
    theories = GenerativeTheories(shape, exact(modular(3)))
    model = theories.model({"A": ((),), "D": ()})
    assert model.is_model(theories.architecture)
    assert [s.name for s, _ in model.violations(theories.stochastic)] == ["unit:D"]
    closure = next(s for s in theories.architecture.sequents if s.name == "closure:S")
    assert closure.conclusion == BOTTOM


def test_misshapen_tensors_are_refused_by_the_model() -> None:
    """``model`` checks the dimensions of every tensor against the shape."""
    shape = Shape({OUTCOME: 2, STATE: 2}, (Parameter("A", (OUTCOME, STATE), 0),))
    theories = GenerativeTheories(shape, exact(modular(3)))
    with pytest.raises(ShapeError):
        theories.model({"A": ((0, 1),)})
    with pytest.raises(ShapeError):
        theories.model({"A": ((0, 1), (1, 1), (0, 0))})
    with pytest.raises(ShapeError):
        theories.model({})


def test_ragged_tensors_are_refused_by_the_model() -> None:
    """A ragged likelihood is a ``ShapeError``, not an ``IndexError`` when an entry is read.

    ``dimensions`` once followed the first element of every axis, so the short second row
    had the apparent dimensions (2, 2) and was found only when an entry was read.
    """
    shape = Shape({OUTCOME: 2, STATE: 2}, (Parameter("A", (OUTCOME, STATE), 0),))
    theories = GenerativeTheories(shape, exact(modular(3)))
    with pytest.raises(ShapeError):
        theories.model({"A": ((0, 1), (1,))})


def test_evaluation_needs_a_likelihood_and_a_prior() -> None:
    """The prediction interpretation exists only when both A and D are declared."""
    shape = Shape({OUTCOME: 1, STATE: 1}, (Parameter("A", (OUTCOME, STATE), 0),))
    with pytest.raises(ShapeError):
        GenerativeTheories(shape, exact(modular(3))).evaluation  # noqa: B018


@pytest.mark.parametrize(
    "tensors",
    [
        {"A": ((0.5, 0.5), (1.0,))},
        {"A": ((0.5, 0.5), (0.5, 0.5, 0.0))},
        {"A": ((0.5, 0.5), 0.5)},
        {"A": ((0.5, 0.5), (0.5, 0.5)), "D": (0.5, 0.25, 0.25)[:2], "B": ((1.0, 0.0), (1.0,))},
    ],
    ids=["short-row", "long-row", "mixed-depth", "ragged-B"],
)
def test_shape_of_refuses_ragged_tensors(tensors: dict[str, object]) -> None:
    """A nested sequence with rows of different lengths is not a tensor.

    ``dimensions`` once followed the first element of each axis, so ``[[a, b], [c]]`` had
    the dimensions ``(2, 2)`` and ``shape_of`` accepted it, with the error much later.
    """
    with pytest.raises(ShapeError):
        shape_of(tensors)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "build",
    [
        lambda: Shape({OUTCOME: 1}, (Parameter("A", (OUTCOME,), 5),)),
        lambda: Shape({"R": 1}, (Parameter("A", ("R",), 0),)),
        lambda: Shape({OUTCOME: 1}, (Parameter("zero", (), None),)),
        lambda: Shape({OUTCOME: 1}, (Parameter("add", (OUTCOME,), None),)),
        lambda: Shape({OUTCOME: 1}, (Parameter("A", (OUTCOME,), 0), Parameter("A", (), None))),
    ],
    ids=["law-axis-range", "sort-R", "param-zero", "param-add", "repeated-param"],
)
def test_shape_refuses_ill_formed_parameters(build: object) -> None:
    """A shape with an out-of-range law axis or a name that clashes with the arithmetic.

    A tensor named ``zero`` has the declaration of the arithmetic constant ``zero`` and was
    merged with it by ``Signature.extend``, so ``model`` replaced the arithmetic's zero by a
    tensor entry. A law axis of 5 on a one-axis tensor raised ``IndexError`` only when the
    stochastic theory was built. All of these are ``ShapeError`` at construction.
    """
    with pytest.raises(ShapeError):
        build()  # type: ignore[operator]


def test_non_finite_float_literals_are_refused() -> None:
    """A NaN is not equal to itself, so it cannot denote an element: ``float64`` refuses it.

    ``model(t)`` must satisfy ``fixed(t)`` for every tensor ``t`` it accepts. Python's
    ``nan == nan`` is false, which would make the entry fail its own fixing sequent, so the
    literal reader excludes the values that are not finite numbers.
    """
    shape = Shape({OUTCOME: 1, STATE: 1}, (Parameter("A", (OUTCOME, STATE), 0),))
    theories = GenerativeTheories(shape, float64())
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="not a finite number"):
            theories.model({"A": [[bad]]})


def test_model_of_one_tensor_is_not_a_model_of_another_fixed_theory() -> None:
    """``model(t, also_naming=u)`` answers whether ``t`` models ``fixed(u)``: only if ``t == u``.

    Over an unlisted arithmetic ``model(t)`` interprets the value constants of ``t`` alone,
    so asking it about ``fixed(u)`` with other values raises ``StructureError`` (pinned
    below). ``also_naming`` adds the constants of ``u`` and the answer is a plain no.
    """
    shape = Shape({OUTCOME: 1, STATE: 1}, (Parameter("A", (OUTCOME, STATE), 0),))
    theories = GenerativeTheories(shape, float64())
    first, second = {"A": [[0.5]]}, {"A": [[0.25]]}
    other = theories.fixed(second, theories.architecture)
    assert not theories.model(first, also_naming=second).is_model(other)
    assert theories.model(second, also_naming=second).is_model(other)
    with pytest.raises(StructureError):
        theories.model(first).is_model(other)


def test_float64_elements_are_equal_as_numbers_so_the_signed_zeros_agree() -> None:
    """``-0.0`` and ``0.0`` are one element of ``float64``, as its docstring now states.

    The element comparison is Python ``==``, so a tensor holding ``-0.0`` is a model of the
    theory that fixes the entry to ``0.0``. (The ``cardinality`` string of ``float64`` still
    reads ``2**64 bit patterns``, which counts the two zeros and the NaNs separately.)
    """
    shape = Shape({OUTCOME: 1, STATE: 1}, (Parameter("A", (OUTCOME, STATE), 0),))
    theories = GenerativeTheories(shape, float64())
    zero, negative = {"A": [[0.0]]}, {"A": [[-0.0]]}
    assert theories.model(negative, also_naming=zero).is_model(
        theories.fixed(zero, theories.architecture)
    )


def test_prediction_over_the_grid_need_not_be_a_law() -> None:
    """Over ``grid(2)`` the evaluation does not preserve the outcome-law sequents.

    Take ``A = [[1/2, 1/2], [1/2, 1/2]]`` and ``D = (1/2, 1/2)``. Both are stochastic and
    every prediction ``1/2 * 1/2 = 1/4`` leaves the grid, so ``p`` is the overflow element,
    which is not non-negative: ``nonneg:p`` and ``unit:p`` fail. Over a ring, exact
    rationals or dyadic floats the law is preserved (see ``test_properties``). The
    ``evaluation`` docstring records that it is a translation of symbols and an
    interpretation of theories only for suitable arithmetics, and ``unpreserved`` reports
    the failing sequents here (instance-checked, a documented limitation of the grid).
    """
    half = Fraction(1, 2)
    tensors = {"A": ((half, half), (half, half)), "D": (half, half)}
    theories = GenerativeTheories(shape_of(tensors), exact(grid(2)))
    model = theories.model(tensors)
    assert model.is_model(theories.stochastic)
    reduct = theories.evaluation.reduct(model)
    assert [reduct.apply("p", (o,)) for o in theories.shape.indices(OUTCOME)] == [OVERFLOW] * 2
    assert [s.name for s in theories.evaluation.unpreserved(model)] == ["nonneg:p", "unit:p"]
    assert not reduct.is_model(theories.outcome_laws)


# ---------------------------------------------------------------------------------------
# GNN files
# ---------------------------------------------------------------------------------------


def static_perception_text() -> str:
    return (MODELS / "static_perception.md").read_text(encoding="utf-8")


def test_vector_tensors_lose_their_row_axis_and_matrices_keep_theirs() -> None:
    """``C``, ``D`` and ``E`` are written as row vectors and read as vectors."""
    model = load("static_perception")
    assert model.tensors["C"] == (0.0, 0.0) and model.tensors["D"] == (0.5, 0.5)
    assert shape_of(model.tensors).sizes == {OUTCOME: 2, STATE: 2, ACTION: 2}


def one_outcome_model(tmp_path: Path, literal: str) -> Path:
    """A copy of ``static_perception`` whose likelihood is the one-outcome ``literal``."""
    text = static_perception_text()
    old = "A={\n  (0.9, 0.2),\n  (0.1, 0.8)\n}"
    assert old in text
    text = text.replace("A[2,2,type=float]", "A[1,2,type=float]").replace(old, literal)
    text = text.replace("C[2,type=float]", "C[1,type=float]").replace("C={(0.0, 0.0)}", "C={(0.0)}")
    text = text.replace("num_obs: 2", "num_obs: 1")
    source = tmp_path / "one_outcome.md"
    source.write_text(text, encoding="utf-8")
    return source


def test_a_one_outcome_likelihood_keeps_both_axes(tmp_path: Path) -> None:
    """``A`` with one outcome and two states, written ``((1.0, 1.0))``, is a 1 x 2 matrix.

    ``load`` squeezes the row vectors ``C``, ``D`` and ``E`` and must leave ``A`` alone. It
    once squeezed every tensor, so this likelihood became the vector ``(1.0, 1.0)`` and
    ``shape_of`` refused the model.
    """
    model = load(one_outcome_model(tmp_path, "A={\n  ((1.0, 1.0))\n}"))
    assert model.tensors["A"] == ((1.0, 1.0),)
    assert shape_of(model.tensors).sizes[OUTCOME] == 1


def test_a_single_parenthesized_row_is_read_against_its_declaration(tmp_path: Path) -> None:
    """The pinned GNN extractor reads ``A={(1.0, 1.0)}`` in the shape ``A`` is declared with.

    Pinned upstream behavior, not a kernel choice. Declared ``A[1,2]``, the single row keeps
    its row axis and is a likelihood with one outcome, as ``((1.0, 1.0))`` is in the test
    above. Declared as the vector ``A[2]``, it is a vector, and no likelihood results. GNN
    5.1.0 dropped the row axis whatever the declaration said.
    """
    model = load(one_outcome_model(tmp_path, "A={\n  (1.0, 1.0)\n}"))
    assert model.tensors["A"] == ((1.0, 1.0),)
    assert shape_of(model.tensors).sizes[OUTCOME] == 1
    vector = one_outcome_model(tmp_path, "A={\n  (1.0, 1.0)\n}")
    vector.write_text(
        vector.read_text(encoding="utf-8").replace("A[1,2,type=float]", "A[2,type=float]"),
        encoding="utf-8",
    )
    model = load(vector)
    assert model.tensors["A"] == (1.0, 1.0)
    with pytest.raises(ShapeError):
        shape_of(model.tensors)


@pytest.mark.parametrize("name", NAMES)
def test_loading_a_repository_model_twice_gives_equal_models(name: str) -> None:
    """``load`` is deterministic: two reads of one file are equal in every field."""
    first, second = load(name), load(name)
    assert first == second and first.tensors == second.tensors
    assert first.sha256 == second.sha256 and first.connections == second.connections


def test_action_outer_reads_the_action_axis_first_and_is_a_rotation() -> None:
    """``B'[n][p][a] = B[a][n][p]``, and three applications rotate back to the original.

    Moving one axis from first to last is a cyclic rotation of the three axes, so the
    third application is the identity and the second is not. The function does not guard
    against being applied to a ``B`` that is already in the declared order: that is the
    caller's choice, as its docstring says.
    """
    base = load("static_perception")
    cube = tuple(
        tuple(tuple(100 * a + 10 * n + p for p in range(4)) for n in range(3)) for a in range(2)
    )
    model = dataclasses.replace(base, tensors={**base.tensors, "B": cube})
    once = action_outer(model)
    for a, n, p in product(range(2), range(3), range(4)):
        assert once.tensors["B"][n][p][a] == cube[a][n][p]
    assert dimensions(once.tensors["B"]) == (3, 4, 2)
    twice = action_outer(once)
    assert twice.tensors["B"] != cube and twice.tensors["B"] != once.tensors["B"]
    assert action_outer(twice).tensors["B"] == cube
    assert once.name == model.name and once.sha256 == model.sha256
    assert once.connections == model.connections and once.tensors["A"] == model.tensors["A"]


@pytest.mark.parametrize("name", ["markov_chain", "hmm_baseline"])
def test_action_outer_refuses_models_without_a_three_axis_b(name: str) -> None:
    """A two-axis ``B`` has no action axis to move."""
    with pytest.raises(GnnError):
        action_outer(load(name))


def test_loading_refuses_what_it_cannot_read(tmp_path: Path) -> None:
    """A missing file, a non-model file and a model without ``A`` are ``GnnError``."""
    with pytest.raises(GnnError):
        load(tmp_path / "missing.md")
    broken = tmp_path / "broken.md"
    broken.write_text("# nothing here\n", encoding="utf-8")
    with pytest.raises(GnnError):
        load(broken)


def test_directed_connections_in_both_directions_are_two_arrows() -> None:
    """``a > b`` and ``b > a`` are different relations and give different arrows."""
    model = dataclasses.replace(
        load("markov_chain"), connections=(("a", ">", "b"), ("b", ">", "a"), ("a", ">", "a"))
    )
    schema = connection_schema(model)
    assert {a.name for a in schema.arrows} == {"a>b", "b>a", "a>a"}


def test_undirected_connections_become_spans_and_unicode_names_work() -> None:
    """``x - y`` is a span ``x <- x-y -> y``, and ``a - b`` with ``b - a`` gives two spans.

    Pinned design choice: ``a-b`` and ``b-a`` get separate apex objects.
    """
    model = dataclasses.replace(
        load("markov_chain"), connections=(("α", "-", "β"), ("β", "-", "α"), ("γ", ">", "α"))
    )
    schema = connection_schema(model)
    assert {"α-β", "β-α", "α", "β", "γ"} <= set(schema.objects)
    assert len([a for a in schema.arrows if a.name.startswith("α-β")]) == 2
    with pytest.raises(GnnError):
        connection_schema(dataclasses.replace(model, connections=(("a", "~", "b"),)))


def test_a_repeated_connection_in_a_file_is_one_arrow(tmp_path: Path) -> None:
    """A file that lists ``D>s`` twice has the same connection graph as one that lists it once.

    The GNN extractor keeps both lines, and ``connection_schema`` once named each arrow
    ``D>s``, so the second was a repeated arrow name and ``Presentation`` raised
    ``CategoryError``. A connection graph is a set of relations.
    """
    source = tmp_path / "duplicate.md"
    source.write_text(static_perception_text().replace("D>s\n", "D>s\nD>s\n", 1), encoding="utf-8")
    model = load(source)
    assert model.connections.count(("D", ">", "s")) == 1  # the loader keeps one
    assert connection_schema(model).arrows == connection_schema(load("static_perception")).arrows


@pytest.mark.parametrize("kind", [">", "-"])
def test_a_repeated_connection_is_one_arrow_or_span(kind: str) -> None:
    """Listing ``s > A`` or ``s - A`` twice gives the schema of listing it once."""
    once = dataclasses.replace(load("markov_chain"), connections=(("s", kind, "A"),))
    twice = dataclasses.replace(once, connections=(("s", kind, "A"), ("s", kind, "A")))
    assert connection_schema(twice).arrows == connection_schema(once).arrows
