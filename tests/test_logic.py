import pytest

from categorical_gnn.logic import (
    BOTTOM,
    TOP,
    And,
    App,
    Eq,
    Exists,
    LogicError,
    Operation,
    Or,
    Pred,
    Predicate,
    Sequent,
    Signature,
    Theory,
    Var,
    check_formula,
    conjunction,
    constant,
    disjunction,
    fragment,
    free_variables,
    sort_of,
)

SIG = Signature(
    ("X", "Y"),
    (Operation("f", ("X",), "Y"), Operation("m", ("X", "X"), "X"), Operation("e", (), "X")),
    (Predicate("P", ("X",)),),
)
x, x2, y = Var("x", "X"), Var("x2", "X"), Var("y", "Y")


def test_sorts_of_terms():
    assert sort_of(SIG, App("f", (App("m", (x, constant("e"))),))) == "Y"
    with pytest.raises(LogicError):
        sort_of(SIG, App("f", (y,)))
    with pytest.raises(LogicError):
        sort_of(SIG, App("g", ()))
    with pytest.raises(LogicError):
        sort_of(SIG, Var("z", "Z"))


def test_signature_rejects_duplicates_and_unknown_sorts():
    with pytest.raises(LogicError):
        Signature(("X", "X"))
    with pytest.raises(LogicError):
        Signature(("X",), (Operation("f", ("Z",), "X"),))
    with pytest.raises(LogicError):
        Signature(("X",), (), (Predicate("P", ("Z",)),))
    with pytest.raises(LogicError):
        SIG.predicate("Q")


def test_extension_is_idempotent_and_refuses_redeclaration():
    assert SIG.extend(operations=[Operation("e", (), "X")]) == SIG
    assert SIG.extend(sorts=["Z"]).includes(SIG)
    assert not SIG.includes(SIG.extend(sorts=["Z"]))
    with pytest.raises(LogicError):
        SIG.extend(operations=[Operation("e", (), "Y")])


def test_free_variables_respect_binding():
    formula = Exists(x, And((Pred("P", (x,)), Eq(App("f", (x2,)), y))))
    assert free_variables(formula) == {x2, y}
    assert free_variables(Or((TOP, BOTTOM))) == frozenset()


def test_ill_sorted_formulae_are_refused():
    with pytest.raises(LogicError):
        check_formula(SIG, Eq(x, y))
    with pytest.raises(LogicError):
        check_formula(SIG, Pred("P", (y,)))
    with pytest.raises(LogicError):
        check_formula(SIG, "not a formula")  # type: ignore[arg-type]
    with pytest.raises(LogicError):
        free_variables("not a formula")  # type: ignore[arg-type]


def test_sequent_context_must_cover_free_variables():
    with pytest.raises(LogicError):
        Theory("T", SIG, (Sequent((), TOP, Pred("P", (x,))),))
    with pytest.raises(LogicError):
        Theory("T", SIG, (Sequent((x, x), TOP, Pred("P", (x,))),))
    theory = Theory("T", SIG, (Sequent((x,), TOP, Pred("P", (x,)), "all-P"),))
    assert theory.extend("T", sequents=theory.sequents).sequents == theory.sequents


def test_smart_connectives():
    p = Pred("P", (x,))
    assert conjunction([]) == TOP and disjunction([]) == BOTTOM
    assert conjunction([p]) == p and disjunction([p]) == p
    assert conjunction([p, p]) == And((p, p)) and disjunction([p, p]) == Or((p, p))


@pytest.mark.parametrize(
    ("sequent", "expected"),
    [
        (Sequent((x,), TOP, Eq(App("m", (x, x)), x)), "horn"),
        (Sequent((x,), Pred("P", (x,)), And((Pred("P", (x,)), TOP))), "horn"),
        (Sequent((), TOP, Exists(x, Pred("P", (x,)))), "regular"),
        (Sequent((x,), Pred("P", (x,)), BOTTOM), "coherent"),
        (Sequent((x,), TOP, Or((Pred("P", (x,)), Eq(x, constant("e"))))), "coherent"),
    ],
)
def test_fragment_names(sequent, expected):
    assert fragment(Theory("T", SIG, (sequent,))) == expected


def test_algebraic_fragment_has_no_predicates():
    monoid = Signature(("X",), (Operation("m", ("X", "X"), "X"),))
    idem = Sequent((x,), TOP, Eq(App("m", (x, x)), x))
    assert fragment(Theory("T", monoid, (idem,))) == "algebraic"


def test_schema_fragment_needs_unary_operations_only():
    unary = Signature(("X",), (Operation("t", ("X",), "X"),))
    twice = Sequent((x,), TOP, Eq(App("t", (App("t", (x,)),)), x))
    assert fragment(Theory("T", unary, (twice,))) == "schema"
    assert fragment(Theory("T", unary)) == "schema"
