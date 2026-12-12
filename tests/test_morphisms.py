"""Interpretations, reducts and colimits of presentations."""

import pytest

from categorical_gnn.logic import (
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
    constant,
)
from categorical_gnn.morphisms import (
    Interpretation,
    impose_equation,
    inclusion,
    pushout,
    reduct_map,
    substitute_formula,
)
from categorical_gnn.structures import (
    StructureError,
    enumerate_models,
    homomorphisms,
    is_homomorphism,
    operation_table,
    table_structure,
)

x = Var("x", "X")
STEP = Theory("Step", Signature(("X",), (Operation("g", ("X",), "X"),), (Predicate("Q", ("X",)),)))
CYCLE = Theory(
    "Cycle",
    Signature(("X",), (Operation("f", ("X",), "X"),), (Predicate("P", ("X",)),)),
    (Sequent((x,), TOP, Eq(App("f", (App("f", (App("f", (x,)),)),)), x), "period-3"),),
)
DOUBLE = Interpretation(
    STEP,
    CYCLE,
    operations={"g": ((x,), App("f", (App("f", (x,)),)))},
    predicates={
        "Q": (
            (x,),
            Exists(
                Var("w", "X"), And((Pred("P", (Var("w", "X"),)), Eq(App("f", (Var("w", "X"),)), x)))
            ),
        )
    },
)


def test_translation_of_terms_and_sequents():
    assert DOUBLE.term(App("g", (App("g", (x,)),))) == App(
        "f", (App("f", (App("f", (App("f", (x,)),)),)),)
    )
    sequent = Sequent((x,), Pred("Q", (x,)), Or((Eq(App("g", (x,)), x), TOP)), "s")
    translated = DOUBLE.sequent(sequent)
    assert translated.name == "s" and isinstance(translated.premise, Exists)


def test_reduct_evaluates_derived_symbols(cycle3):
    reduct = DOUBLE.reduct(cycle3)
    assert operation_table(reduct, "g") == {(0,): 2, (1,): 0, (2,): 1}
    assert reduct.holds("Q", (1,)) and not reduct.holds("Q", (0,))
    with pytest.raises(StructureError):
        DOUBLE.reduct(cycle3.reduct(Signature(("X",))))


def test_reduct_is_functorial_on_homomorphisms(cycle3):
    unmarked = table_structure(
        cycle3.signature, {"X": (0, 1, 2)}, {"f": operation_table(cycle3, "f")}, {"P": set()}
    )
    for maps in homomorphisms(unmarked, cycle3):
        assert is_homomorphism(
            DOUBLE.reduct(unmarked), DOUBLE.reduct(cycle3), reduct_map(DOUBLE, maps)
        )


def test_semantic_preservation_check(cycle3):
    period = Theory(
        "Step3",
        STEP.signature,
        (Sequent((x,), TOP, Eq(App("g", (App("g", (App("g", (x,)),)),)), x), "g3"),),
    )
    fixed = Theory("StepFix", STEP.signature, (Sequent((x,), TOP, Eq(App("g", (x,)), x), "gfix"),))
    kwargs = {"operations": DOUBLE.operations, "predicates": DOUBLE.predicates}
    assert Interpretation(period, CYCLE, **kwargs).unpreserved(cycle3) == []
    assert [s.name for s in Interpretation(fixed, CYCLE, **kwargs).unpreserved(cycle3)] == ["gfix"]


def test_ill_typed_interpretations_are_refused():
    two = Theory(
        "Two", Signature(("X", "Y"), (Operation("h", ("X",), "Y"),), (Predicate("R", ("Y",)),))
    )
    y = Var("y", "Y")
    with pytest.raises(LogicError):
        Interpretation(STEP, two, sorts={"X": "Z"})
    with pytest.raises(LogicError):
        Interpretation(STEP, two, operations={"g": ((y,), y)}, predicates={"Q": ((x,), TOP)})
    with pytest.raises(LogicError):
        Interpretation(
            STEP, two, operations={"g": ((x,), App("h", (x,)))}, predicates={"Q": ((x,), TOP)}
        )
    with pytest.raises(LogicError):
        Interpretation(
            STEP, two, operations={"g": ((x,), Var("z", "X"))}, predicates={"Q": ((x,), TOP)}
        )
    with pytest.raises(LogicError):
        Interpretation(STEP, two, operations={"g": ((x,), x)}, predicates={"Q": ((y,), TOP)})
    with pytest.raises(LogicError):
        Interpretation(
            STEP, two, operations={"g": ((x,), x)}, predicates={"Q": ((x,), Pred("R", (y,)))}
        )
    with pytest.raises(LogicError):
        Interpretation(
            STEP, two, operations={"g": ((x,), x)}, predicates={"Q": ((x,), Pred("R", (x,)))}
        )
    with pytest.raises(LogicError):
        inclusion(two, STEP)


def test_substitution_avoids_capture():
    w = Var("w", "X")
    body = Exists(w, Eq(w, x))
    assert substitute_formula(body, {w: x}) == body
    renamed = substitute_formula(body, {x: w})
    assert isinstance(renamed, Exists) and renamed.var != w
    assert renamed.body == Eq(renamed.var, w)
    with pytest.raises(LogicError):
        substitute_formula("bad", {})  # type: ignore[arg-type]
    with pytest.raises(LogicError):
        DOUBLE.formula("bad")  # type: ignore[arg-type]


def test_pushout_models_are_amalgams():
    """Models of a pushout are pairs of models that agree on the shared part."""
    shared = Theory("Point", Signature(("X",), (Operation("c", (), "X"),)))
    left = shared.extend(
        "L",
        operations=[Operation("f", ("X",), "X")],
        sequents=[Sequent((), TOP, Eq(App("f", (constant("c"),)), constant("c")), "f-fixes-c")],
    )
    right = shared.extend(
        "R",
        predicates=[Predicate("P", ("X",))],
        sequents=[Sequent((), TOP, Pred("P", (constant("c"),)), "c-marked")],
    )
    glued = pushout("L+R", left, right, shared)
    carriers = {"X": (0, 1)}
    count = {t.name: len(list(enumerate_models(t, carriers))) for t in (left, right, glued, shared)}
    # For each choice of c: two fixing maps on the left and two markings on the right.
    assert count == {"Point": 2, "L": 4, "R": 4, "L+R": 8}
    for model in enumerate_models(glued, carriers):
        assert model.reduct(left.signature).is_model(left)
        assert model.reduct(right.signature).is_model(right)
    assert inclusion(left, glued).unpreserved(next(enumerate_models(glued, carriers))) == []


def test_pushout_refuses_unshared_clashes():
    shared = Theory("Point", Signature(("X",)))
    left = shared.extend("L", operations=[Operation("c", (), "X")])
    right = shared.extend("R", operations=[Operation("c", (), "X")])
    with pytest.raises(LogicError):
        pushout("bad", left, right, shared)
    with pytest.raises(LogicError):
        pushout("bad", left, right, left.extend("L2", sorts=["Y"]))


def test_imposing_an_equation_selects_models():
    """The coequalizer step of Theorem 4.14: models of the quotient satisfy f = g."""
    theory = Theory(
        "TwoPoints", Signature(("X",), (Operation("a", (), "X"), Operation("b", (), "X")))
    )
    tied = impose_equation(theory, constant("a"), constant("b"))
    carriers = {"X": (0, 1, 2)}
    assert len(list(enumerate_models(theory, carriers))) == 9
    models = list(enumerate_models(tied, carriers))
    assert len(models) == 3 and all(m.apply("a", ()) == m.apply("b", ()) for m in models)
    assert impose_equation(theory, constant("a"), constant("b"), "tie").sequents[0].name == "tie"
    with pytest.raises(LogicError):
        impose_equation(theory, x, constant("a"))
