"""The architecture, stochastic and fixed theories, checked by exhaustive enumeration."""

from fractions import Fraction as F

import pytest

from categorical_gnn.arithmetic import OVERFLOW, decimal_rationals, float64, grid, modular
from categorical_gnn.generative import (
    ACTION,
    OUTCOME,
    STATE,
    GenerativeTheories,
    Parameter,
    Shape,
    ShapeError,
    dimensions,
    entry,
    exact,
    fold_add,
    shape_of,
)
from categorical_gnn.logic import App, Var, constant, fragment
from categorical_gnn.structures import enumerate_models, isomorphic, operation_table

COIN = {"A": ((1.0, 0.5), (0.0, 0.5)), "D": (0.5, 0.5)}


def test_shape_inference_follows_the_gnn_conventions():
    full = {
        "A": ((1.0, 0.0), (0.0, 1.0), (0.0, 0.0)),
        "B": (((1.0,) * 4,) * 2,) * 2,
        "C": (0.0, 0.0, 1.0),
        "D": (0.5, 0.5),
        "E": (0.25,) * 4,
    }
    shape = shape_of(full)
    assert dict(shape.sizes) == {OUTCOME: 3, STATE: 2, ACTION: 4}
    assert [p.name for p in shape.parameters] == ["A", "B", "C", "D", "E"]
    assert shape.parameter("C").law_axis is None and shape.parameter("B").axes == (
        STATE,
        STATE,
        ACTION,
    )
    assert shape.entry_count == 6 + 16 + 3 + 2 + 4
    assert shape.indices(STATE) == ("s0", "s1")
    passive = shape_of({"A": ((1.0,),), "B": ((1.0,),), "E": (0.5, 0.5)})
    assert passive.parameter("B").axes == (STATE, STATE) and passive.sizes[ACTION] == 2


@pytest.mark.parametrize(
    "tensors",
    [
        {"D": (1.0,)},
        {"A": (1.0, 0.0)},
        {"A": ((1.0,),), "D": (0.5, 0.5)},
        {"A": ((1.0,),), "Z": (1.0,)},
        {"A": ((1.0,),), "B": ((1.0, 0.0),)},
    ],
)
def test_malformed_tensor_sets_are_refused(tensors):
    with pytest.raises(ShapeError):
        shape_of(tensors)


def test_shape_helpers():
    assert dimensions(((1, 2, 3), (4, 5, 6))) == (2, 3) and dimensions(()) == (0,)
    assert entry(((1, 2), (3, 4)), (1, 0)) == 3
    assert fold_add([]) == constant("zero")
    a, b, c = (Var(n, "R") for n in "abc")
    assert fold_add([a, b, c]) == App("add", (App("add", (a, b)), c))
    with pytest.raises(ShapeError):
        Shape({STATE: 1}, (Parameter("A", (OUTCOME,), 0),))
    with pytest.raises(ShapeError):
        shape_of(COIN).parameter("B")


def test_the_three_theories_nest_and_are_coherent():
    theories = GenerativeTheories(shape_of(COIN), grid(2))
    arch, stoch, fixed = theories.architecture, theories.stochastic, theories.fixed(COIN)
    assert set(arch.sequents) < set(stoch.sequents) < set(fixed.sequents)
    assert fragment(arch) == "coherent" and not arch.notes
    assert len(stoch.sequents) - len(arch.sequents) == 4
    assert len(fixed.sequents) - len(stoch.sequents) == theories.shape.entry_count == 6


def test_the_authored_model_is_a_model_of_each_theory():
    theories = GenerativeTheories(shape_of(COIN), grid(2))
    model = theories.model(COIN)
    assert model.is_model(theories.architecture)
    assert model.is_model(theories.stochastic)
    assert model.is_model(theories.fixed(COIN))
    with pytest.raises(ShapeError):
        theories.model({"A": COIN["A"]})


def test_architecture_models_are_all_tensor_assignments_and_laws_cut_them_down():
    """Over Z/2 every one of the 2**3 assignments is a model; unit columns keep 2."""
    shape = shape_of({"A": ((1.0,), (0.0,)), "D": (1.0,)})
    theories = GenerativeTheories(shape, exact(modular(2)))
    assignments = list(theories.enumerate_architecture())
    assert len(assignments) == 2**shape.entry_count == 8
    models = [theories.model(t) for t in assignments]
    assert all(m.is_model(theories.architecture) for m in models)
    stochastic = [
        t for t, m in zip(assignments, models, strict=True) if m.is_model(theories.stochastic)
    ]
    # A's column must sum to 1 in Z/2 (two ways) and D's single entry must be 1.
    assert sorted(t["A"] for t in stochastic) == [((0,), (1,)), ((1,), (0,))]
    assert {t["D"] for t in stochastic} == {(1,)}


def test_the_fixed_theory_has_one_model_among_all_assignments():
    theories = GenerativeTheories(shape_of(COIN), exact(grid(2)))
    target = {"A": ((F(1), F(1, 2)), (F(0), F(1, 2))), "D": (F(1, 2), F(1, 2))}
    fixed = theories.fixed(target)
    matches = [t for t in theories.enumerate_architecture() if theories.model(t).is_model(fixed)]
    assert matches == [target]


def test_fixed_theory_models_are_isomorphic_when_carriers_vary():
    """Enumerate every structure of the fixed signature on small carriers.

    With the index sets and the arithmetic hard coded and every entry fixed, the
    theory is the hard coding of one structure, so all its models are isomorphic.
    """
    tensors = {"A": ((1.0,),), "D": (1.0,)}
    theories = GenerativeTheories(shape_of(tensors), modular(2))
    fixed = theories.fixed(tensors)
    authored = theories.model(tensors)
    found = []
    for r_size in (1, 2, 3):
        carriers = {"O": ("x",), "S": ("y",), "R": tuple(range(r_size))}
        # Restrict to the constants and tensors: the binary tables are checked below.
        found.extend(m for m in enumerate_models(_without_binary_tables(fixed), carriers))
    assert len(found) == 2 and all(len(m.elements("R")) == 2 for m in found)
    assert authored.is_model(fixed)
    assert operation_table(authored, "A") == {("o0", "s0"): 1}
    assert isomorphic(authored.reduct(found[0].signature), found[0])


def _without_binary_tables(theory):
    """Drop add, mul and the predicates so that exhaustive enumeration stays small."""
    from categorical_gnn.logic import Signature, Theory, check_sequent

    signature = Signature(
        theory.signature.sorts,
        tuple(op for op in theory.signature.operations if op.name not in {"add", "mul"}),
    )
    kept = []
    for sequent in theory.sequents:
        try:
            check_sequent(signature, sequent)
        except ValueError:
            continue
        kept.append(sequent)
    return Theory(theory.name, signature, tuple(kept))


def test_evaluation_reduct_is_the_predicted_outcome_law():
    theories = GenerativeTheories(shape_of(COIN), decimal_rationals())
    model = theories.model(COIN)
    law = theories.evaluation.reduct(model)
    assert [law.apply("p", (o,)) for o in ("o0", "o1")] == [F(3, 4), F(1, 4)]
    assert law.is_model(theories.outcome_laws)
    assert theories.evaluation.unpreserved(model) == []
    assert "not written out" in theories.architecture.notes[0]


def test_training_as_lifting_enumerates_the_fiber_of_evaluation():
    """The models whose predicted law is a given dataset form the fiber over it."""
    theories = GenerativeTheories(shape_of(COIN), exact(grid(2)))
    fiber = []
    for tensors in theories.enumerate_architecture():
        model = theories.model(tensors)
        if not model.is_model(theories.stochastic):
            continue
        law = theories.evaluation.reduct(model)
        if [law.apply("p", (o,)) for o in ("o0", "o1")] == [F(1), F(0)]:
            fiber.append(tensors)
    # Certain outcome o0. D a point mass on a state that surely emits o0, with the
    # other column free among three laws: 3 + 3. D uniform with both states surely
    # emitting o0: 1. Products that leave the grid overflow and are excluded.
    assert len(fiber) == 7
    assert all(OVERFLOW not in t["D"] for t in fiber)


def test_float_rounding_can_break_the_unit_sequent():
    tenths = {"A": ((1.0,),), "D": (1.0,)}
    shape = shape_of({"A": ((0.1,),) * 10, "D": (1.0,)})
    column = {"A": ((0.1,),) * 10, "D": (1.0,)}
    assert (
        not GenerativeTheories(shape, float64())
        .model(column)
        .is_model(GenerativeTheories(shape, float64()).stochastic)
    )
    assert (
        GenerativeTheories(shape, float64(1e-9))
        .model(column)
        .is_model(GenerativeTheories(shape, float64(1e-9)).stochastic)
    )
    assert (
        GenerativeTheories(shape, decimal_rationals())
        .model(column)
        .is_model(GenerativeTheories(shape, decimal_rationals()).stochastic)
    )
    assert (
        GenerativeTheories(shape_of(tenths), float64()).value_constants(tenths)[0].name == "R:1.0"
    )
