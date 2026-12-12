from fractions import Fraction as F

import pytest

from categorical_gnn.arithmetic import OVERFLOW, R, decimal_rationals, float64, grid, modular
from categorical_gnn.hardcode import hard_code, with_constants
from categorical_gnn.logic import TOP, App, Eq, Pred, Sequent, constant


def test_float_addition_is_not_associative_and_the_theory_sees_it():
    structure = float64().structure()
    a, b, c = 0.1, 0.2, 0.3
    assert structure.apply("add", (structure.apply("add", (a, b)), c)) != structure.apply(
        "add", (a, structure.apply("add", (b, c)))
    )
    assert not float64().finite and float64().logic == "coherent"
    assert float64(1e-6).unit(1.0000001) and not float64().unit(1.0000001)
    assert float64(0.5).name == "float64(atol=0.5)"
    with pytest.raises(ValueError):
        float64(-1.0)


def test_decimal_rationals_read_the_authored_literal():
    q = decimal_rationals()
    assert q.literal(0.1) == F(1, 10) and q.add(q.literal(0.1), q.literal(0.2)) == F(3, 10)
    assert q.logic == "geometric" and F(1, 3) in q.carrier and 0.5 not in q.carrier
    assert q.unit(F(1)) and q.nonneg(F(0)) and not q.nonneg(F(-1))
    assert q.structure().apply("mul", (F(1, 2), F(1, 2))) == F(1, 4)


def test_grid_operations_are_total_with_absorbing_overflow():
    g = grid(4)
    structure = g.structure()
    structure.check_closed()
    assert g.finite and len(g.carrier) == 6
    assert g.add(F(3, 4), F(1, 2)) == OVERFLOW and g.mul(F(1, 4), F(1, 4)) == OVERFLOW
    assert g.mul(F(1, 2), F(1, 2)) == F(1, 4) and g.add(OVERFLOW, F(0)) == OVERFLOW
    assert not g.nonneg(OVERFLOW) and g.unit(F(1)) and not g.unit(OVERFLOW)
    assert g.literal(0.25) == F(1, 4)
    with pytest.raises(ValueError):
        g.literal(0.3)
    with pytest.raises(ValueError):
        grid(0)


def test_modular_arithmetic_and_its_hard_coding():
    z3 = modular(3)
    structure = z3.structure()
    structure.check_closed()
    assert z3.literal(5.0) == 2 and z3.nonneg(2)
    with pytest.raises(ValueError):
        z3.literal(0.5)
    with pytest.raises(ValueError):
        modular(1)
    theory = hard_code(structure, "Z3")
    model = with_constants(structure)
    assert model.is_model(theory)
    two = constant("R:2")
    assert model.satisfies(Sequent((), TOP, Eq(App("add", (two, two)), constant("R:1"))))
    assert model.satisfies(Sequent((), TOP, Pred("unit", (App("mul", (two, two)),))))
    assert structure.elements(R) == (0, 1, 2)
