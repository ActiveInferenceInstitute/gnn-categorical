import pytest

from categorical_gnn.logic import (
    BOTTOM,
    TOP,
    And,
    App,
    Eq,
    Exists,
    Operation,
    Or,
    Pred,
    Sequent,
    Signature,
    Theory,
    Var,
)
from categorical_gnn.structures import (
    Intensional,
    Structure,
    StructureError,
    enumerate_models,
    enumerate_structures,
    homomorphisms,
    is_homomorphism,
    isomorphic,
    isomorphism_classes,
    isomorphisms,
    operation_table,
    predicate_extent,
    table_structure,
)

x, z = Var("x", "X"), Var("z", "X")


def f(term, times=1):
    for _ in range(times):
        term = App("f", (term,))
    return term


def test_validity_and_counterexamples(cycle3, pointed_signature):
    period3 = Sequent((x,), TOP, Eq(f(x, 3), x), "period-3")
    fixed = Sequent((x,), TOP, Eq(f(x), x), "fixed")
    assert cycle3.satisfies(period3)
    assert cycle3.counterexample(fixed) == {x: 0}
    theory = Theory("T", pointed_signature, (period3, fixed))
    assert [s.name for s, _ in cycle3.violations(theory)] == ["fixed"]
    assert not cycle3.is_model(theory)


def test_coherent_connectives(cycle3):
    marked = Pred("P", (x,))
    assert cycle3.satisfies(Sequent((), TOP, Exists(x, marked)))
    assert cycle3.satisfies(
        Sequent((x,), TOP, Or((marked, Pred("P", (f(x),)), Pred("P", (f(x, 2),)))))
    )
    assert cycle3.satisfies(Sequent((x,), And((marked, Pred("P", (f(x),)))), BOTTOM))
    assert not cycle3.satisfies(Sequent((x,), marked, BOTTOM))
    assert cycle3.satisfies(Sequent((x,), BOTTOM, marked))
    with pytest.raises(StructureError):
        cycle3.evaluate(z, {})


def test_tables_must_be_total_closed_and_well_typed(pointed_signature):
    with pytest.raises(StructureError):
        table_structure(pointed_signature, {"X": (0, 1)}, {"f": {(0,): 1}}, {"P": set()})
    with pytest.raises(StructureError):
        table_structure(pointed_signature, {"X": (0, 1)}, {"f": {(0,): 1, (1,): 2}}, {"P": set()})
    with pytest.raises(StructureError):
        table_structure(pointed_signature, {"X": (0, 0)}, {"f": {(0,): 0}}, {"P": set()})
    with pytest.raises(StructureError):
        table_structure(pointed_signature, {"X": (0,)}, {"f": {(0,): 0}}, {"P": {(5,)}})
    with pytest.raises(StructureError):
        table_structure(pointed_signature, {"X": (0,)}, {}, {"P": set()})
    with pytest.raises(StructureError):
        table_structure(pointed_signature, {"X": (0,)}, {"f": {(0,): 0}}, {})
    with pytest.raises(StructureError):
        table_structure(pointed_signature, {}, {"f": {}}, {"P": set()})


def test_tabulation_round_trip(cycle3):
    assert operation_table(cycle3, "f") == {(0,): 1, (1,): 2, (2,): 0}
    assert predicate_extent(cycle3, "P") == {(0,)}


def test_homomorphisms_of_a_marked_cycle(cycle3):
    autos = list(isomorphisms(cycle3, cycle3))
    assert autos == [{"X": {0: 0, 1: 1, 2: 2}}]
    unmarked = table_structure(
        cycle3.signature, {"X": (0, 1, 2)}, {"f": operation_table(cycle3, "f")}, {"P": set()}
    )
    assert len(list(homomorphisms(unmarked, cycle3))) == 3
    assert len(list(isomorphisms(unmarked, unmarked))) == 3
    bijective = list(homomorphisms(unmarked, cycle3, bijective=True))
    assert len(bijective) == 3 and not isomorphic(unmarked, cycle3)
    assert not is_homomorphism(cycle3, unmarked, {"X": {0: 0, 1: 1, 2: 2}})
    assert not is_homomorphism(cycle3, cycle3, {"X": {0: 0, 1: 1}})
    with pytest.raises(StructureError):
        is_homomorphism(cycle3, cycle3.reduct(Signature(("X",))), {"X": {}})


def test_isomorphism_needs_equal_cardinality(cycle3):
    point = table_structure(cycle3.signature, {"X": ("a",)}, {"f": {("a",): "a"}}, {"P": {("a",)}})
    assert not isomorphic(cycle3, point)
    assert len(list(homomorphisms(cycle3, point))) == 1


def test_enumeration_counts(pointed_signature):
    structures = list(enumerate_structures(pointed_signature, {"X": (0, 1)}))
    assert len(structures) == 2**2 * 2**2
    involution = Theory("T", pointed_signature, (Sequent((x,), TOP, Eq(f(x, 2), x)),))
    models = list(enumerate_models(involution, {"X": (0, 1)}))
    assert len(models) == 2 * 4
    # Identity or swap, each with 0, 1 or 2 marked points up to symmetry.
    assert len(isomorphism_classes(models)) == 6


def test_reduct_and_expansion(cycle3):
    bare = Signature(("X",), (Operation("f", ("X",), "X"),))
    reduct = cycle3.reduct(bare)
    assert reduct.signature == bare and reduct.apply("f", (2,)) == 0
    with pytest.raises(StructureError):
        reduct.reduct(cycle3.signature)
    with pytest.raises(StructureError):
        reduct.violations(Theory("T", cycle3.signature))
    bigger = bare.extend(operations=[Operation("c", (), "X")])
    assert reduct.expand(bigger, operations={"c": lambda _a: 1}).apply("c", ()) == 1


def test_intensional_carriers_answer_membership_only():
    naturals = Intensional("N", lambda n: isinstance(n, int) and n >= 0)
    signature = Signature(("N",), (Operation("s", ("N",), "N"), Operation("0", (), "N")))
    structure = Structure(
        signature, {"N": naturals}, {"s": lambda a: a[0] + 1, "0": lambda _a: 0}, {}
    )
    structure.check_closed()
    assert 3 in naturals and -1 not in naturals and not structure.is_finite("N")
    two = App("s", (App("s", (App("0"),)),))
    assert structure.satisfies(Sequent((), TOP, Eq(two, two)))
    assert structure.evaluate(two, {}) == 2
    with pytest.raises(StructureError):
        structure.satisfies(Sequent((Var("n", "N"),), TOP, TOP))
