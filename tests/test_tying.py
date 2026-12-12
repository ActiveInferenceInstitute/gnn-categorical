"""Weight tying and structural fixing, checked by enumeration and on the repository models."""

from fractions import Fraction as F
from functools import cache

import pytest

from categorical_gnn import gnn_io
from categorical_gnn.arithmetic import R, decimal_rationals, float64, grid, modular
from categorical_gnn.generative import (
    ACTION,
    OUTCOME,
    STATE,
    GenerativeTheories,
    Parameter,
    Shape,
    shape_of,
)
from categorical_gnn.hardcode import constant_name
from categorical_gnn.logic import (
    BOTTOM,
    TOP,
    App,
    Eq,
    Exists,
    Operation,
    Pred,
    Predicate,
    Sequent,
    Var,
)
from categorical_gnn.pretty import sequent_text
from categorical_gnn.tying import (
    CellClass,
    TyingError,
    action_independent,
    all_cells,
    cell_classes,
    cell_term,
    count_models,
    deterministic,
    dimension,
    fix_cells,
    satisfied_by,
    symmetric,
    tie,
    zero_pattern,
)

A_PARAMETER = Parameter("A", (OUTCOME, STATE), 0)
B_PARAMETER = Parameter("B", (STATE, STATE, ACTION), 0)
D_PARAMETER = Parameter("D", (STATE,), 0)
C_PARAMETER = Parameter("C", (OUTCOME,), None)


def shape_ad(outcomes: int = 2, states: int = 2) -> Shape:
    return Shape({OUTCOME: outcomes, STATE: states}, (A_PARAMETER, D_PARAMETER))


def shape_b(states: int = 2, actions: int = 2) -> Shape:
    return Shape({STATE: states, ACTION: actions}, (B_PARAMETER,))


def shape_ab() -> Shape:
    return Shape({OUTCOME: 2, STATE: 2, ACTION: 2}, (A_PARAMETER, B_PARAMETER))


# -- cells and terms -------------------------------------------------------------


def test_cell_term_applies_the_tensor_to_index_constants():
    theories = GenerativeTheories(shape_ab(), modular(2))
    assert cell_term(theories, ("B", (1, 0, 1))) == App(
        "B", (App("S:s1"), App("S:s0"), App("U:u1"))
    )
    assert cell_term(theories, ("A", (0, 1))) == App("A", (App("O:o0"), App("S:s1")))
    assert len(all_cells(theories)) == theories.shape.entry_count == 4 + 8
    assert all_cells(theories)[:2] == [("A", (0, 0)), ("A", (0, 1))]


@pytest.mark.parametrize(
    ("cell", "message"),
    [
        (("Z", (0,)), "no tensor Z"),
        (("A", (0,)), "2 axes"),
        (("A", (0, 0, 0)), "2 axes"),
        (("A", (2, 0)), "outside A"),
        (("A", (0, -1)), "outside A"),
        (("A", (True, 0)), "outside A"),
        (("A", (1.0, 0)), "outside A"),
        (("A", ("0", 0)), "outside A"),
        (("A", 3), "not a cell"),
        (("A",), "not a cell"),
        (None, "not a cell"),
    ],
)
def test_malformed_cells_are_refused(cell, message):
    theories = GenerativeTheories(shape_ad(), modular(2))
    with pytest.raises(TyingError, match=message):
        cell_term(theories, cell)
    with pytest.raises(TyingError, match=message):
        tie(theories.architecture, theories, [("D", (0,)), cell])
    with pytest.raises(TyingError, match=message):
        fix_cells(theories.architecture, theories, {cell: 0})


# -- tie -------------------------------------------------------------------------


def test_tie_adds_a_chain_of_named_equations():
    theories = GenerativeTheories(shape_ad(), modular(2))
    tied = tie(theories.architecture, theories, [("A", (0, 0)), ("A", (0, 1)), ("A", (1, 1))])
    added = tied.sequents[len(theories.architecture.sequents) :]
    assert [s.name for s in added] == ["tie:A", "tie:A"]
    assert [sequent_text(s) for s in added] == [
        "⊤ ⊢ A(o₀, s₀) = A(o₀, s₁)",
        "⊤ ⊢ A(o₀, s₁) = A(o₁, s₁)",
    ]
    assert tied.signature == theories.architecture.signature
    assert tied.name == theories.architecture.name


def test_tie_ignores_repeats_and_short_lists():
    theories = GenerativeTheories(shape_ad(), modular(2))
    base = theories.architecture
    assert tie(base, theories, []) == base
    assert tie(base, theories, [("A", (0, 0))]) == base
    assert tie(base, theories, [("A", (0, 0)), ("A", (0, 0))]) == base
    twice = tie(base, theories, [("A", (0, 0)), ("A", (0, 1)), ("A", (0, 0))])
    assert len(twice.sequents) == len(base.sequents) + 1


def test_the_tied_theory_has_exactly_the_tied_models():
    theories = GenerativeTheories(shape_ad(), modular(3))
    tied = tie(theories.architecture, theories, [("A", (0, 0)), ("A", (1, 1))])
    equal = {"A": ((2, 0), (1, 2)), "D": (1, 1)}
    unequal = {"A": ((2, 0), (1, 1)), "D": (1, 1)}
    assert satisfied_by(theories, tied, equal) == (True, [])
    assert satisfied_by(theories, tied, unequal) == (False, ["tie:A"])


def test_any_two_entries_can_be_tied_whichever_tensors_they_belong_to():
    """Every entry has sort R, so an A entry and a D entry can be identified."""
    theories = GenerativeTheories(shape_ad(), modular(2))
    cross = tie(theories.architecture, theories, [("A", (1, 0)), ("D", (1,))])
    assert satisfied_by(theories, cross, {"A": ((0, 0), (1, 0)), "D": (0, 1)}) == (True, [])
    assert satisfied_by(theories, cross, {"A": ((0, 0), (1, 0)), "D": (0, 0)}) == (False, ["tie:A"])
    assert dimension(theories, cross) == 5 and count_models(theories, cross) == 2**5
    # the entries of a vector and of a matrix of unlike shape sorts are tied as well
    shape = Shape(
        {OUTCOME: 2, STATE: 3},
        (A_PARAMETER, D_PARAMETER, C_PARAMETER),
    )
    theories = GenerativeTheories(shape, modular(2))
    mixed = tie(theories.architecture, theories, [("C", (1,)), ("D", (2,)), ("A", (0, 2))])
    assert dimension(theories, mixed) == shape.entry_count - 2


# -- fix -------------------------------------------------------------------------


def test_fixing_a_cell_over_a_finite_arithmetic():
    theories = GenerativeTheories(shape_ad(), modular(3))
    fixed = fix_cells(theories.architecture, theories, {("A", (0, 1)): 2, ("D", (0,)): 1})
    added = fixed.sequents[len(theories.architecture.sequents) :]
    assert [(s.name, sequent_text(s)) for s in added] == [
        ("fix:A", "⊤ ⊢ A(o₀, s₁) = 2"),
        ("fix:D", "⊤ ⊢ D(s₀) = 1"),
    ]
    assert satisfied_by(theories, fixed, {"A": ((0, 2), (1, 1)), "D": (1, 0)}) == (True, [])
    assert satisfied_by(theories, fixed, {"A": ((0, 1), (1, 1)), "D": (0, 0)}) == (
        False,
        ["fix:A", "fix:D"],
    )


def test_fixing_over_an_arithmetic_that_is_not_listed_declares_the_constant():
    shape = shape_of({"A": ((1.0,),), "D": (1.0,)})
    for arithmetic, value, other in (
        (decimal_rationals(), F(1, 2), 0.25),
        (float64(), 0.5, 0.25),
    ):
        theories = GenerativeTheories(shape, arithmetic)
        fixed = fix_cells(theories.architecture, theories, {("A", (0, 0)): value})
        name = constant_name(R, value)
        assert fixed.signature.operation(name) == Operation(name, (), R)
        assert name not in theories.architecture.signature.operation_table
        assert satisfied_by(theories, fixed, {"A": ((0.5,),), "D": (1.0,)}) == (True, [])
        assert satisfied_by(theories, fixed, {"A": ((other,),), "D": (1.0,)}) == (
            False,
            ["fix:A"],
        )
        assert dimension(theories, fixed) == 1


def test_a_fixed_value_must_belong_to_the_arithmetic():
    finite = GenerativeTheories(shape_ad(), modular(3))
    with pytest.raises(TyingError, match="not an element of Z/3"):
        fix_cells(finite.architecture, finite, {("A", (0, 0)): 3})
    rationals = GenerativeTheories(shape_ad(), decimal_rationals())
    with pytest.raises(TyingError, match="not an element"):
        fix_cells(rationals.architecture, rationals, {("A", (0, 0)): 0.5})


# -- the ready-made hypotheses ---------------------------------------------------


def test_action_independent_ties_across_actions():
    theories = GenerativeTheories(shape_b(states=2, actions=3), modular(2))
    theory, description = action_independent(theories)
    added = theory.sequents[len(theories.architecture.sequents) :]
    # four state pairs, and a chain of two equations over three actions for each
    assert len(added) == 4 * 2 and {s.name for s in added} == {"tie:B"}
    assert "3 actions" in description and "4 pairs" in description
    assert description.endswith("4 of 12 entries are free")
    assert theory.name == "ActionIndependent(Arch{'S': 2, 'U': 3})"
    same = {"B": tuple(tuple((x, x, x) for x in row) for row in ((0, 1), (1, 1)))}
    assert satisfied_by(theories, theory, same) == (True, [])
    varying = {"B": (((0, 1, 0), (1, 1, 1)), ((1, 1, 1), (0, 0, 0)))}
    assert satisfied_by(theories, theory, varying) == (False, ["tie:B", "tie:B"])


def test_action_independent_with_one_action_changes_nothing():
    theories = GenerativeTheories(shape_b(states=2, actions=1), modular(2))
    theory, description = action_independent(theories)
    assert theory.sequents == theories.architecture.sequents
    assert description.endswith("4 of 4 entries are free")


def test_action_independent_needs_a_transition_tensor_with_an_action_axis():
    passive = GenerativeTheories(
        Shape({STATE: 2}, (Parameter("B", (STATE, STATE), 0),)), modular(2)
    )
    with pytest.raises(TyingError, match="no action axis"):
        action_independent(passive)
    without = GenerativeTheories(shape_ad(), modular(2))
    with pytest.raises(TyingError, match="no tensor B"):
        action_independent(without)


def test_zero_pattern_fixes_the_masked_entries():
    theories = GenerativeTheories(shape_ad(), modular(3))
    mask = ((True, False), (False, True))
    theory, description = zero_pattern(theories, "A", mask)
    added = theory.sequents[len(theories.architecture.sequents) :]
    assert [sequent_text(s) for s in added] == ["⊤ ⊢ A(o₀, s₀) = 0", "⊤ ⊢ A(o₁, s₁) = 0"]
    assert description == "2 entries of A are zero; 4 of 6 entries are free"
    assert satisfied_by(theories, theory, {"A": ((0, 2), (1, 0)), "D": (1, 2)}) == (True, [])
    assert satisfied_by(theories, theory, {"A": ((1, 2), (1, 0)), "D": (1, 2)}) == (
        False,
        ["fix:A"],
    )
    # a vector mask, and an empty mask
    vector, _ = zero_pattern(theories, "D", (False, True))
    assert dimension(theories, vector) == 5
    empty, text = zero_pattern(theories, "A", ((False, False), (False, False)))
    assert empty.sequents == theories.architecture.sequents
    assert text.startswith("0 entries of A are zero")


@pytest.mark.parametrize(
    ("parameter", "mask", "message"),
    [
        ("Z", ((True,),), "no tensor Z"),
        ("A", ((True, False),), "dimensions \\(1, 2\\), expected \\(2, 2\\)"),
        ("A", (True, False), "dimensions \\(2,\\)"),
        ("A", ((True, False), (True,)), "ragged"),
    ],
)
def test_bad_masks_are_refused(parameter, mask, message):
    theories = GenerativeTheories(shape_ad(), modular(2))
    with pytest.raises(TyingError, match=message):
        zero_pattern(theories, parameter, mask)


def test_deterministic_is_one_finite_disjunction_per_tensor():
    theories = GenerativeTheories(shape_ad(outcomes=3, states=2), modular(2))
    theory, description = deterministic(theories, "A")
    sequent = theory.sequents[-1]
    assert sequent.name == "point:A"
    assert sequent_text(sequent) == (
        "⊤ ⊢_{i₁:S} A(o₀, i₁) = 𝟏 ∧ A(o₁, i₁) = 𝟎 ∧ A(o₂, i₁) = 𝟎"
        " ∨ A(o₀, i₁) = 𝟎 ∧ A(o₁, i₁) = 𝟏 ∧ A(o₂, i₁) = 𝟎"
        " ∨ A(o₀, i₁) = 𝟎 ∧ A(o₁, i₁) = 𝟎 ∧ A(o₂, i₁) = 𝟏"
    )
    assert description == "each of the 2 columns of A is a point mass over 3 outcomes"
    # a vector has one column and a closed sequent
    vector, _ = deterministic(theories, "D")
    assert vector.sequents[-1].context == () and vector.sequents[-1].name == "point:D"
    # one entry only: the column is a point mass when that entry is one
    single = GenerativeTheories(Shape({STATE: 1}, (D_PARAMETER,)), modular(2))
    one, _ = deterministic(single, "D")
    assert sequent_text(one.sequents[-1]) == "⊤ ⊢ D(s₀) = 𝟏"


def test_deterministic_counts_follow_from_the_columns():
    """Each column picks the position of its one: ``k`` choices for a column of length ``k``."""
    # Z/2, A is 3x2: two columns of length 3, so 3 * 3 = 9 point-mass matrices.
    theories = GenerativeTheories(Shape({OUTCOME: 3, STATE: 2}, (A_PARAMETER,)), modular(2))
    assert count_models(theories, deterministic(theories, "A")[0]) == 9
    # Z/3, A is 2x2: 2 * 2 = 4.
    theories = GenerativeTheories(Shape({OUTCOME: 2, STATE: 2}, (A_PARAMETER,)), modular(3))
    point, _ = deterministic(theories, "A")
    assert count_models(theories, point) == 4
    # Z/2, B is 2x2x2: four columns of length two, 2 ** 4 = 16.
    theories = GenerativeTheories(shape_b(), modular(2))
    assert count_models(theories, deterministic(theories, "B")[0]) == 16
    # D alone, Z/3, length 2: one column, 2 choices.
    theories = GenerativeTheories(Shape({STATE: 2}, (D_PARAMETER,)), modular(3))
    assert count_models(theories, deterministic(theories, "D")[0]) == 2


def test_the_point_mass_sequent_is_exact_where_one_entry_equal_to_one_is_not():
    """Over Z/3 the column (2, 2) sums to one without being a point mass."""
    theories = GenerativeTheories(Shape({OUTCOME: 2, STATE: 1}, (A_PARAMETER,)), modular(3))
    point, _ = deterministic(theories, "A", base=theories.stochastic)
    unit_columns = [(x, y) for x in range(3) for y in range(3) if (x + y) % 3 == 1]
    assert unit_columns == [(0, 1), (1, 0), (2, 2)]
    accepted = [
        column
        for column in unit_columns
        if satisfied_by(theories, point, {"A": ((column[0],), (column[1],))})[0]
    ]
    assert accepted == [(0, 1), (1, 0)]
    assert count_models(theories, theories.stochastic) == 3
    assert count_models(theories, point) == 2


def test_deterministic_needs_a_law_axis():
    theories = GenerativeTheories(Shape({OUTCOME: 2}, (C_PARAMETER,)), modular(2))
    with pytest.raises(TyingError, match="no law axis"):
        deterministic(theories, "C")
    with pytest.raises(TyingError, match="no tensor A"):
        deterministic(theories, "A")


def test_symmetric_ties_transposed_entries_per_action():
    theories = GenerativeTheories(shape_b(states=3, actions=2), modular(2))
    theory, description = symmetric(theories)
    added = theory.sequents[len(theories.architecture.sequents) :]
    # three off-diagonal pairs for each of two actions
    assert len(added) == 6 and {s.name for s in added} == {"tie:B"}
    assert sequent_text(added[0]) == "⊤ ⊢ B(s₀, s₁, u₀) = B(s₁, s₀, u₀)"
    assert description == (
        "B is unchanged by exchanging its first two indices (6 equations); "
        "12 of 18 entries are free"
    )

    def over_actions(matrix):
        return {"B": tuple(tuple((x, x) for x in row) for row in matrix)}

    assert satisfied_by(theories, theory, over_actions(((0, 1, 0), (1, 1, 0), (0, 0, 1)))) == (
        True,
        [],
    )
    # B[0, 1] = 1 differs from B[1, 0] = 0, for each of the two actions
    skew = over_actions(((0, 1, 0), (0, 1, 0), (0, 0, 1)))
    assert satisfied_by(theories, theory, skew) == (False, ["tie:B", "tie:B"])


def test_symmetric_without_an_action_axis_and_its_errors():
    theories = GenerativeTheories(
        Shape({STATE: 3}, (Parameter("B", (STATE, STATE), 0),)), modular(2)
    )
    theory, _ = symmetric(theories, "B")
    assert len(theory.sequents) == len(theories.architecture.sequents) + 3
    assert dimension(theories, theory) == 6
    assert symmetric(theories)[0].sequents == theory.sequents  # B is the default
    unlike = GenerativeTheories(shape_ad(), modular(2))
    with pytest.raises(TyingError, match="two leading axes of one sort"):
        symmetric(unlike, "A")
    with pytest.raises(TyingError, match="two leading axes of one sort"):
        symmetric(unlike, "D")
    with pytest.raises(TyingError, match="no tensor B"):
        symmetric(unlike)


def test_hypotheses_can_be_stacked_through_base():
    theories = GenerativeTheories(shape_b(), modular(3))
    first, _ = action_independent(theories)
    both, _ = symmetric(theories, base=first)
    # classes: B[s', s, u] does not depend on u, and B[0,1] = B[1,0]: two diagonals and one pair
    assert dimension(theories, both) == 3
    assert count_models(theories, both) == 3**3


# -- dimension and the classes of cells -----------------------------------------


def test_classes_come_from_union_find_over_ties_and_fixes():
    theories = GenerativeTheories(shape_ad(), modular(3))
    theory = tie(theories.architecture, theories, [("A", (0, 0)), ("A", (0, 1))])
    theory = tie(theory, theories, [("A", (0, 1)), ("D", (1,))])
    theory = fix_cells(theory, theories, {("A", (1, 0)): 2})
    classes = cell_classes(theories, theory)
    assert all(isinstance(group, CellClass) for group in classes)
    assert [group.cells for group in classes] == [
        (("A", (0, 0)), ("A", (0, 1)), ("D", (1,))),
        (("A", (1, 0)),),
        (("A", (1, 1)),),
        (("D", (0,)),),
    ]
    assert [group.value for group in classes] == [None, "R:2", None, None]
    assert dimension(theories, theory) == 3


def test_tying_the_same_class_twice_or_in_a_cycle_does_not_change_the_count():
    theories = GenerativeTheories(shape_ad(), modular(2))
    once = tie(theories.architecture, theories, [("A", (0, 0)), ("A", (0, 1))])
    cycle = tie(once, theories, [("A", (0, 1)), ("A", (0, 0))])
    assert dimension(theories, once) == dimension(theories, cycle) == 5
    assert len(cycle.sequents) == len(once.sequents) + 1


def test_dimension_of_the_three_theories_of_a_real_model():
    model = gnn_io.load("markov_chain")
    theories = GenerativeTheories(shape_of(model.tensors), decimal_rationals())
    assert dimension(theories, theories.architecture) == theories.shape.entry_count == 21
    assert dimension(theories, theories.stochastic) == 21  # the laws are not equations of cells
    assert dimension(theories, theories.fixed(model.tensors)) == 0


def test_the_reader_ignores_sequents_that_are_not_equations_of_cells():
    theories = GenerativeTheories(shape_ad(), modular(2))
    s0, o0 = theories.index(STATE, 0), theories.index(OUTCOME, 0)
    junk = Operation("junk", (), OUTCOME)
    nested = Operation("nest", (STATE,), OUTCOME)
    zero_cell = App("A", (o0, s0))
    ignored = [
        Sequent((), TOP, Pred("nonneg", (zero_cell,)), "predicate"),
        Sequent((), Eq(zero_cell, zero_cell), BOTTOM, "premise"),
        Sequent((Var("x", STATE),), TOP, Eq(App("D", (Var("x", STATE),)), theories.value(1))),
        Sequent((), TOP, Eq(App("add", (zero_cell, zero_cell)), theories.value(0)), "sum"),
        Sequent((), TOP, Eq(App("A", (App("junk"), s0)), theories.value(1)), "arg"),
        Sequent((), TOP, Eq(App("A", (App("nest", (s0,)), s0)), theories.value(1)), "nest"),
        Sequent((), TOP, Eq(zero_cell, App("junk2")), "unknown"),
        Sequent((), TOP, Eq(App("add", (zero_cell, zero_cell)), zero_cell), "mixed"),
    ]
    theory = theories.architecture.extend(
        "Messy",
        operations=[junk, nested, Operation("junk2", (), R)],
        sequents=ignored,
    )
    assert dimension(theories, theory) == theories.shape.entry_count


def test_a_fix_may_come_first_and_zero_and_one_name_the_arithmetic_elements():
    theories = GenerativeTheories(shape_ad(), modular(3))
    a00 = cell_term(theories, ("A", (0, 0)))
    a01 = cell_term(theories, ("A", (0, 1)))
    theory = theories.architecture.extend(
        "Reversed",
        sequents=[
            Sequent((), TOP, Eq(theories.value(0), a00), "reversed"),
            Sequent((), TOP, Eq(a00, a01), "tie"),
            Sequent((), TOP, Eq(App("zero"), a01), "builtin zero"),
        ],
    )
    classes = cell_classes(theories, theory)
    assert classes[0].cells == (("A", (0, 0)), ("A", (0, 1))) and classes[0].value == "R:0"
    one = theories.architecture.extend(
        "One", sequents=[Sequent((), TOP, Eq(a00, App("one")), "one")]
    )
    assert cell_classes(theories, one)[0].value == "R:1"


def test_contradictory_fixes_are_reported():
    theories = GenerativeTheories(shape_ad(), modular(3))
    direct = fix_cells(theories.architecture, theories, {("A", (0, 0)): 1})
    direct = fix_cells(direct, theories, {("A", (0, 0)): 2})
    with pytest.raises(TyingError, match="to both R:1 and R:2"):
        dimension(theories, direct)
    through_a_tie = tie(theories.architecture, theories, [("A", (0, 0)), ("D", (0,))])
    through_a_tie = fix_cells(through_a_tie, theories, {("A", (0, 0)): 1, ("D", (0,)): 0})
    with pytest.raises(TyingError, match="fixes one class"):
        cell_classes(theories, through_a_tie)
    # and the enumeration agrees: such a theory has no model
    assert count_models(theories, through_a_tie) == 0


# -- the number of models is n ** dimension -------------------------------------

CASES = [
    # (label, shape, arithmetic, build the constrained theory, dimension derived by hand)
    ("architecture", shape_ad(), modular(2), lambda t: t.architecture, 6),
    (
        "tie three entries of A",
        shape_ad(),
        modular(2),
        lambda t: tie(t.architecture, t, [("A", (0, 0)), ("A", (0, 1)), ("A", (1, 1))]),
        4,
    ),
    (
        "overlapping ties merge into one class",
        shape_ad(),
        modular(3),
        lambda t: tie(
            tie(t.architecture, t, [("A", (0, 0)), ("A", (0, 1))]),
            t,
            [("A", (0, 1)), ("A", (1, 0))],
        ),
        4,
    ),
    (
        "tie an A entry with a D entry",
        shape_ad(),
        modular(3),
        lambda t: tie(t.architecture, t, [("A", (0, 0)), ("D", (1,))]),
        5,
    ),
    (
        "fix two entries",
        shape_ad(),
        modular(3),
        lambda t: fix_cells(t.architecture, t, {("A", (0, 0)): 1, ("D", (0,)): 0}),
        4,
    ),
    (
        "tie then fix the class",
        shape_ad(),
        modular(3),
        lambda t: fix_cells(
            tie(t.architecture, t, [("A", (0, 0)), ("A", (0, 1))]), t, {("A", (0, 1)): 1}
        ),
        4,
    ),
    (
        "zero pattern on the diagonal",
        shape_ad(),
        modular(2),
        lambda t: zero_pattern(t, "A", ((True, False), (False, True)))[0],
        4,
    ),
    ("action independent, Z/3", shape_b(), modular(3), lambda t: action_independent(t)[0], 4),
    ("symmetric with actions, Z/3", shape_b(), modular(3), lambda t: symmetric(t)[0], 6),
    (
        "action independent, A and B, Z/2",
        shape_ab(),
        modular(2),
        lambda t: action_independent(t)[0],
        8,
    ),
    ("symmetric, A and B, Z/2", shape_ab(), modular(2), lambda t: symmetric(t)[0], 10),
    (
        "action independent and symmetric, A and B, Z/2",
        shape_ab(),
        modular(2),
        lambda t: symmetric(t, base=action_independent(t)[0])[0],
        4 + 3,
    ),
    (
        "ties and a fix on the grid",
        Shape({OUTCOME: 2, STATE: 1}, (A_PARAMETER, D_PARAMETER)),
        grid(2),
        lambda t: fix_cells(
            tie(t.architecture, t, [("A", (0, 0)), ("A", (1, 0))]), t, {("D", (0,)): F(1, 2)}
        ),
        1,
    ),
]


@pytest.mark.parametrize(
    ("shape", "arithmetic", "build", "expected"),
    [case[1:] for case in CASES],
    ids=[case[0] for case in CASES],
)
def test_models_of_the_tied_architecture_number_n_to_the_dimension(
    shape, arithmetic, build, expected
):
    """Instance check of the tensor analog of Theorem 4.14 on small shapes."""
    theories = GenerativeTheories(shape, arithmetic)
    theory = build(theories)
    n = len(theories.base.elements(R))
    assert dimension(theories, theory) == expected
    assert count_models(theories, theory) == n**expected


def test_counting_is_exact_for_the_stochastic_and_fixed_theories():
    # Z/2, A is 2x2: a column (x, y) needs x + y = 1, so two columns each have 2 choices.
    theories = GenerativeTheories(Shape({OUTCOME: 2, STATE: 2}, (A_PARAMETER,)), modular(2))
    assert count_models(theories, theories.stochastic) == 2 * 2
    assert dimension(theories, theories.stochastic) == 4  # the laws are not counted
    tensors = {"A": ((1, 0), (0, 1))}
    fixed = theories.fixed(tensors)
    assert count_models(theories, fixed) == 1
    assert satisfied_by(theories, fixed, tensors) == (True, [])
    assert satisfied_by(theories, fixed, {"A": ((1, 1), (0, 0))}) == (
        False,
        ["fix:A", "fix:A"],
    )


def test_counting_decides_quantified_sequents():
    """Over Z/2 with D of length 2, some entry of D equals one in 3 of the 4 vectors."""
    theories = GenerativeTheories(shape_ad(), modular(2))
    some = Exists(Var("x", STATE), Eq(App("D", (Var("x", STATE),)), App("one")))
    theory = theories.architecture.extend("Some", sequents=[Sequent((), TOP, some, "some")])
    assert count_models(theories, theory) == 3 * 2**4  # 3 vectors D, any of the 16 matrices A
    assert dimension(theories, theory) == 6  # a quantified sequent is not an equation of cells


def test_counting_needs_a_finite_arithmetic_and_decides_closed_sequents_once():
    rationals = GenerativeTheories(shape_ad(), decimal_rationals())
    with pytest.raises(TyingError, match="finite arithmetic"):
        count_models(rationals, rationals.architecture)
    theories = GenerativeTheories(shape_ad(), modular(2))
    never = theories.architecture.extend("Never", sequents=[Sequent((), TOP, BOTTOM, "never")])
    assert count_models(theories, never) == 0
    # a theory over no tensors has one model, the empty assignment
    bare = GenerativeTheories(Shape({STATE: 2}, ()), modular(2))
    assert count_models(bare, bare.architecture) == 1


# -- satisfaction and its error paths -------------------------------------------


def test_satisfied_by_refuses_symbols_it_cannot_interpret():
    theories = GenerativeTheories(shape_ad(), float64())
    tensors = {"A": ((1.0, 0.0), (0.0, 1.0)), "D": (0.5, 0.5)}
    for name in ("R:bogus", "R:1e", "R:1"):
        theory = theories.architecture.extend("Odd", operations=[Operation(name, (), R)])
        with pytest.raises(TyingError, match="does not name an element of float64"):
            satisfied_by(theories, theory, tensors)
    with_argument = theories.architecture.extend("Odd", operations=[Operation("g", (STATE,), R)])
    with pytest.raises(TyingError, match="does not interpret the symbol g"):
        satisfied_by(theories, with_argument, tensors)
    wrong_sort = theories.architecture.extend("Odd", operations=[Operation("S:extra", (), STATE)])
    with pytest.raises(TyingError, match="does not interpret the symbol S:extra"):
        satisfied_by(theories, wrong_sort, tensors)
    extra_predicate = theories.architecture.extend("Odd", predicates=[Predicate("P", (R,))])
    with pytest.raises(TyingError, match="does not interpret the signature"):
        satisfied_by(theories, extra_predicate, tensors)


# -- repository models ------------------------------------------------------------

MODELS = ["markov_chain", "hmm_baseline", "static_perception", "simple_mdp", "actinf_pomdp_agent"]


@cache
def authored(name):
    return gnn_io.load(name)


def readings():
    """Every model in each reading of its transition tensor: ``(label, tensors)``."""
    for name in MODELS:
        model = authored(name)
        yield name, model.tensors
        if is_three_axis(model.tensors):
            yield f"{name}[action-outer]", gnn_io.action_outer(model).tensors


def theories_for(tensors):
    return GenerativeTheories(shape_of(tensors), decimal_rationals())


def is_three_axis(tensors):
    return "B" in tensors and isinstance(tensors["B"][0][0], tuple)


def test_action_independence_of_the_authored_transitions_agrees_with_direct_loops():
    seen = []
    for label, tensors in readings():
        theories = theories_for(tensors)
        if not is_three_axis(tensors):
            with pytest.raises(TyingError, match="no action axis"):
                action_independent(theories)
            continue
        B = tensors["B"]
        direct = all(
            len({B[n][p][u] for u in range(len(B[0][0]))}) == 1
            for n in range(len(B))
            for p in range(len(B[0]))
        )
        theory, _ = action_independent(theories)
        holds, failing = satisfied_by(theories, theory, tensors)
        assert holds == direct, label
        assert (failing == []) == direct and set(failing) <= {"tie:B"}
        seen.append(direct)
    assert seen  # the repository has models with an action axis
    # none of the authored files is action independent, so lift a real one that is not
    # indexed by actions: the HMM transition repeated over two actions.
    hmm = authored("hmm_baseline").tensors
    lifted = {**hmm, "B": tuple(tuple((x, x) for x in row) for row in hmm["B"])}
    theories = theories_for(lifted)
    theory, _ = action_independent(theories)
    assert satisfied_by(theories, theory, lifted) == (True, [])
    # and moving one entry of one action breaks it, with the violated tie named
    broken_row = ((0.7, 0.2), *lifted["B"][0][1:])
    broken = {**lifted, "B": (broken_row, *lifted["B"][1:])}
    assert satisfied_by(theories, theory, broken) == (False, ["tie:B"])


def test_symmetry_of_the_authored_transitions_agrees_with_direct_loops():
    verdicts = []
    for label, tensors in readings():
        if "B" not in tensors:
            continue
        theories = theories_for(tensors)
        B = tensors["B"]
        size = len(B)
        if is_three_axis(tensors):
            direct = all(
                B[i][j][u] == B[j][i][u]
                for i in range(size)
                for j in range(size)
                for u in range(len(B[0][0]))
            )
        else:
            direct = all(B[i][j] == B[j][i] for i in range(size) for j in range(size))
        theory, _ = symmetric(theories, "B")
        assert satisfied_by(theories, theory, tensors)[0] == direct, label
        verdicts.append(direct)
    assert True in verdicts and False in verdicts


def column_is_point_mass(column):
    return sorted(column) == [0.0] * (len(column) - 1) + [1.0]


def direct_columns(name, tensor):
    """The columns of a tensor along its first axis, by plain loops."""
    if name in ("D", "E"):
        return [list(tensor)]
    if name == "A":
        return [[tensor[o][s] for o in range(len(tensor))] for s in range(len(tensor[0]))]
    return [
        [tensor[n][p][u] for n in range(len(tensor))]
        for p in range(len(tensor[0]))
        for u in range(len(tensor[0][0]))
    ]


def test_point_mass_columns_agree_with_direct_loops_on_every_authored_tensor():
    results = {}
    for label, tensors in readings():
        theories = theories_for(tensors)
        for name in ("A", "B", "D", "E"):
            if name not in tensors:
                continue
            tensor = tensors[name]
            if name == "B" and not is_three_axis(tensors):
                columns = [[tensor[n][p] for n in range(len(tensor))] for p in range(len(tensor))]
            else:
                columns = direct_columns(name, tensor)
            direct = all(column_is_point_mass(c) for c in columns)
            theory, _ = deterministic(theories, name)
            holds, failing = satisfied_by(theories, theory, tensors)
            assert holds == direct, f"{label} {name}"
            assert failing == ([] if direct else [f"point:{name}"])
            results[(label, name)] = direct
    # In the action-outer reading each action's slice of the POMDP agent is a permutation matrix.
    assert results[("actinf_pomdp_agent[action-outer]", "B")] is True
    # The declared reading of the same literal is a different tensor, and it is not.
    assert results[("actinf_pomdp_agent", "B")] is False
    assert results[("markov_chain", "B")] is False


def test_the_pomdp_agent_slices_are_permutation_matrices_in_the_action_outer_reading():
    outer = gnn_io.action_outer(authored("actinf_pomdp_agent"))
    theories = theories_for(outer.tensors)
    point, _ = deterministic(theories, "B", base=theories.stochastic)
    # The authored D and E are 0.33333 three times, which is not exactly one over the
    # rationals; the point-mass and the other laws hold.
    assert satisfied_by(theories, point, outer.tensors) == (False, ["unit:D", "unit:E"])
    B = outer.tensors["B"]
    for action in range(3):
        slice_ = [[B[n][p][action] for p in range(3)] for n in range(3)]
        rows = [sorted(row) for row in slice_]
        columns = [sorted(slice_[n][p] for n in range(3)) for p in range(3)]
        assert all(r == [0.0, 0.0, 1.0] for r in rows + columns)


def test_a_fixed_value_is_named_by_the_carriers_own_element():
    """``1.0`` and ``True`` equal ``1`` in Z/2, but only ``R:1`` is hard coded."""
    theories = GenerativeTheories(Shape({STATE: 2}, (D_PARAMETER,)), modular(2))
    for spelling in (1, 1.0, True):
        fixed = fix_cells(theories.architecture, theories, {("D", (0,)): spelling})
        assert sequent_text(fixed.sequents[-1]) == "⊤ ⊢ D(s₀) = 1"
        assert fixed.signature == theories.architecture.signature
        assert dimension(theories, fixed) == 1
        assert count_models(theories, fixed) == 2
    tied = tie(theories.architecture, theories, [("D", (0,)), ("D", (1,))])
    both = fix_cells(fix_cells(tied, theories, {("D", (0,)): 1}), theories, {("D", (1,)): 1.0})
    assert dimension(theories, both) == 0 and count_models(theories, both) == 1


def test_constants_naming_equal_elements_fix_a_class_consistently():
    """Over float64, ``0.0`` and ``-0.0`` are different constants for one value."""
    shape = shape_of({"A": ((1.0,),), "D": (1.0,)})
    theories = GenerativeTheories(shape, float64())
    tied = tie(theories.architecture, theories, [("A", (0, 0)), ("D", (0,))])
    fixed = fix_cells(tied, theories, {("A", (0, 0)): 0.0, ("D", (0,)): -0.0})
    assert dimension(theories, fixed) == 0
    assert satisfied_by(theories, fixed, {"A": ((0.0,),), "D": (-0.0,)}) == (True, [])
    # a genuine clash is still reported, and so is a pair that cannot be decoded
    clash = fix_cells(tied, theories, {("A", (0, 0)): 0.0, ("D", (0,)): 0.5})
    with pytest.raises(TyingError, match="to both"):
        dimension(theories, clash)
    odd = tied.extend(
        "Odd",
        operations=[Operation("R:bogus", (), R), Operation("R:0.0", (), R)],
        sequents=[
            Sequent((), TOP, Eq(cell_term(theories, ("A", (0, 0))), App("R:bogus")), "fix:A"),
            Sequent((), TOP, Eq(cell_term(theories, ("D", (0,))), App("R:0.0")), "fix:D"),
        ],
    )
    with pytest.raises(TyingError, match="to both"):
        dimension(theories, odd)
