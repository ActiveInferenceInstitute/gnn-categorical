"""The bounded chase: congruence closure, firing, replay, and derivations."""

import pytest

from categorical_gnn import cartesian, coherent
from categorical_gnn.arithmetic import decimal_rationals, grid, modular
from categorical_gnn.cartesian import Cartesian
from categorical_gnn.category import Arrow, Path, Presentation
from categorical_gnn.chase import (
    ChaseError,
    Proof,
    ProofState,
    Step,
    _assert_atom,
    _has_bottom,
    build_term,
    chase,
    derive_evaluation_laws,
    derive_sequent,
    disjuncts,
    entails,
    initial_branches,
    replay,
    satisfies,
)
from categorical_gnn.generative import shape_of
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
    Predicate,
    Sequent,
    Signature,
    Theory,
    Var,
)
from categorical_gnn.schema import schema_theory
from categorical_gnn.structures import table_structure

INVOLUTION = Presentation(
    "Involution", ("X",), (Arrow("t", "X", "X"),), ((Path("X", ("t", "t")), Path("X")),)
)
ORDER3 = Presentation(
    "Order3", ("X",), (Arrow("t", "X", "X"),), ((Path("X", ("t", "t", "t")), Path("X")),)
)
X, Y = Var("x", "X"), Var("y", "X")
COIN_SHAPE = shape_of({"A": ((0, 0), (0, 0)), "D": (0, 0)})


def t(term):
    return App("t", (term,))


# Congruence closure and formula satisfaction ----------------------------------------


def test_apply_op_creates_once_and_union_merges_classes_by_a_fixpoint():
    state = ProofState()
    a = state.fresh("X")
    b = state.apply_op("t", (a,), "X")
    c = state.apply_op("t", (a,), "X")
    assert b == c  # the same application is not recreated
    d = state.fresh("X")
    state.union(a, d)
    # after merging a and d, t(a) and t(d) are forced equal too (the application table closes)
    assert state.apply_op("t", (d,), "X") == state.find(b)
    assert state.elements_of("X") == sorted({state.find(a), state.find(b)})
    state.union(a, a)  # unioning an element with itself is a no-op, not an error


def test_union_of_arguments_forces_a_further_merge_of_their_results():
    state = ProofState()
    a = state.fresh("X")
    b = state.fresh("X")
    p = state.apply_op("t", (a,), "X")
    q = state.apply_op("t", (b,), "X")
    assert state.find(p) != state.find(q)
    state.union(a, b)
    assert state.find(p) == state.find(q)


def test_assert_atom_builds_a_predicate_fact_and_rejects_a_non_atomic_formula():
    theory = schema_theory(INVOLUTION)
    state = ProofState()
    a, b = state.fresh("X"), state.fresh("X")
    _assert_atom(theory, state, Pred("R", (X, Y)), {X: a, Y: b})
    assert satisfies(state, Pred("R", (X, Y)), {X: a, Y: b})
    with pytest.raises(ChaseError):
        _assert_atom(theory, state, TOP, {})


def test_satisfies_checks_existentials_and_disjunctions_over_existing_elements_only():
    state = ProofState()
    a = state.fresh("X")
    b = state.fresh("X")
    state.union(state.apply_op("t", (a,), "X"), b)
    assignment = {X: a, Y: b}
    assert satisfies(state, Exists(Y, Eq(t(X), Y)), {X: a})
    assert not satisfies(state, Eq(t(X), X), assignment)
    assert satisfies(state, Or((Eq(t(X), X), Eq(t(X), Y))), assignment)
    assert satisfies(state, And((TOP, Eq(t(X), Y))), assignment)
    assert not satisfies(state, BOTTOM, assignment)
    assert not satisfies(state, Pred("P", (X,)), assignment)
    state.add_fact("P", (state.find(a),))
    assert satisfies(state, Pred("P", (X,)), assignment)


def test_disjuncts_distributes_conjunction_over_disjunction_and_renames_existentials_apart():
    formula = And((Or((Eq(t(X), X), Pred("P", (X,)))), Exists(Y, Eq(X, Y))))
    branches = disjuncts(formula)
    assert len(branches) == 2
    for fresh, atoms in branches:
        assert len(fresh) == 1 and fresh[0].name not in {"x", "y"}
        assert len(atoms) == 2
    assert disjuncts(TOP) == [((), ())]
    assert disjuncts(BOTTOM) == []
    assert _has_bottom(And((TOP, BOTTOM)))
    assert _has_bottom(Or((BOTTOM, BOTTOM)))
    assert _has_bottom(Exists(X, BOTTOM))
    assert not _has_bottom(Or((BOTTOM, TOP)))


def test_build_term_creates_results_lookup_term_does_not():
    from categorical_gnn.chase import lookup_term

    theory = schema_theory(INVOLUTION)
    state = ProofState()
    a = state.fresh("X")
    assignment = {X: a}
    assert lookup_term(state, t(X), assignment) is None
    built = build_term(state, t(X), theory, assignment)
    assert lookup_term(state, t(X), assignment) == built


# The chase itself, and replay as an independent checker -------------------------------


def test_chase_saturates_the_involution_into_the_two_class_swap_or_fixed_structure():
    theory = schema_theory(INVOLUTION)
    branches = initial_branches(theory, (X,), TOP)
    result = chase(theory, branches, max_rounds=10, max_elements=16)
    assert result.status == "saturated"
    (final,) = result.branches
    a = final.payload[X]
    assert satisfies(final, Eq(t(t(X)), X), {X: a})  # t is a genuine involution throughout


def test_chase_fires_at_most_one_rule_per_branch_per_round_and_the_proof_records_it():
    theory = schema_theory(INVOLUTION)
    result = chase(theory, initial_branches(theory, (X,), TOP), max_rounds=10, max_elements=16)
    assert len(result.proof.steps) >= 1
    assert all(step.sequent == "path-0" for step in result.proof.steps)


def test_replay_reaches_the_same_branches_as_the_original_chase():
    theory = schema_theory(ORDER3)
    initial = initial_branches(theory, (X,), TOP)
    result = chase(theory, initial, max_rounds=10, max_elements=16)
    assert result.status == "saturated"
    replayed = replay(theory, initial, result.proof)
    by_branch = {b.branch: b for b in result.branches}
    for state in replayed:
        original = by_branch[state.branch]
        assert state.facts == original.facts
        assert {k: state.find(v) for k, v in state.payload.items()} == {
            k: original.find(v) for k, v in original.payload.items()
        }


def test_replay_rejects_a_step_whose_premise_does_not_actually_hold():
    theory = schema_theory(INVOLUTION)
    initial = initial_branches(theory, (X,), TOP)
    result = chase(theory, initial, max_rounds=10, max_elements=16)
    bogus_sequent = Sequent((X,), Eq(t(X), X), BOTTOM, "path-0")
    tampered = Theory(theory.name, theory.signature, (bogus_sequent,))
    with pytest.raises(ChaseError):
        replay(tampered, initial, result.proof)


def test_replay_rejects_a_step_whose_conclusion_already_held():
    theory = schema_theory(INVOLUTION)
    initial = initial_branches(theory, (X,), TOP)
    result = chase(theory, initial, max_rounds=10, max_elements=16)
    redundant = Sequent((X,), TOP, TOP, "path-0")
    tampered = Theory(theory.name, theory.signature, (redundant,))
    with pytest.raises(ChaseError):
        replay(tampered, initial, result.proof)


def test_replay_checks_live_branch_index_range_and_name_and_supports_legacy_indexless_steps():
    theory = schema_theory(INVOLUTION)
    initial = initial_branches(theory, (X,), TOP)
    result = chase(theory, initial, max_rounds=10, max_elements=16)
    with pytest.raises(ChaseError, match="no live branch"):
        replay(theory, initial, Proof((Step("path-0", result.proof.steps[0].assignment, (99,)),)))
    with pytest.raises(ChaseError, match="out-of-range"):
        replay(
            theory,
            initial,
            Proof((Step("path-0", result.proof.steps[0].assignment, (0,), index=99),)),
        )
    with pytest.raises(ChaseError, match="expected 'wrong'"):
        replay(
            theory,
            initial,
            Proof((Step("wrong", result.proof.steps[0].assignment, (0,), index=0),)),
        )
    indexless = Proof(tuple(Step(s.sequent, s.assignment, s.branch) for s in result.proof.steps))
    assert len(replay(theory, initial, indexless)) == 1


def test_a_tight_bound_is_reported_as_not_found_and_never_as_a_refutation():
    theory = schema_theory(INVOLUTION)
    result = chase(theory, initial_branches(theory, (X,), TOP), max_rounds=10, max_elements=1)
    assert result.status == "bound-exhausted"
    assert entails(theory, (X,), TOP, Eq(t(t(X)), X), max_rounds=10, max_elements=1) is None
    derived = derive_sequent(
        theory, Sequent((X,), TOP, Eq(t(t(X)), X), "inv"), max_rounds=10, max_elements=1
    )
    assert derived.status == "bound-exhausted" and not derived.proved and not derived.replayed


def test_disjunctive_premises_open_one_branch_per_disjunct_that_must_all_be_closed():
    # Over a theory with no sequents, "x = a or x = b" entails "x = a or x = b" (trivially,
    # each branch asserts its own disjunct), but not the stronger "x = a" alone.
    signature = Signature(("X",), (Operation("a", (), "X"), Operation("b", (), "X")))
    theory = Theory("T", signature)
    a, b = App("a"), App("b")
    premise = Or((Eq(X, a), Eq(X, b)))
    assert entails(theory, (X,), premise, premise) is True
    assert entails(theory, (X,), premise, Eq(X, a)) is False


def test_firing_an_existential_conclusion_creates_a_fresh_witness_element():
    # Every X-point has a tag, a Y-point it is R-related to; a different sort so the fresh
    # witness is never itself assigned to the rule's own context variable, and the chase
    # reaches a fixpoint instead of cascading.
    tag = Var("y", "Y")
    signature = Signature(("X", "Y"), predicates=(Predicate("R", ("X", "Y")),))
    rule = Sequent((X,), TOP, Exists(tag, Pred("R", (X, tag))), "has-a-tag")
    theory = Theory("T", signature, (rule,))
    result = chase(theory, initial_branches(theory, (X,), TOP), max_rounds=5, max_elements=8)
    assert result.status == "saturated"
    (branch,) = result.branches
    assert branch.elements_of("Y") and len(branch.elements_of("X")) == 1
    a = branch.payload[X]
    assert satisfies(branch, Exists(tag, Pred("R", (X, tag))), {X: a})


def test_disjuncts_keeps_shadowing_binders_apart_and_sorted():
    outer = Var("x", "X")
    inner_same = Exists(Var("x", "X"), Pred("R", (Var("x", "X"),)))
    same_sort = Exists(outer, And((Pred("P", (outer,)), inner_same)))
    branches = disjuncts(same_sort)
    assert len(branches) == 1
    fresh, atoms = branches[0]
    assert len(fresh) == 2 and fresh[0] != fresh[1]
    assert [v.sort for v in fresh] == ["X", "X"]
    assert atoms == (Pred("P", (fresh[0],)), Pred("R", (fresh[1],)))
    inner_other = Exists(Var("x", "Y"), Pred("Q", (Var("x", "Y"),)))
    other_sort = Exists(outer, And((Pred("P", (outer,)), inner_other)))
    branches_other = disjuncts(other_sort)
    assert len(branches_other) == 1
    fresh_other, atoms_other = branches_other[0]
    assert [v.sort for v in fresh_other] == ["X", "Y"]
    assert atoms_other == (Pred("P", (fresh_other[0],)), Pred("Q", (fresh_other[1],)))


def test_satisfies_matches_a_structure_on_shadowed_and_same_name_variables():
    signature = Signature(
        ("X", "Y"),
        predicates=(
            Predicate("P", ("X",)),
            Predicate("R", ("X",)),
            Predicate("Q", ("Y",)),
        ),
    )
    structure = table_structure(
        signature,
        {"X": (0, 1), "Y": (2, 3)},
        predicates={"P": {(0,)}, "R": {(1,)}, "Q": {(2,)}},
    )
    state = ProofState()
    x0, x1 = state.fresh("X"), state.fresh("X")
    y2, y3 = state.fresh("Y"), state.fresh("Y")
    state.add_fact("P", (x0,))
    state.add_fact("R", (x1,))
    state.add_fact("Q", (y2,))
    assert (x0, x1, y2, y3) == (0, 1, 2, 3)
    outer = Var("x", "X")
    inner_x = Var("x", "X")
    inner_y = Var("x", "Y")
    formulas = [
        Exists(outer, And((Pred("P", (outer,)), Exists(inner_x, Pred("R", (inner_x,)))))),
        Exists(outer, And((Pred("P", (outer,)), Exists(inner_y, Pred("Q", (inner_y,)))))),
        Exists(outer, And((Pred("P", (outer,)), Pred("R", (outer,))))),
    ]
    for formula in formulas:
        assert satisfies(state, formula, {}) == structure.satisfies_formula(formula, {})
    shared_name = And((Pred("P", (Var("x", "X"),)), Pred("Q", (Var("x", "Y"),))))
    assignment = {Var("x", "X"): x0, Var("x", "Y"): y2}
    assert satisfies(state, shared_name, assignment)
    assert structure.satisfies_formula(shared_name, assignment)


# A regression against coherent.entails's decisions on schema theories ----------------


@pytest.mark.parametrize("presentation", [INVOLUTION, ORDER3])
def test_chase_entails_agrees_with_coherent_entails_on_an_existential_and_an_equation(
    presentation,
):
    cart = Cartesian(presentation)
    theory = schema_theory(presentation)
    cases = [
        ((X,), TOP, Exists(Y, Eq(t(Y), X))),
        ((X,), TOP, Eq(t(X), X)),
        ((), TOP, Exists(X, TOP)),
        ((X,), Eq(t(X), X), Eq(t(t(X)), X)),
    ]
    for context, premise, conclusion in cases:
        decided = coherent.entails(cart, context, premise, conclusion)
        chased = entails(theory, context, premise, conclusion)
        assert chased is not None
        assert chased == decided


def test_chase_entails_agrees_with_coherent_on_shadowed_variables():
    cart = Cartesian(INVOLUTION)
    theory = schema_theory(INVOLUTION)
    outer = Var("x", "X")
    nested = Exists(outer, Eq(outer, outer))
    shadowed_t = Exists(outer, And((Eq(outer, Y), Exists(outer, Eq(t(outer), Y)))))
    cases = [
        ((X,), TOP, Exists(outer, And((Eq(outer, outer), nested)))),
        ((Y,), TOP, shadowed_t),
        ((X,), TOP, Exists(Y, And((Eq(X, Y), Exists(outer, Eq(t(outer), Y)))))),
    ]
    for context, premise, conclusion in cases:
        decided = coherent.entails(cart, context, premise, conclusion)
        chased = entails(theory, context, premise, conclusion)
        assert chased is not None
        assert chased == decided


def test_chase_entails_agrees_on_the_image_of_the_fixed_points_inclusion_into_the_involution():
    presentation, family, _models = cartesian.examples()[0]
    cart = Cartesian(presentation)
    theory = schema_theory(presentation)
    fixed, plain = family[1], family[0]
    (inclusion,) = cart.homs(fixed, plain)
    ys, image = coherent.image(cart, inclusion)
    fixed_point = Eq(t(ys[0]), ys[0])
    assert coherent.equivalent(cart, ys, image, fixed_point)
    assert entails(theory, ys, image, fixed_point) is True
    assert entails(theory, ys, fixed_point, image) is True


# Finite-semiring evaluation laws derived from the hard-coded stochastic theory --------


@pytest.mark.parametrize(
    ("modulus", "expected_branches"),
    [
        (2, {"nonneg:p": 16, "unit:p": 8}),  # 2**3 stochastic models, 2 outcomes for nonneg:p
        (3, {"nonneg:p": 54, "unit:p": 27}),  # 3**3 stochastic models, 2 outcomes for nonneg:p
    ],
)
def test_chase_derives_translated_law_sequents_over_finite_semirings(modulus, expected_branches):
    results = derive_evaluation_laws(COIN_SHAPE, modular(modulus))
    assert [r.name for r in results] == ["nonneg:p", "unit:p"]
    for item in results:
        assert item.status == "saturated"
        assert item.proved is True
        assert item.replayed is True
        assert item.branches == expected_branches[item.name]
        assert item.steps > 0


def test_chase_derives_every_outcome_law_sequent_including_hard_coding_over_z2():
    results = derive_evaluation_laws(COIN_SHAPE, modular(2), include_hard_coding=True)
    assert len(results) > 2
    assert all(r.status == "saturated" and r.proved and r.replayed for r in results)


def test_chase_refutes_translated_law_sequents_over_the_grid_with_overflow():
    results = derive_evaluation_laws(COIN_SHAPE, grid(2))
    assert [r.name for r in results] == ["nonneg:p", "unit:p"]
    assert all(r.status == "saturated" and r.replayed and not r.proved for r in results)


def test_derive_evaluation_laws_rejects_non_finite_arithmetic():
    with pytest.raises(ValueError, match="not finite"):
        derive_evaluation_laws(COIN_SHAPE, decimal_rationals())
