"""The bounded chase: congruence closure, firing, replay, and derivations."""

from itertools import permutations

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
    _same_branches,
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
from categorical_gnn.structures import enumerate_structures, table_structure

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


def _check_query(theory, query, expected, **bounds):
    answer = entails(theory, query.context, query.premise, query.conclusion, **bounds)
    assert answer is expected
    derived = derive_sequent(theory, query, **bounds)
    if expected is None:
        assert derived.status == "bound-exhausted" and not derived.proved and not derived.replayed
    else:
        assert derived.status == "saturated" and derived.proved is expected and derived.replayed
        initial = initial_branches(theory, query.context, query.premise)
        checked = replay(theory, initial, derived.proof)
        assert all(satisfies(b, query.conclusion, b.payload) for b in checked) is expected
    return derived


def test_unmentioned_applications_agree_with_all_unary_tables_on_a_two_element_carrier():
    theory = Theory("Free", Signature(("X",), (Operation("t", ("X",), "X"),)))
    tables = list(enumerate_structures(theory.signature, {"X": (0, 1)}))
    assert tables
    for query in (
        Sequent((X,), TOP, Eq(t(X), t(X)), "reflexivity"),
        Sequent((X, Y), Eq(X, Y), Eq(t(X), t(Y)), "congruence"),
        Sequent((X, Y), Eq(X, Y), Eq(t(t(X)), t(t(Y))), "nested"),
        Sequent((X,), TOP, Exists(Y, Eq(t(Y), t(Y))), "witness"),
        Sequent((X,), TOP, Eq(t(X), X), "a swap has no fixed point"),
        Sequent((X, Y), TOP, Eq(t(X), t(Y)), "the identity separates x and y"),
    ):
        expected = all(table.satisfies(query) for table in tables)
        derived = _check_query(theory, query, expected)
        assert not derived.proof.steps  # the theory has no rules


def test_goal_construction_is_branch_local_and_does_not_assert_queried_atoms():
    signature = Signature(("X",), (Operation("t", ("X",), "X"),), (Predicate("P", ("X",)),))
    theory = Theory("Free", signature)
    premise = Or((Eq(X, Y), Pred("P", (X,))))
    goal = Or((Eq(t(X), t(Y)), Pred("P", (t(X),))))
    initial = initial_branches(theory, (X, Y), premise)
    before = [branch.copy() for branch in initial]
    assert not any(satisfies(b, goal, b.payload) for b in initial)
    result = chase(theory, initial, goal=goal, max_rounds=1, max_elements=4)
    assert initial == before and result.status == "saturated"
    assert [satisfies(b, goal, b.payload) for b in result.branches] == [True, False]
    assert replay(theory, initial, result.proof) == result.branches
    assert initial == before
    _check_query(theory, Sequent((X, Y), premise, goal), False)


def test_a_constant_in_a_predicate_enables_a_rule_and_requires_saturation():
    signature = Signature(("X",), (Operation("a", (), "X"),), (Predicate("P", ("X",)),))
    rule = Sequent((X,), TOP, Pred("P", (X,)), "mark")
    query = Sequent((), TOP, Pred("P", (App("a"),)))
    _check_query(Theory("Free", signature), query, False)
    theory = Theory("Marked", signature, (rule,))
    _check_query(theory, query, None, max_rounds=1)
    # Even a reflexive goal cannot bypass a rule activated by its new constant.
    reflexive = Sequent((), TOP, Eq(App("a"), App("a")))
    _check_query(theory, reflexive, None, max_rounds=1)
    derived = _check_query(theory, query, True, max_rounds=2)
    assert [step.sequent for step in derived.proof.steps] == ["mark"]


def test_context_terms_under_a_binder_can_supply_the_first_witness_of_a_sort():
    tag = Var("y", "Tag")
    signature = Signature(
        ("X", "Tag"), (Operation("tag", ("X",), "Tag"), Operation("read", ("Tag",), "X"))
    )
    theory = Theory("Tags", signature)
    read = App("read", (tag,))
    goal = Exists(tag, And((Eq(tag, App("tag", (X,))), Eq(read, read))))
    query = Sequent((X,), TOP, goal)
    # The initial x, its tag, and the value read from that tag occupy three slots.
    _check_query(theory, query, None, max_elements=2)
    _check_query(theory, query, True, max_elements=3)


def test_a_total_operation_chain_can_inhabit_a_sort_but_a_cycle_alone_cannot():
    tag = Var("y", "Tag")
    read = App("read", (tag,))
    query = Sequent((), TOP, Exists(tag, Eq(read, read)))
    signature = Signature(
        ("Seed", "Tag"),
        (Operation("read", ("Tag",), "Tag"), Operation("tag", ("Seed",), "Tag")),
    )
    empty = Theory("Possibly empty", signature)
    _check_query(empty, query, False)
    pointed = empty.extend("Pointed", operations=(Operation("seed", (), "Seed"),))
    # seed, tag(seed), and read(tag(seed)) are needed, in that order.
    _check_query(pointed, query, None, max_elements=2)
    _check_query(pointed, query, True, max_elements=3)


def test_a_witness_introduced_by_a_rule_can_trigger_a_second_rule_during_replay():
    tag = Var("y", "Tag")
    signature = Signature(
        ("X", "Tag"),
        (Operation("read", ("Tag",), "X"),),
        (Predicate("Tag", ("Tag",)), Predicate("P", ("X",))),
    )
    tagged = Pred("Tag", (tag,))
    read = App("read", (tag,))
    marked = Pred("P", (read,))
    create = Sequent((), TOP, Exists(tag, tagged), "create")
    mark = Sequent((tag,), Eq(read, read), marked, "mark")
    theory = Theory("Tags", signature, (create, mark))
    query = Sequent((), TOP, Exists(tag, And((tagged, marked))))
    derived = _check_query(theory, query, True)
    assert [step.sequent for step in derived.proof.steps] == ["create", "mark"]
    with pytest.raises(ChaseError, match="premise"):
        replay(theory, initial_branches(theory, (), TOP), Proof(derived.proof.steps))


def test_goal_bounds_cover_new_applications_and_unresolved_witnesses():
    theory = Theory("Free", Signature(("X",), (Operation("t", ("X",), "X"),)))
    reflexive = Sequent((X,), TOP, Eq(t(X), t(X)))
    # x and t(x) need two slots, even though t(x) occurs twice.
    _check_query(theory, reflexive, None, max_elements=1)
    _check_query(theory, reflexive, True, max_elements=2, max_rounds=1)
    # The first wave supplies y = t(x). The next wave can build t(y) for that y.
    later = Sequent((X,), TOP, Exists(Y, And((Eq(Y, t(X)), Eq(t(Y), t(Y))))))
    _check_query(theory, later, None, max_rounds=1)
    _check_query(theory, later, True, max_rounds=2)
    # Each unsuccessful candidate y supplies a new candidate t(y).
    inverse = Sequent((X,), TOP, Exists(Y, Eq(t(Y), X)))
    _check_query(theory, inverse, None, max_rounds=2)
    _check_query(theory, inverse, None, max_elements=3)


def test_replay_rejects_invalid_or_unreachable_operation_requests():
    theory = Theory("Free", Signature(("X",), (Operation("t", ("X",), "X"),)))
    initial = initial_branches(theory, (X,), TOP)
    with pytest.raises(ChaseError, match="invalid application"):
        replay(theory, initial, Proof((), {(0,): (("t", (99,)),)}))
    with pytest.raises(ChaseError, match="never live"):
        replay(theory, initial, Proof((), {(99,): (("t", (0,)),)}))


def test_rule_premise_application_is_materialized_bounded_and_replayed():
    x = Var("x", "X")
    signature = Signature(
        ("X", "Y", "Z"),
        (
            Operation("a", ("X",), "Y"),
            Operation("b", ("X",), "Y"),
            Operation("g", ("X",), "Z"),
        ),
    )
    gx = App("g", (x,))
    ax, bx = App("a", (x,)), App("b", (x,))
    rule = Sequent((x,), Eq(gx, gx), Eq(ax, bx), "premise-term")
    theory = Theory("Premise terms", signature, (rule,))
    conclusion = Eq(ax, bx)
    query = Sequent((x,), TOP, conclusion, "conclusion")
    assert entails(theory, (x,), TOP, conclusion) is True
    derived = derive_sequent(theory, query)
    assert derived.status == "saturated" and derived.proved and derived.replayed
    assert [step.sequent for step in derived.proof.steps] == ["premise-term"]
    assert derived.proof.applications[(0,)] == (("a", (0,)), ("b", (0,)), ("g", (0,)))
    # The three elements x, a(x), b(x) leave no room for the premise's g(x).
    assert entails(theory, (x,), TOP, conclusion, max_elements=3) is None
    tight = derive_sequent(theory, query, max_elements=3)
    assert tight.status == "bound-exhausted" and not tight.proved and not tight.replayed
    assert entails(theory, (x,), TOP, conclusion, max_rounds=1) is None
    initial = initial_branches(theory, (x,), TOP)
    result = chase(theory, initial, goal=conclusion, max_rounds=4, max_elements=8)
    assert result.status == "saturated"
    assert _same_branches(result.branches, replay(theory, initial, result.proof))
    with pytest.raises(ChaseError, match="premise"):
        replay(theory, initial, Proof(derived.proof.steps))


def test_congruence_closure_keeps_all_three_colliding_results_in_every_order():
    keys = (("f", (0, 0)), ("f", (0, 1)), ("f", (1, 0)))
    for order in permutations(keys):
        state = ProofState()
        x0, y1, u2, v3 = (state.fresh("X") for _ in range(4))
        first = state.apply_op("f", (x0, x0), "X")
        second = state.apply_op("f", (x0, y1), "X")
        state.union(second, u2)
        third = state.apply_op("f", (y1, x0), "X")
        state.union(third, v3)
        assert (x0, y1, u2, v3, first) == (0, 1, 2, 3, 4)
        by_key = dict(state.table)
        assert sorted(by_key.values()) == [2, 3, 4]
        state.table = {key: by_key[key] for key in order}
        state.union(x0, y1)
        assert state.find(u2) == state.find(v3) == state.find(first)
        canonical_key = ("f", (state.find(x0), state.find(x0)))
        assert state.table == {canonical_key: state.find(u2)}
        assert all(state.find(value) == value for value in state.table.values())


def test_three_colliding_results_keep_u_equal_to_v_and_g_congruent():
    x, y, u, v = (Var(name, "X") for name in ("x", "y", "u", "v"))

    def f(left, right):
        return App("f", (left, right))

    def g(term):
        return App("g", (term,))

    signature = Signature(
        ("X",),
        (Operation("f", ("X", "X"), "X"), Operation("g", ("X",), "X")),
    )
    premise = And((Eq(f(x, x), f(x, x)), Eq(f(x, y), u), Eq(f(y, x), v)))
    theory = Theory("Collisions", signature, (Sequent((x, y), TOP, Eq(x, y), "all-X-equal"),))
    for conclusion in (Eq(u, v), Eq(g(u), g(v))):
        query = Sequent((x, y, u, v), premise, conclusion, "collision")
        assert entails(theory, query.context, query.premise, query.conclusion) is True
        derived = derive_sequent(theory, query)
        assert derived.status == "saturated" and derived.proved and derived.replayed
        initial = initial_branches(theory, query.context, query.premise)
        result = chase(theory, initial, goal=conclusion, max_rounds=16, max_elements=32)
        replayed = replay(theory, initial, result.proof)
        assert result.status == "saturated"
        assert _same_branches(result.branches, replayed)
        assert all(satisfies(branch, conclusion, branch.payload) for branch in replayed)


def test_replay_rejects_invalid_assignment_keys_sorts_and_dead_elements():
    x, y = Var("x", "X"), Var("y", "Y")
    theory = Theory(
        "False from true",
        Signature(("X", "Y")),
        (Sequent((y,), TOP, BOTTOM, "ex-falso"),),
    )
    initial = initial_branches(theory, (x, y), TOP)
    result = chase(theory, initial, max_rounds=2, max_elements=8)
    assert result.status == "saturated" and not result.branches
    assert len(result.proof.steps) == 1
    step = result.proof.steps[0]
    assert step.assignment == {y: 1}
    assert replay(theory, initial, result.proof) == ()
    invalid = (
        {},
        {x: 0},
        {x: 0, y: 1},
        {Var("y", "X"): 1},
        {y: 0},
        {y: 99},
        {y: 1, x: 0},
    )
    for assignment in invalid:
        with pytest.raises(ChaseError, match="assignment"):
            replay(
                theory,
                initial,
                Proof((Step("ex-falso", assignment, step.branch, index=0),)),
            )


def test_replay_comparison_checks_reconstructed_branches_not_only_truth():
    theory = Theory("Free", Signature(("X",), (Operation("t", ("X",), "X"),)))
    query = Sequent((X,), TOP, Eq(t(X), t(X)), "reflexive")
    derived = derive_sequent(theory, query)
    assert derived.status == "saturated" and derived.proved and derived.replayed
    initial = initial_branches(theory, query.context, query.premise)
    result = chase(theory, initial, goal=query.conclusion, max_rounds=2, max_elements=4)
    replayed = replay(theory, initial, result.proof)
    assert _same_branches(result.branches, replayed)
    altered = result.branches[0].copy()
    altered.fresh("X")
    assert satisfies(result.branches[0], query.conclusion, result.branches[0].payload)
    assert satisfies(altered, query.conclusion, altered.payload)
    assert not _same_branches(result.branches, (altered,))


def test_long_constructor_chain_uses_iterative_dependency_traversal():
    sorts = tuple(f"S{i}" for i in range(1501))
    operations = tuple(Operation(f"c{i}", (f"S{i - 1}",), f"S{i}") for i in range(1500, 0, -1))
    theory = Theory("Long chain", Signature(sorts, operations))
    x = Var("x", "S0")
    y = Var("y", "S1500")
    goal = Exists(y, Eq(y, y))
    assert entails(theory, (x,), TOP, goal, max_rounds=2, max_elements=1) is None
    derived = derive_sequent(
        theory, Sequent((x,), TOP, goal, "long-chain"), max_rounds=2, max_elements=1
    )
    assert derived.status == "bound-exhausted" and not derived.proved and not derived.replayed
    assert entails(theory, (x,), TOP, goal, max_rounds=1, max_elements=1501) is True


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
