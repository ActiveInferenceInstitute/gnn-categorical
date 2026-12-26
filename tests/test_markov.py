"""The finite stochastic layer: exact laws and kernels, category laws, Bayes, free energies.

The category laws and the functoriality of prediction are instance-checked over every
kernel with entries in {0, 1/2, 1} between supports of size at most two, and over a
deterministic sample at size three. Those are finite checks of statements that FEP_Formal
proves in Lean; nothing here proves them.
"""

import math
from fractions import Fraction as F
from itertools import islice, product

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from categorical_gnn import gnn_io, markov
from categorical_gnn.fep_formal_bridge import load_crosswalk
from categorical_gnn.markov import (
    FiniteKernel,
    FiniteLaw,
    FinKernCat,
    GenerativeModel,
    MarkovError,
    PredictiveFunctor,
    all_kernels,
    all_laws,
    ambiguity,
    bayes_consistent,
    category_comp,
    category_identity,
    category_laws_hold,
    comp,
    comp_assoc_holds,
    comp_identity_left_holds,
    comp_identity_right_holds,
    conditional_entropy,
    cross_entropy,
    decimal,
    default_labels,
    deterministic,
    efe_decomposition_residual,
    entropy,
    epistemic_value,
    evaluation_agrees,
    evaluation_reduct_law,
    expected_free_energy,
    finite_kl,
    full_support,
    identity,
    joint,
    joint_fst_marginal_holds,
    kl_fun,
    map_comp_holds,
    mutual_information,
    outcome_surprisal,
    planned_outcome,
    planned_state,
    posterior,
    posterior_agrees,
    posterior_mul_predictive_holds,
    posterior_state,
    pragmatic_cost,
    predicted_joint,
    predicted_outcome,
    predicted_state,
    predictive,
    predictive_comp_holds,
    predictive_identity_holds,
    product_marginals_hold,
    risk,
    rollout_kernel,
    variational_free_energy,
)

GRID = (F(0), F(1, 2), F(1))
SUPPORTS = {1: ("p0",), 2: ("p0", "p1"), 3: ("p0", "p1", "p2")}
SIZES = (1, 2)

# Two states, two outcomes, two policies. Policy u0 keeps the state, u1 resets it to the
# uniform law. Every column is exactly normalized.
A = ((0.9, 0.2), (0.1, 0.8))
B = (((1.0, 0.5), (0.0, 0.5)), ((0.0, 0.5), (1.0, 0.5)))
C = (0.7, 0.3)
D = (0.8, 0.2)
E = (0.5, 0.5)


@pytest.fixture
def model() -> GenerativeModel:
    return GenerativeModel.from_tensors(A=A, B=B, C=C, D=D, E=E)


# --- reading numbers and constructing laws -------------------------------------------------


def test_decimal_reads_floats_through_their_shortest_form():
    assert decimal(0.1) == F(1, 10) and decimal(0.33333) == F(33333, 100000)
    assert decimal(F(1, 3)) == F(1, 3) and decimal(2) == F(2)
    assert decimal(np.float64(0.1)) == F(1, 10) and decimal(np.int64(3)) == F(3)
    for bad in (True, "0.5", float("nan"), float("inf"), None):
        with pytest.raises(MarkovError):
            decimal(bad)


def test_laws_validate_on_construction():
    law = FiniteLaw(("a", "b"), {"a": 0.25, "b": 0.75})
    assert law("a") == F(1, 4) and law.mass["b"] == F(3, 4)
    for support, mass in [
        ((), {}),
        (("a", "a"), {"a": 1}),
        (("a", "b"), {"a": 1}),
        (("a", "b"), {"a": F(3, 2), "b": F(-1, 2)}),
        (("a", "b"), {"a": F(1, 3), "b": F(1, 3)}),
    ]:
        with pytest.raises(MarkovError):
            FiniteLaw(support, mass)
    assert len({law, FiniteLaw(("a", "b"), {"a": F(1, 4), "b": F(3, 4)})}) == 1
    assert law != FiniteLaw(("b", "a"), {"a": F(1, 4), "b": F(3, 4)}) and law != "law"
    with pytest.raises(TypeError):
        law.mass["a"] = F(1)  # type: ignore[index]


def test_from_tensor_refuses_a_decimal_reading_that_is_not_normalized():
    with pytest.raises(MarkovError, match="99999/100000"):
        FiniteLaw.from_tensor(default_labels("s", 3), (0.33333,) * 3)
    rescaled = FiniteLaw.from_tensor(default_labels("s", 3), (0.33333,) * 3, normalize=True)
    assert rescaled == FiniteLaw.uniform(default_labels("s", 3))
    with pytest.raises(MarkovError, match="not one"):
        FiniteLaw.from_tensor(("a", "b"), (0.0, 0.0), normalize=True)
    with pytest.raises(MarkovError, match="negative"):
        FiniteLaw.from_tensor(("a", "b"), (1.5, -0.5))
    with pytest.raises(MarkovError, match="support of 2"):
        FiniteLaw.from_tensor(("a", "b"), (1.0,))


def test_point_mass_uniform_product_marginals_and_map():
    point = FiniteLaw.point_mass(("a", "b"), "b")
    assert point.mass == {"a": 0, "b": 1}
    with pytest.raises(MarkovError):
        FiniteLaw.point_mass(("a", "b"), "c")
    p, q = (
        FiniteLaw.uniform(("a", "b")),
        FiniteLaw(("x", "y", "z"), {"x": F(1, 2), "y": F(1, 2), "z": 0}),
    )
    pair = p.product(q)
    assert pair.mass[("a", "y")] == F(1, 4) and len(pair.support) == 6
    assert product_marginals_hold(p, q)
    assert pair.fst_marginal() == p and pair.snd_marginal() == q
    parity = FiniteLaw(tuple(range(4)), {n: F(1, 4) for n in range(4)}).map(lambda n: n % 2, (0, 1))
    assert parity == FiniteLaw.uniform((0, 1))
    with pytest.raises(MarkovError, match="outside the target"):
        p.map(lambda x: "elsewhere", ("a",))


def test_marginals_need_a_full_product_support():
    ragged = FiniteLaw(
        ((0, 0), (0, 1), (1, 0)), {(0, 0): F(1, 3), (0, 1): F(1, 3), (1, 0): F(1, 3)}
    )
    with pytest.raises(MarkovError, match="full product"):
        ragged.fst_marginal()
    with pytest.raises(MarkovError, match="pairs"):
        FiniteLaw((0, 1), {0: F(1, 2), 1: F(1, 2)}).snd_marginal()


# --- kernels -------------------------------------------------------------------------------


def test_kernel_validation_and_layouts():
    kernel = FiniteKernel.from_tensor(("x", "y"), ("u", "v"), ((0.5, 0.5), (1.0, 0.0)))
    assert kernel("x", "u") == F(1, 2) and kernel.row("y").mass == {"u": 1, "v": 0}
    assert kernel.rows() == ((F(1, 2), F(1, 2)), (F(1), F(0)))
    columns = ((0.5, 1.0), (0.5, 0.0))
    assert FiniteKernel.from_column_tensor(("x", "y"), ("u", "v"), columns) == kernel
    assert hash(kernel) == hash(FiniteKernel.from_column_tensor(("x", "y"), ("u", "v"), columns))
    assert kernel != "kernel" and kernel != FiniteKernel.identity(("x", "y"))
    assert kernel != FiniteKernel.from_tensor(("x", "y"), ("u", "v"), ((0.5, 0.5), (0.5, 0.5)))
    repaired = FiniteKernel.from_tensor(("x",), ("u", "v"), ((2.0, 2.0),), normalize=True)
    assert repaired.rows() == ((F(1, 2), F(1, 2)),)
    for rows in (((0.5, 0.5),), ((0.5, 0.4), (1.0, 0.0)), ((1.0,), (1.0,))):
        with pytest.raises(MarkovError):
            FiniteKernel.from_tensor(("x", "y"), ("u", "v"), rows)
    with pytest.raises(MarkovError, match="3 by 2"):
        FiniteKernel.from_column_tensor(("x", "y"), ("u", "v", "w"), columns)
    with pytest.raises(MarkovError, match="one row"):
        FiniteKernel(("x", "y"), ("u",), {"x": {"u": F(1)}})
    with pytest.raises(MarkovError, match="cover the target"):
        FiniteKernel(("x",), ("u", "v"), {"x": {"u": F(1)}})


def test_composition_order_matches_lean_comp_later_earlier():
    earlier = FiniteKernel.from_tensor(("x",), ("y0", "y1"), ((0.25, 0.75),))
    later = FiniteKernel.from_tensor(("y0", "y1"), ("z0", "z1"), ((1.0, 0.0), (0.5, 0.5)))
    both = comp(later, earlier)
    assert both.source == ("x",) and both.target == ("z0", "z1")
    # sum over y of earlier[x][y] * later[y][z]
    assert both("x", "z0") == F(1, 4) * 1 + F(3, 4) * F(1, 2) and both == later.comp(earlier)
    with pytest.raises(MarkovError, match="earlier"):
        comp(earlier, later)


def test_identity_and_deterministic():
    flip = deterministic(("t", "f"), ("t", "f"), lambda b: "f" if b == "t" else "t")
    assert flip.rows() == ((F(0), F(1)), (F(1), F(0)))
    assert comp(flip, flip) == identity(("t", "f")) == FiniteKernel.identity(("t", "f"))
    assert FiniteKernel.deterministic(("t",), ("a", "b"), lambda _x: "b").rows() == ((F(0), F(1)),)
    with pytest.raises(MarkovError, match="outside the target"):
        deterministic(("t",), ("a",), lambda _x: "z")


def test_predictive_joint_and_posterior_are_exact():
    prior = FiniteLaw.from_tensor(("x0", "x1"), (0.3, 0.7))
    kernel = FiniteKernel.from_tensor(("x0", "x1"), ("y0", "y1"), ((0.9, 0.1), (0.2, 0.8)))
    law = joint(prior, kernel)
    assert law.mass[("x0", "y0")] == F(27, 100)
    evidence = predictive(prior, kernel)
    assert evidence.mass == {"y0": F(27, 100) + F(14, 100), "y1": F(3, 100) + F(56, 100)}
    post = posterior(prior, kernel, "y0")
    assert post.mass["x0"] == F(27, 41) and kernel.posterior(prior, "y0") == post
    assert kernel.predictive(prior) == evidence and kernel.joint(prior) == law
    assert posterior_mul_predictive_holds(prior, kernel, "y1")
    with pytest.raises(MarkovError, match="not in the target"):
        posterior(prior, kernel, "nowhere")
    with pytest.raises(MarkovError, match="prior support"):
        joint(FiniteLaw.uniform(("a", "b")), kernel)


def test_posterior_is_undefined_where_the_evidence_has_zero_mass():
    prior = FiniteLaw.uniform(("x0", "x1"))
    never = FiniteKernel.from_tensor(("x0", "x1"), ("y0", "y1"), ((1.0, 0.0), (1.0, 0.0)))
    with pytest.raises(MarkovError, match="zero"):
        posterior(prior, never, "y1")
    assert bayes_consistent(prior, never)


# --- exhaustive instance checks over small supports ---------------------------------------


def kernels(source: int, target: int):
    return list(all_kernels(SUPPORTS[source], SUPPORTS[target], GRID))


def test_enumeration_counts():
    assert len(list(all_laws(SUPPORTS[2], GRID))) == 3
    assert len(list(all_laws(SUPPORTS[3], GRID))) == 6
    assert [len(kernels(a, b)) for a, b in [(1, 1), (1, 2), (2, 1), (2, 2)]] == [1, 3, 1, 9]
    assert len(kernels(3, 3)) == 216


def test_identity_laws_and_prediction_for_every_small_kernel():
    checked = 0
    for a, b in product(SIZES, repeat=2):
        for kernel in kernels(a, b):
            assert comp_identity_right_holds(kernel) and comp_identity_left_holds(kernel)
            assert joint_fst_marginal_holds(next(all_laws(SUPPORTS[a], GRID)), kernel)
            for prior in all_laws(SUPPORTS[a], GRID):
                assert bayes_consistent(prior, kernel)
                assert joint_fst_marginal_holds(prior, kernel)
                checked += 1
    assert checked > 20
    for n in SIZES:
        for prior in all_laws(SUPPORTS[n], GRID):
            assert predictive_identity_holds(prior)


def test_associativity_and_predictive_comp_for_every_small_chain():
    chains = 0
    for a, b, c, d in product(SIZES, repeat=4):
        for first, second, third in product(kernels(a, b), kernels(b, c), kernels(c, d)):
            assert comp_assoc_holds(third, second, first)
            chains += 1
        for earlier, later in product(kernels(a, b), kernels(b, c)):
            for prior in all_laws(SUPPORTS[a], GRID):
                assert predictive_comp_holds(prior, later, earlier)
    assert chains > 1000


def test_category_and_functor_laws_for_every_small_morphism_chain():
    functor = PredictiveFunctor()
    for a, b, c, d in product(SIZES, repeat=4):
        x, y = FinKernCat(SUPPORTS[a]), FinKernCat(SUPPORTS[b])
        for f, g, h in product(kernels(a, b), kernels(b, c), kernels(c, d)):
            assert category_laws_hold(f, g, h)
            assert x.hom_contains(y, f)
        for f, g in product(kernels(a, b), kernels(b, c)):
            for law in all_laws(SUPPORTS[a], GRID):
                assert functor.preserves_composition(f, g, law)
                assert functor.contains(x, law) and not functor.contains(FinKernCat(("z",)), law)
        for law in all_laws(SUPPORTS[a], GRID):
            assert functor.preserves_identity(x, law)


def test_laws_on_a_deterministic_sample_at_size_three():
    sample = list(islice(kernels(3, 3), 0, None, 31))
    assert len(sample) == 7
    for first, second, third in product(sample, repeat=3):
        assert comp_assoc_holds(third, second, first)
    for kernel in sample:
        assert comp_identity_left_holds(kernel) and comp_identity_right_holds(kernel)
        for prior in all_laws(SUPPORTS[3], GRID):
            assert bayes_consistent(prior, kernel)
    for earlier, later in product(sample, repeat=2):
        for prior in islice(all_laws(SUPPORTS[3], GRID), 0, None, 2):
            assert predictive_comp_holds(prior, later, earlier)
    assert category_laws_hold(*sample[:3])


def test_pushforward_composes_for_every_law_on_two_points():
    for prior in all_laws(SUPPORTS[2], GRID):
        assert map_comp_holds(
            prior, lambda _x: "m", ("m", "n"), lambda m: 0 if m == "m" else 1, (0, 1)
        )


def test_category_helpers():
    x = FinKernCat(("a", "b"))
    assert category_identity(x) == identity(("a", "b"))
    f = FiniteKernel.from_tensor(("a", "b"), ("c",), ((1.0,), (1.0,)))
    g = FiniteKernel.from_tensor(("c",), ("d", "e"), ((0.5, 0.5),))
    assert category_comp(f, g) == comp(g, f) and category_comp(f, g).source == ("a", "b")
    with pytest.raises(MarkovError):
        FinKernCat(())


@settings(max_examples=60, deadline=None)
@given(
    weights=st.lists(st.lists(st.integers(0, 6), min_size=2, max_size=2), min_size=6, max_size=6),
    prior=st.lists(st.integers(1, 6), min_size=2, max_size=2),
)
def test_random_rational_chains_satisfy_the_laws(weights, prior):
    rows = [[w if sum(r) else 1 for w in r] for r in weights]
    chain = [
        FiniteKernel.from_tensor(("x0", "x1"), ("x0", "x1"), rows[i : i + 2], normalize=True)
        for i in (0, 2, 4)
    ]
    law = FiniteLaw.from_tensor(("x0", "x1"), prior, normalize=True)
    assert comp_assoc_holds(*reversed(chain))
    assert predictive_comp_holds(law, chain[1], chain[0])
    assert bayes_consistent(law, chain[2])


# --- information quantities ----------------------------------------------------------------


def test_information_quantities_follow_the_totalized_lean_conventions():
    true, false = (
        FiniteLaw.point_mass((True, False), True),
        FiniteLaw.point_mass((True, False), False),
    )
    # The boundary witnesses stated in finite_information.lean.
    assert cross_entropy(true, false) == 0.0 and finite_kl(true, false) == 1.0
    assert entropy(true) == 0.0
    fair = FiniteLaw.uniform((True, False))
    assert entropy(fair) == pytest.approx(math.log(2)) and finite_kl(fair, fair) == 0.0
    assert cross_entropy(fair, fair) == pytest.approx(math.log(2))
    skew = FiniteLaw(("a", "b"), {"a": F(1, 4), "b": F(3, 4)})
    uniform = FiniteLaw.uniform(("a", "b"))
    assert finite_kl(skew, uniform) == pytest.approx(
        0.25 * math.log(0.5) + 0.75 * math.log(1.5), abs=1e-15
    )
    assert (
        kl_fun(F(0)) == 1.0
        and kl_fun(F(1)) == 0.0
        and kl_fun(F(2)) == pytest.approx(2 * math.log(2) - 1)
    )
    with pytest.raises(MarkovError, match="different supports"):
        finite_kl(skew, FiniteLaw.uniform(("a", "c")))


@pytest.mark.parametrize("exponent", [307, 400])
def test_finite_kl_handles_a_rare_reference_atom_without_overflow(exponent):
    support = ("rare", "common")
    rare = F(1, 10**exponent)
    p = FiniteLaw.point_mass(support, "rare")
    q = FiniteLaw.from_tensor(support, (rare, 1 - rare))

    assert finite_kl(p, q) == pytest.approx(exponent * math.log(10), rel=1e-14)


def test_finite_kl_retains_representable_mass_below_float_reference_range():
    support = ("rare", "common")
    rare_p, rare_q = F(1, 10**320), F(1, 10**400)
    p = FiniteLaw.from_tensor(support, (rare_p, 1 - rare_p))
    q = FiniteLaw.from_tensor(support, (rare_q, 1 - rare_q))
    # The common-atom term is second order in rare_p. It and rare_q are
    # below float precision here, while the rare-atom term is representable.
    expected = float(rare_p * F(80 * math.log(10) - 1))

    assert finite_kl(p, q) == pytest.approx(expected, abs=math.ulp(expected))


@pytest.mark.parametrize("exponent", [4, 10, 100])
def test_finite_kl_retains_the_divergence_for_nearly_equal_laws(exponent):
    support = ("a", "b")
    delta = F(1, 10**exponent)
    p = FiniteLaw.from_tensor(support, ((1 + delta) / 2, (1 - delta) / 2))
    q = FiniteLaw.uniform(support)
    # The closed form is even in delta. Higher terms here are within float rounding.
    expected = float(delta**2 / 2 + delta**4 / 12)

    assert finite_kl(p, q) == pytest.approx(expected, rel=1e-14, abs=0.0)


def test_finite_kl_handles_a_likelihood_ratio_below_float_range():
    support = ("rare", "common")
    rare = F(1, 10**400)
    p = FiniteLaw.from_tensor(support, (rare, 1 - rare))
    q = FiniteLaw.uniform(support)

    assert finite_kl(p, q) == pytest.approx(math.log(2), rel=1e-14)


def test_finite_kl_rounds_the_subnormal_sum_instead_of_each_atom():
    support = ("a", "b")
    delta = F(3, 10**162)
    p = FiniteLaw.from_tensor(support, ((1 + delta) / 2, (1 - delta) / 2))
    q = FiniteLaw.uniform(support)
    # Each term is approximately delta**2 / 4 and would round to zero alone.
    assert float(delta**2 / 4) == 0
    assert finite_kl(p, q) == math.ulp(0.0)


def test_mutual_information_and_conditional_entropy():
    prior = FiniteLaw.uniform(("x0", "x1"))
    informative = identity(("x0", "x1"))
    blind = FiniteKernel.from_tensor(("x0", "x1"), ("y0", "y1"), ((0.5, 0.5), (0.5, 0.5)))
    assert mutual_information(joint(prior, informative)) == pytest.approx(math.log(2))
    assert mutual_information(joint(prior, blind)) == 0.0
    assert conditional_entropy(prior, informative) == 0.0
    assert conditional_entropy(prior, blind) == pytest.approx(math.log(2))
    with pytest.raises(MarkovError, match="prior support"):
        conditional_entropy(FiniteLaw.uniform(("a",)), blind)


# --- the generative model ------------------------------------------------------------------


def test_from_tensors_reads_the_gnn_conventions(model):
    assert model.states == ("s0", "s1") and model.outcomes == ("o0", "o1")
    assert model.policies == ("u0", "u1")
    # A[outcome][state]: the kernel row of state s1 is the column (0.2, 0.8).
    assert model.likelihood.mass["s1"] == {"o0": F(1, 5), "o1": F(4, 5)}
    # B[next][previous][action]: policy u0 is the identity, u1 the uniform reset.
    assert model.transition["u0"] == identity(model.states)
    assert model.transition["u1"].rows() == ((F(1, 2), F(1, 2)),) * 2
    assert model.initial_state.mass == {"s0": F(4, 5), "s1": F(1, 5)}
    assert model.preferences.mass == {"o0": F(7, 10), "o1": F(3, 10)}
    with pytest.raises(TypeError):
        model.transition["u0"] = identity(model.states)  # type: ignore[index]


def test_from_tensors_accepts_two_axis_b_labels_and_defaults():
    passive = GenerativeModel.from_tensors(
        A=A,
        B=((1.0, 0.0), (0.0, 1.0)),
        D=D,
        states=("rain", "dry"),
        outcomes=("wet", "dusty"),
        policies=("wait",),
    )
    assert passive.policies == ("wait",) and passive.states == ("rain", "dry")
    assert passive.policy_prior == FiniteLaw.uniform(("wait",))
    assert passive.preferences == FiniteLaw.uniform(("wet", "dusty"))


def test_from_tensors_errors():
    with pytest.raises(MarkovError, match="states by states"):
        GenerativeModel.from_tensors(A=A, B=((1.0,),), D=D)
    with pytest.raises(MarkovError, match="two axes"):
        GenerativeModel.from_tensors(A=(1.0, 0.0), B=B, D=D)
    with pytest.raises(MarkovError, match="two axes"):
        GenerativeModel.from_tensors(A=((),), B=B, D=D)
    with pytest.raises(MarkovError, match="labels"):
        GenerativeModel.from_tensors(A=A, B=B, D=D, states=("only",))
    with pytest.raises(MarkovError, match="not one"):
        GenerativeModel.from_tensors(A=A, B=B, D=(0.8, 0.1))
    with pytest.raises(MarkovError, match="log-preferences"):
        GenerativeModel.from_tensors(A=A, B=B, D=D, C=(0.0,), preferences="log")


def test_log_preferences_become_a_softmax_law():
    log_model = GenerativeModel.from_tensors(A=A, B=B, D=D, C=(0.0, math.log(3)), preferences="log")
    law = log_model.preferences
    assert sum(law.mass.values()) == 1
    assert float(law.mass["o1"] / law.mass["o0"]) == pytest.approx(3.0, abs=1e-12)


def test_model_validation_rejects_inconsistent_supports(model):
    other = FiniteLaw.uniform(("s0", "s1", "s2"))
    with pytest.raises(MarkovError, match="same policies"):
        GenerativeModel(
            model.initial_state,
            {"u0": model.transition["u0"]},
            model.likelihood,
            model.preferences,
            model.policy_prior,
        )
    with pytest.raises(MarkovError, match="not a kernel on the states"):
        GenerativeModel(
            other, model.transition, model.likelihood, model.preferences, model.policy_prior
        )
    with pytest.raises(MarkovError, match="likelihood source"):
        GenerativeModel(
            model.initial_state,
            model.transition,
            identity(("q0", "q1")),
            model.preferences,
            model.policy_prior,
        )
    with pytest.raises(MarkovError, match="preference support"):
        GenerativeModel(
            model.initial_state,
            model.transition,
            model.likelihood,
            FiniteLaw.uniform(("x", "y")),
            model.policy_prior,
        )


def test_predictions_are_exact(model):
    assert predicted_state(model, "u0") == model.initial_state
    assert predicted_state(model, "u1") == FiniteLaw.uniform(model.states)
    assert predicted_outcome(model, "u0").mass == {"o0": F(76, 100), "o1": F(24, 100)}
    assert predicted_outcome(model, "u1").mass == {"o0": F(55, 100), "o1": F(45, 100)}
    law = predicted_joint(model, "u0")
    assert law.snd_marginal() == predicted_outcome(model, "u0")
    assert law.fst_marginal() == predicted_state(model, "u0")
    assert posterior_state(model, "u0", "o0").mass == {"s0": F(72, 76), "s1": F(4, 76)}
    assert full_support(model)


def test_rollout_composes_in_chronological_order(model):
    plan = ["u1", "u0", "u1"]
    sequential = model.initial_state
    for policy in plan:
        sequential = model.transition[policy].predictive(sequential)
    assert planned_state(model, plan) == sequential
    assert planned_state(model, []) == model.initial_state
    # rolloutKernel_append: rollout (head ++ tail) = comp (rollout tail) (rollout head)
    head, tail = ["u0", "u1"], ["u1", "u0"]
    assert rollout_kernel(model, head + tail) == comp(
        rollout_kernel(model, tail), rollout_kernel(model, head)
    )
    assert planned_outcome(model, ["u1"]) == predicted_outcome(model, "u1")


def test_variational_free_energy_bounds_surprisal_with_equality_at_the_posterior(model):
    for policy, outcome in product(model.policies, model.outcomes):
        surprisal = outcome_surprisal(model, policy, outcome)
        assert surprisal == pytest.approx(
            -math.log(float(predicted_outcome(model, policy).mass[outcome]))
        )
        exact = posterior_state(model, policy, outcome)
        assert variational_free_energy(model, policy, outcome, exact) == surprisal
        for recognition in all_laws(model.states, [F(k, 4) for k in range(5)]):
            value = variational_free_energy(model, policy, outcome, recognition)
            assert value >= surprisal
            assert (value == surprisal) == (recognition == exact)


def test_variational_free_energy_requires_positive_evidence():
    certain = GenerativeModel.from_tensors(
        A=((1.0, 1.0), (0.0, 0.0)), B=((1.0, 0.0), (0.0, 1.0)), D=D
    )
    with pytest.raises(MarkovError, match="zero"):
        variational_free_energy(certain, "u0", "o1", certain.initial_state)
    assert outcome_surprisal(certain, "u0", "o1") == 0.0  # log 0 = 0, Lean's totalization


def test_expected_free_energy_is_pragmatic_cost_minus_epistemic_value(model):
    for policy in model.policies:
        assert expected_free_energy(model, policy) == pragmatic_cost(
            model, policy
        ) - epistemic_value(model, policy)
        assert epistemic_value(model, policy) >= 0.0


def test_risk_plus_ambiguity_on_full_support_models(model):
    models = [
        model,
        GenerativeModel.from_tensors(
            A=((0.6, 0.3, 0.1), (0.3, 0.4, 0.2), (0.1, 0.3, 0.7)),
            B=(
                ((0.5, 0.25), (0.25, 0.5), (0.25, 0.25)),
                ((0.25, 0.5), (0.5, 0.25), (0.25, 0.25)),
                ((0.25, 0.25), (0.25, 0.25), (0.5, 0.5)),
            ),
            D=(0.2, 0.3, 0.5),
            C=(0.5, 0.25, 0.25),
            E=(0.5, 0.5),
        ),
    ]
    for each in models:
        assert full_support(each)
        for policy in each.policies:
            assert abs(efe_decomposition_residual(each, policy)) < 1e-12
            assert risk(each, policy) >= 0.0 and ambiguity(each, policy) >= 0.0
            assert expected_free_energy(each, policy) == pytest.approx(
                risk(each, policy) + ambiguity(each, policy), abs=1e-12
            )
    assert risk(model, "u0") == pytest.approx(
        0.76 * math.log(0.76 / 0.7) + 0.24 * math.log(0.24 / 0.3), abs=1e-12
    )


def test_a_zero_preference_leaves_full_support_and_the_identity_is_not_claimed():
    boundary = GenerativeModel.from_tensors(
        A=((1.0, 0.0), (0.0, 1.0)),
        B=((1.0, 0.0), (0.0, 1.0)),
        D=(0.5, 0.5),
        C=(1.0, 0.0),
    )
    assert not full_support(boundary)
    # Under the totalized convention the quantities are finite and the residual is not
    # asserted to vanish: Lean states the identity only under FullSupport.
    assert math.isfinite(efe_decomposition_residual(boundary, "u0"))


# --- agreement with the evaluation reduct --------------------------------------------------


def test_evaluation_reduct_equals_the_predictive_law_on_hand_tensors():
    coin = {"A": ((1.0, 0.5), (0.0, 0.5)), "D": (0.5, 0.5)}
    law = evaluation_reduct_law(coin)
    assert law.mass == {"o0": F(3, 4), "o1": F(1, 4)} and evaluation_agrees(coin)


@pytest.mark.parametrize(
    "name", ["markov_chain", "hmm_baseline", "simple_mdp", "static_perception"]
)
def test_evaluation_agrees_on_repository_models(name):
    tensors = gnn_io.load(name).tensors
    assert evaluation_agrees(tensors)
    states = default_labels("s", len(tensors["D"]))
    outcomes = default_labels("o", len(tensors["A"]))
    prior = FiniteLaw.from_tensor(states, tensors["D"])
    kernel = FiniteKernel.from_column_tensor(states, outcomes, tensors["A"])
    assert evaluation_reduct_law(tensors) == predictive(prior, kernel)


# --- agreement with the posterior relation -------------------------------------------------


def test_posterior_agrees_with_posterior_div_on_hand_tensors():
    coin = {"A": ((1.0, 0.5), (0.0, 0.5)), "D": (0.5, 0.5)}
    assert posterior_agrees(coin, 0)


@pytest.mark.parametrize(
    "name", ["markov_chain", "hmm_baseline", "simple_mdp", "static_perception"]
)
def test_posterior_agrees_on_repository_models(name):
    tensors = gnn_io.load(name).tensors
    for outcome in range(len(tensors["A"])):
        assert posterior_agrees(tensors, outcome)


def test_the_pomdp_exemplar_is_refused_because_d_is_not_normalized():
    tensors = gnn_io.load("actinf_pomdp_agent").tensors
    assert tensors["D"] == (0.33333, 0.33333, 0.33333)
    with pytest.raises(MarkovError, match="99999/100000"):
        evaluation_agrees(tensors)
    with pytest.raises(MarkovError):
        evaluation_reduct_law(tensors)
    with pytest.raises(MarkovError, match="not one"):
        GenerativeModel.from_tensors(A=tensors["A"], B=tensors["B"], D=tensors["D"])


def test_the_pomdp_exemplar_reads_once_normalized_and_action_first():
    model = gnn_io.action_outer(gnn_io.load("actinf_pomdp_agent"))
    tensors = model.tensors
    read = GenerativeModel.from_tensors(
        A=tensors["A"],
        B=tensors["B"],
        D=tensors["D"],
        C=tensors["C"],
        E=tensors["E"],
        preferences="log",
        normalize=True,
    )
    assert read.policy_prior == FiniteLaw.uniform(read.policies)
    assert read.preferences.mass["o2"] > read.preferences.mass["o0"]
    assert full_support(read)
    for policy in read.policies:
        assert abs(efe_decomposition_residual(read, policy)) < 1e-12


# --- regressions found in adversarial review -----------------------------------------------


def test_string_labels_are_not_read_as_pairs():
    # "s0".."s3" index as ("s", "0") .. ("s", "3"), a full 1 by 4 grid of characters.
    law = FiniteLaw.uniform(default_labels("s", 4))
    with pytest.raises(MarkovError, match="pairs"):
        law.fst_marginal()
    with pytest.raises(MarkovError, match="pairs"):
        law.snd_marginal()
    with pytest.raises(MarkovError, match="pairs"):
        mutual_information(law)
    triples = FiniteLaw.uniform(((0, 0, 0), (0, 0, 1)))
    with pytest.raises(MarkovError, match="pairs"):
        triples.fst_marginal()


def test_module_docstring_records_the_pinned_fep_formal_version():
    assert f"``fep_formal`` {load_crosswalk().version}" in (markov.__doc__ or "")


def test_ragged_transition_tensors_are_refused_with_markov_error():
    ragged_inner = [[[1.0, 1.0, 7.0], [0.0, 0.0]], [[0.0, 0.0], [1.0, 1.0]]]
    ragged_outer = [[[1.0, 1.0], [0.0, 0.0]], [[0.0, 0.0]]]
    mixed = [[[1.0, 1.0], 0.0], [[0.0, 0.0], [1.0, 1.0]]]
    for bad in (ragged_inner, ragged_outer, mixed):
        with pytest.raises(MarkovError):
            GenerativeModel.from_tensors(A=((1.0, 0.0), (0.0, 1.0)), B=bad, D=(0.5, 0.5))


def test_b_is_read_next_previous_action_with_an_asymmetric_transition():
    # Three actions over two states, so the action axis cannot be mistaken for a state axis.
    # Action 0: from s0 go to (1/4, 3/4); from s1 go to (1/2, 1/2). Action 1 swaps states.
    # Action 2 sends everything to s1. B[next][previous][action].
    b = (
        ((0.25, 0.0, 0.0), (0.5, 1.0, 0.0)),
        ((0.75, 1.0, 1.0), (0.5, 0.0, 1.0)),
    )
    read = GenerativeModel.from_tensors(A=A, B=b, D=D)
    assert read.transition["u0"].mass["s0"] == {"s0": F(1, 4), "s1": F(3, 4)}
    assert read.transition["u0"].mass["s1"] == {"s0": F(1, 2), "s1": F(1, 2)}
    assert read.transition["u1"].rows() == ((F(0), F(1)), (F(1), F(0)))
    assert read.transition["u2"].rows() == ((F(0), F(1)), (F(0), F(1)))
    # Each row below sums to one over the previous-state axis, the transposed convention;
    # the columns over the next state do not, so the reader refuses it.
    with pytest.raises(MarkovError, match="not one"):
        GenerativeModel.from_tensors(A=A, B=((0.9, 0.1), (0.9, 0.1)), D=D)
    GenerativeModel.from_tensors(A=A, B=((0.9, 0.9), (0.1, 0.1)), D=D)


def test_quantities_match_an_independent_numpy_reference_on_asymmetric_random_models():
    rng = np.random.default_rng(20261124)

    def column_law(shape, axis):
        raw = rng.integers(1, 9, size=shape).astype(float)
        return raw / raw.sum(axis=axis, keepdims=True)

    for _ in range(25):
        n_s, n_o, n_u = (int(v) for v in rng.integers(2, 5, size=3))
        a, b = column_law((n_o, n_s), 0), column_law((n_s, n_s, n_u), 0)
        d, c = column_law((n_s,), 0), column_law((n_o,), 0)
        read = GenerativeModel.from_tensors(
            A=a.tolist(), B=b.tolist(), D=d.tolist(), C=c.tolist(), normalize=True
        )
        a_exact = np.array(
            [
                [float(read.likelihood.mass[f"s{s}"][f"o{o}"]) for s in range(n_s)]
                for o in range(n_o)
            ]
        )
        assert np.allclose(a_exact, a)
        for k in range(n_u):
            q = b[:, :, k] @ d
            p_o = a @ q
            joint_law = a * q[None, :]
            policy = f"u{k}"
            assert float(predicted_state(read, policy).mass["s0"]) == pytest.approx(q[0])
            assert float(predicted_outcome(read, policy).mass["o0"]) == pytest.approx(p_o[0])
            expected_risk = np.sum(p_o * np.log(p_o / c))
            expected_ambiguity = sum(q[s] * -np.sum(a[:, s] * np.log(a[:, s])) for s in range(n_s))
            info = np.sum(joint_law * np.log(joint_law / (p_o[:, None] * q[None, :])))
            assert risk(read, policy) == pytest.approx(expected_risk, abs=1e-12)
            assert ambiguity(read, policy) == pytest.approx(expected_ambiguity, abs=1e-12)
            assert epistemic_value(read, policy) == pytest.approx(info, abs=1e-12)
            assert expected_free_energy(read, policy) == pytest.approx(
                -np.sum(p_o * np.log(c)) - info, abs=1e-12
            )
