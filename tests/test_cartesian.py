"""The finite-limit part of the syntactic category of a schema theory."""

import pytest

from categorical_gnn import cartesian
from categorical_gnn.cartesian import Cartesian, CartesianError, Morphism, Obj
from categorical_gnn.category import Arrow, Path, Presentation
from categorical_gnn.logic import And, App, Eq, Var
from categorical_gnn.schema import schema_theory
from categorical_gnn.structures import enumerate_models

INVOLUTION = Presentation(
    "Involution", ("X",), (Arrow("t", "X", "X"),), ((Path("X", ("t", "t")), Path("X")),)
)
SQUARE = Presentation(
    "Square",
    ("A", "B", "C", "D"),
    (Arrow("f", "A", "B"), Arrow("g", "B", "D"), Arrow("h", "A", "C"), Arrow("k", "C", "D")),
    ((Path("A", ("f", "g")), Path("A", ("h", "k"))),),
)
T = Path("X", ("t",))
ID = Path("X")


def involution():
    cart = Cartesian(INVOLUTION)
    plain = cart.obj(("X",))
    fixed = cart.obj(("X",), [((0, T), (0, ID))])
    return cart, plain, fixed


def test_the_presented_model_is_the_terms_up_to_the_equations():
    cart, plain, fixed = involution()
    # One variable: the terms x and t(x). With t(x) = x they are one element.
    assert cart.model(plain).elements == {"X": ((0, ID), (0, T))}
    assert cart.model(fixed).elements == {"X": ((0, ID),)}
    assert cart.model(fixed).root[(0, T)] == (0, ID)
    # Two variables related by y = t(x): x, t(x) = y, and t(y) = t(t(x)) = x.
    graph = cart.obj(("X", "X"), [((0, T), (1, ID))])
    assert cart.model(graph).elements == {"X": ((0, ID), (0, T))}
    assert cart.model(graph).root[(1, T)] == (0, ID)
    # The congruence is closed under arrows: in the square, b = f(a) forces g(b) = k(h(a)).
    square = Cartesian(SQUARE)
    tied = square.obj(("A", "B"), [((1, Path("B")), (0, Path("A", ("f",))))])
    model = square.model(tied)
    corner = square.term(tied.context, 0, Path("A", ("h", "k")))
    assert model.root[(1, Path("B", ("g",)))] == model.root[corner]
    assert [len(model.elements[s]) for s in "ABCD"] == [1, 1, 1, 1]
    for obj in (plain, fixed, graph):
        assert cart.structure(obj).is_model(schema_theory(INVOLUTION))
    assert square.structure(tied).is_model(schema_theory(SQUARE))


def test_morphisms_go_from_the_object_with_more_equations():
    cart, plain, fixed = involution()
    # A map into the fixed points needs a term u with t(u) = u; over the plain object
    # neither x nor t(x) is one. Out of the fixed points there is the one element.
    assert cart.homs(plain, fixed) == ()
    assert [m.terms for m in cart.homs(fixed, plain)] == [((0, ID),)]
    assert [m.terms for m in cart.homs(plain, plain)] == [((0, ID),), ((0, T),)]
    assert len(cart.homs(fixed, fixed)) == 1
    twice = cart.compose(cart.homs(plain, plain)[1], cart.homs(plain, plain)[1])
    assert twice == cart.identity(plain)
    # Terms that are equal in the source's model give the same morphism.
    assert cart.morphism(fixed, plain, [(0, T)]) == cart.morphism(fixed, plain, [(0, ID)])


def test_products_and_equalizers_are_built_from_contexts_and_equations():
    cart, plain, fixed = involution()
    both, first, second = cart.product(plain, plain)
    assert both == Obj(("X", "X")) and first.terms == ((0, ID),) and second.terms == ((1, ID),)
    assert len(cart.homs(both, plain)) == 4
    # The equations of the second factor move with its variables.
    mixed, _, into_fixed = cart.product(plain, fixed)
    assert mixed.equations == (((1, T), (1, ID)),)
    assert into_fixed.terms == ((1, ID),)
    # The equalizer of the identity and t is the object of fixed points.
    identity, flip = cart.homs(plain, plain)
    equal, inclusion = cart.equalizer(identity, flip)
    # It is the object of fixed points with its equation written the other way round, so
    # the two are different values with the same presented model and a map each way.
    assert equal == Obj(("X",), (((0, ID), (0, T)),)) and inclusion.terms == ((0, ID),)
    assert cart.model(equal).elements == cart.model(fixed).elements
    assert len(cart.homs(equal, fixed)) == len(cart.homs(fixed, equal)) == 1
    # Equal morphisms have the source itself as equalizer.
    assert cart.equalizer(flip, flip)[0] == plain
    assert cart.terminal() == Obj(()) and len(cart.homs(both, cart.terminal())) == 1
    # In the square, the pullback object receives exactly the pair (f, h) from A.
    square = Cartesian(SQUARE)
    pullback = square.obj(("B", "C"), [((0, Path("B", ("g",))), (1, Path("C", ("k",))))])
    (cone,) = square.homs(square.obj(("A",)), pullback)
    assert cone.terms == ((0, Path("A", ("f",))), (0, Path("A", ("h",))))
    assert square.homs(square.obj(("D",)), pullback) == ()


def test_the_checks_pass_on_the_example_families():
    for presentation, family, models in cartesian.examples():
        result = cartesian.check(presentation, family, models)
        assert result["passed"], presentation.name
        assert result["objects"] == 5 and result["models"] == len(models)
        assert result["product_cases"] == 125
    # Repeated objects are counted once.
    presentation, family, models = cartesian.examples()[0]
    assert cartesian.check(presentation, family + family[:2], models[:1])["objects"] == 5


def test_a_morphism_is_a_formula_and_the_formula_is_functional_in_models():
    cart, plain, fixed = involution()
    x, y = Var("x0", "X"), Var("y0", "X")
    (out,) = cart.homs(fixed, plain)
    xs, ys, theta = cart.formula(out)
    assert (xs, ys) == ((x,), (y,))
    assert theta == And((Eq(App("t", (x,)), x), Eq(y, x)))
    flip = cart.homs(plain, plain)[1]
    assert cart.formula(flip)[2] == And((Eq(y, App("t", (x,))),))
    assert [s.name for s in cart.functional_sequents(flip)] == [
        "functional:total",
        "functional:lands",
        "functional:single",
    ]
    models = list(enumerate_models(schema_theory(INVOLUTION), {"X": (0, 1, 2)}))
    for model in models:
        for morphism in (out, flip, *cart.homs(cart.obj(("X", "X")), plain)):
            assert all(model.satisfies(s) for s in cart.functional_sequents(morphism))
    # Terms that do not satisfy the target's equations are not a morphism: written out
    # anyway, the formula does not land in the target where t moves a point.
    wrong = Morphism(plain, fixed, ((0, ID),))
    lands = cart.functional_sequents(wrong)[1]
    moving = [m for m in models if any(m.apply("t", (p,)) != p for p in (0, 1, 2))]
    assert moving and all(not m.satisfies(lands) for m in moving)
    still = [m for m in models if m not in moving]
    assert len(still) == 1 and still[0].satisfies(lands)


def test_objects_and_morphisms_denote_sets_and_functions_in_a_model():
    cart, plain, fixed = involution()
    models = list(enumerate_models(schema_theory(INVOLUTION), {"X": (0, 1, 2)}))
    swap = next(m for m in models if m.apply("t", (0,)) != 0 or m.apply("t", (1,)) != 1)
    points = [p for p in (0, 1, 2) if swap.apply("t", (p,)) == p]
    assert cart.interpret(fixed, swap) == tuple((p,) for p in points) and len(points) == 1
    assert len(cart.interpret(cart.obj(("X", "X")), swap)) == 9
    graph = cart.obj(("X", "X"), [((0, T), (1, ID))])
    assert cart.interpret(graph, swap) == tuple((p, swap.apply("t", (p,))) for p in (0, 1, 2))
    flip = cart.homs(plain, plain)[1]
    assert cart.interpret_morphism(flip, swap) == {
        (p,): (swap.apply("t", (p,)),) for p in (0, 1, 2)
    }
    assert cart.interpret(cart.terminal(), swap) == ((),)


def test_what_is_not_well_formed_is_refused():
    cart, plain, fixed = involution()
    with pytest.raises(CartesianError, match="no variable 1"):
        cart.term(("X",), 1)
    with pytest.raises(CartesianError, match="is not a sort of Involution"):
        cart.obj(("Y",))
    with pytest.raises(CartesianError, match="one term for each variable"):
        cart.morphism(plain, plain, [])
    with pytest.raises(CartesianError, match="do not satisfy an equation of the target"):
        cart.morphism(plain, fixed, [(0, ID)])
    with pytest.raises(CartesianError, match="do not compose"):
        cart.compose(cart.identity(plain), cart.identity(fixed))
    with pytest.raises(CartesianError, match="not parallel"):
        cart.equalizer(cart.identity(plain), cart.identity(fixed))
    square = Cartesian(SQUARE)
    with pytest.raises(CartesianError, match="cannot follow a variable of sort A"):
        square.term(("A",), 0, Path("B", ("g",)))
    with pytest.raises(CartesianError, match="terms of different sorts"):
        square.obj(("A", "B"), [((0, Path("A")), (1, Path("B")))])
    with pytest.raises(CartesianError, match="a term of sort B is given for C"):
        square.morphism(square.obj(("A",)), square.obj(("C",)), [(0, Path("A", ("f",)))])
    with pytest.raises(CartesianError, match="does not start at the sort"):
        square.along(square.obj(("A",)), (0, Path("A")), Path("B", ("g",)))


def test_the_congruence_is_closed_under_arrows_to_a_fixpoint():
    order3 = Presentation(
        "Order3", ("X",), (Arrow("t", "X", "X"),), ((Path("X", ("t", "t", "t")), Path("X")),)
    )
    cart = Cartesian(order3)
    # x = t(t(y)) forces t(x) = y and t(t(x)) = t(y), which takes two rounds of applying t.
    tied = cart.obj(("X", "X"), [((0, ID), (1, Path("X", ("t", "t"))))])
    model = cart.model(tied)
    assert len(model.elements["X"]) == 3
    assert model.root[(1, T)] == (0, Path("X", ("t", "t")))
    assert model.root[(1, ID)] == (0, T)


def test_a_pullback_is_a_product_with_the_equations_that_two_maps_agree():
    square = Cartesian(SQUARE)
    b, c, d = (square.obj((sort,)) for sort in "BCD")
    (g,) = square.homs(b, d)
    (k,) = square.homs(c, d)
    pulled, first, second = square.pullback(g, k)
    assert pulled == Obj(("B", "C"), (((0, Path("B", ("g",))), (1, Path("C", ("k",)))),))
    assert first.terms == ((0, Path("B")),) and second.terms == ((1, Path("C")),)
    assert square.compose(first, g) == square.compose(second, k)
    # The two maps out of A form the one cone over it from A.
    (cone,) = square.homs(square.obj(("A",)), pulled)
    assert square.compose(cone, first).terms == ((0, Path("A", ("f",))),)
    with pytest.raises(CartesianError, match="do not have the same target"):
        square.pullback(g, square.identity(b))
    with pytest.raises(CartesianError, match="does not compose"):
        square.term(("A",), 0, Path("A", ("g",)))
    for presentation, family, models in cartesian.examples():
        result = cartesian.check(presentation, family, models[:1])
        assert result["pullbacks"] and result["pullback_cases"] > 0, presentation.name
    involution, family, models = cartesian.examples()[0]
    assert cartesian.check(involution, family, models[:1])["equalizer_distinct"] == 296 * 5
