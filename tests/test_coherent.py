"""Coherent formulas over a schema theory: normal forms, entailment, functional relations."""

import pytest

from categorical_gnn import cartesian, coherent
from categorical_gnn.cartesian import Cartesian, Obj
from categorical_gnn.category import Arrow, Path, Presentation
from categorical_gnn.coherent import CoherentError
from categorical_gnn.logic import BOTTOM, TOP, And, App, Eq, Exists, Or, Pred, Sequent, Var
from categorical_gnn.schema import schema_theory
from categorical_gnn.structures import enumerate_models

INVOLUTION = Presentation(
    "Involution", ("X",), (Arrow("t", "X", "X"),), ((Path("X", ("t", "t")), Path("X")),)
)
ORDER3 = Presentation(
    "Order3", ("X",), (Arrow("t", "X", "X"),), ((Path("X", ("t", "t", "t")), Path("X")),)
)
SQUARE = Presentation(
    "Square",
    ("A", "B", "C", "D"),
    (Arrow("f", "A", "B"), Arrow("g", "B", "D"), Arrow("h", "A", "C"), Arrow("k", "C", "D")),
    ((Path("A", ("f", "g")), Path("A", ("h", "k"))),),
)
T = Path("X", ("t",))
ID = Path("X")
X, Y, Z = Var("x", "X"), Var("y", "X"), Var("z", "X")


def t(term):
    return App("t", (term,))


def involution():
    cart = Cartesian(INVOLUTION)
    return cart, cart.obj(("X",)), cart.obj(("X",), [((0, T), (0, ID))])


def confirmed(cart, context, premise, conclusion):
    """A countermodel that the ordinary sequent checker confirms."""
    found = coherent.countermodel(cart, context, premise, conclusion)
    assert found is not None
    model, point = found
    assert model.satisfies_formula(premise, point)
    assert not model.satisfies_formula(conclusion, point)
    assert model.counterexample(Sequent(tuple(context), premise, conclusion)) is not None
    assert model.is_model(schema_theory(cart.presentation))


def test_normal_forms_are_lists_of_existential_conjunctive_objects():
    cart, plain, _ = involution()
    # Truth: one disjunct, no extra variables, no equations. Falsity: no disjunct.
    assert coherent.normal_form(cart, (X,), TOP) == [plain]
    assert coherent.normal_form(cart, (X,), BOTTOM) == []
    assert coherent.normal_form(cart, (X,), And(())) == [plain]
    assert coherent.normal_form(cart, (X,), Or(())) == []
    # exists y. t(y) = x gives one disjunct over (x, y) with the one equation t(y) = x.
    (one,) = coherent.normal_form(cart, (X,), Exists(Y, Eq(t(Y), X)))
    assert one == Obj(("X", "X"), (((1, T), (0, ID)),))
    # Two disjuncts: x = y, and t(x) = y.
    two = coherent.normal_form(cart, (X, Y), Or((Eq(X, Y), Eq(t(X), Y))))
    assert [d.equations for d in two] == [(((0, ID), (1, ID)),), (((0, T), (1, ID)),)]
    # (a or b) and (c or d): conjunction distributes, 2 * 2 = 4 disjuncts.
    a, b = Eq(X, Y), Eq(t(X), Y)
    four = coherent.normal_form(cart, (X, Y), And((Or((a, b)), Or((b, a)))))
    assert len(four) == 4 and all(len(d.equations) == 2 for d in four)
    # An existential over a disjunction keeps its variable in each disjunct.
    both = coherent.normal_form(cart, (X,), Exists(Y, Or((Eq(X, Y), Eq(t(X), Y)))))
    assert len(both) == 2 and all(d.context == ("X", "X") for d in both)
    # Quantified variables are renamed apart: two quantifiers give two extra variables,
    # and an inner quantifier reusing the name of a context variable shadows it.
    pair = coherent.normal_form(cart, (X,), And((Exists(Y, Eq(Y, X)), Exists(Y, Eq(t(Y), X)))))
    assert pair == [Obj(("X", "X", "X"), (((1, ID), (0, ID)), ((2, T), (0, ID))))]
    (shadow,) = coherent.normal_form(cart, (X,), Exists(X, Eq(t(X), X)))
    assert shadow == Obj(("X", "X"), (((1, T), (1, ID)),))
    # Disjuncts are not deduplicated.
    assert len(coherent.normal_form(cart, (X,), Or((TOP, TOP)))) == 2


def test_hand_derived_entailments_on_the_involution():
    cart, plain, fixed = involution()
    # Truth entails exists y. t(y) = x: take y = t(x), since t(t(x)) = x.
    assert coherent.entails(cart, (X,), TOP, Exists(Y, Eq(t(Y), X)))
    # Truth does not entail t(x) = x: in the presented model of x, x and t(x) differ.
    assert not coherent.entails(cart, (X,), TOP, Eq(t(X), X))
    # It does entail t(t(x)) = x, which is the equation of the schema.
    assert coherent.entails(cart, (X,), TOP, Eq(t(t(X)), X))
    # Truth does not entail x = y or t(x) = y over (x, y): in the generic model x, t(x),
    # y, t(y) are four distinct classes.
    either = Or((Eq(X, Y), Eq(t(X), Y)))
    assert not coherent.entails(cart, (X, Y), TOP, either)
    # But t(x) = y entails it, and entails y = x only together with the other disjunct.
    assert coherent.entails(cart, (X, Y), Eq(t(X), Y), either)
    assert coherent.entails(cart, (X, Y), either, Or((Eq(t(Y), X), Eq(Y, X))))
    # A false premise entails everything; nothing but a false conclusion follows from truth
    # to falsity.
    assert coherent.entails(cart, (X,), BOTTOM, Eq(t(X), X))
    assert not coherent.entails(cart, (X,), TOP, BOTTOM)
    # The equation of the fixed points entails t(x) = x and x = t(x), and not conversely
    # for a different variable.
    assert coherent.entails(cart, (X,), cart.condition(fixed, (X,)), Eq(X, t(X)))
    assert coherent.equivalent(cart, (X,), Eq(t(X), X), Eq(X, t(X)))
    assert not coherent.equivalent(cart, (X, Y), Eq(t(X), X), Eq(t(Y), Y))
    assert plain.equations == ()


def test_existential_variables_of_the_premise_are_not_ignored():
    cart, _, _ = involution()
    w = Var("w", "X")
    # exists w. t(w) = w and x = w: the quantified variable carries the equations, so
    # x is a fixed point. An entailment that dropped the quantified variable (and with
    # it every equation that mentions it) would leave only truth, which does not entail
    # t(x) = x.
    premise = Exists(w, And((Eq(t(w), w), Eq(X, w))))
    assert coherent.entails(cart, (X,), premise, Eq(t(X), X))
    assert not coherent.entails(cart, (X,), TOP, Eq(t(X), X))
    # The existential of the conclusion is searched too: truth does not entail that some
    # fixed point equals x, though it entails that some y has t(y) = x.
    fixed_x = Exists(w, And((Eq(X, w), Eq(t(w), w))))
    assert not coherent.entails(cart, (X,), TOP, fixed_x)
    assert coherent.entails(cart, (X,), Eq(t(X), X), fixed_x)
    confirmed(cart, (X,), TOP, fixed_x)


def test_disjunctions_of_the_premise_and_conclusion_are_not_ignored():
    cart, _, _ = involution()
    either = Or((Eq(X, Y), Eq(t(X), Y)))
    # Every disjunct of the premise must entail the conclusion. The first disjunct x = y
    # entails y = x, the second t(x) = y does not (y is then t(x), not x), so the
    # disjunction does not. A check of only the first disjunct would answer yes.
    assert coherent.entails(cart, (X, Y), Eq(X, Y), Eq(Y, X))
    assert not coherent.entails(cart, (X, Y), either, Eq(Y, X))
    confirmed(cart, (X, Y), either, Eq(Y, X))
    # A disjunctive conclusion holds when only its second disjunct does: t(x) = y entails
    # x = y or t(x) = y. A check that ignored the second disjunct would answer no.
    assert coherent.entails(cart, (X, Y), Eq(t(X), Y), either)
    # Both disjuncts of the premise entail the disjunctive conclusion.
    assert coherent.entails(cart, (X, Y), either, Or((Eq(Y, X), Eq(t(X), Y))))


def test_countermodels_are_confirmed_by_the_sequent_checker():
    cart, _, _ = involution()
    confirmed(cart, (X,), TOP, Eq(t(X), X))
    confirmed(cart, (X, Y), TOP, Or((Eq(X, Y), Eq(t(X), Y))))
    assert coherent.countermodel(cart, (X,), TOP, Eq(t(t(X)), X)) is None
    # The countermodel is a finite model on which the ordinary checker runs: the four
    # classes x, t(x), y, t(y) and the swaps between them.
    model, point = coherent.countermodel(cart, (X, Y), TOP, Eq(X, Y)) or (None, {})
    assert model is not None and len(model.elements("X")) == 4 and point[X] != point[Y]
    # The square: b = f(a) for some a entails that g(b) = k(c) for some c, namely c = h(a),
    # since g(f(a)) = k(h(a)). The converse fails, with the generic b, c and d unrelated.
    square = Cartesian(SQUARE)
    b = Var("b", "B")
    a, c = Var("a", "A"), Var("c", "C")
    lies = Exists(a, Eq(b, App("f", (a,))))
    reaches = Exists(c, Eq(App("g", (b,)), App("k", (c,))))
    assert coherent.entails(square, (b,), lies, reaches)
    assert not coherent.entails(square, (b,), reaches, lies)
    confirmed(square, (b,), reaches, lies)


def test_images_unions_and_denotations():
    cart, plain, fixed = involution()
    y0 = Var("y0", "X")
    identity, flip = cart.homs(plain, plain)
    (inclusion,) = cart.homs(fixed, plain)
    # The image of the inclusion of the fixed points is the fixed points: t(y) = y.
    ys, formula = coherent.image(cart, inclusion)
    assert ys == (y0,)
    assert coherent.equivalent(cart, ys, formula, Eq(t(y0), y0))
    assert not coherent.equivalent(cart, ys, formula, TOP)
    # The image of t is everything: y = t(x) with x = t(y), and so is the identity's.
    assert coherent.equivalent(cart, ys, coherent.image(cart, flip)[1], TOP)
    assert coherent.equivalent(cart, ys, coherent.image(cart, identity)[1], TOP)
    # In a model with swap and a fixed point the denotation lists every tuple.
    models = list(enumerate_models(schema_theory(INVOLUTION), {"X": (0, 1, 2)}))
    swap = next(m for m in models if m.apply("t", (0,)) != 0)
    fixed_points = coherent.denotation(cart, ys, formula, swap)
    assert fixed_points == {(p,) for p in (0, 1, 2) if swap.apply("t", (p,)) == p}
    assert len(fixed_points) == 1
    assert len(coherent.denotation(cart, (X, Y), TOP, swap)) == 9
    # A union is a disjunction, and its denotation is the union of the denotations.
    moved = Eq(t(y0), y0)
    either = coherent.union([moved, Eq(y0, y0)])
    assert isinstance(either, Or) and either.parts == (moved, Eq(y0, y0))
    assert coherent.denotation(cart, ys, either, swap) == {(0,), (1,), (2,)}
    assert coherent.entails(cart, ys, moved, either)
    # The empty union is falsity.
    assert coherent.denotation(cart, ys, coherent.union([]), swap) == set()
    # An image over the empty context is a sentence: the terminal object receives the
    # source, so the image says the source is nonempty. Truth does not entail it, because
    # the empty structure is a model, and the countermodel is that structure.
    ((), sentence) = coherent.image(cart, cart.homs(plain, cart.terminal())[0])
    assert coherent.entails(cart, (), sentence, TOP)
    assert not coherent.entails(cart, (), TOP, sentence)
    empty, _ = coherent.countermodel(cart, (), TOP, sentence) or (None, {})
    assert empty is not None and empty.elements("X") == ()


def test_relations_between_one_variable_objects():
    cart, plain, fixed = involution()
    x, y = coherent.relation_variables(plain, plain)
    assert (x, y) == (X, Y)
    # y = x or y = t(x) is total (take either), lands in the plain object, and is not
    # single-valued: for a generic x, both x and t(x) are values and they differ.
    both = Or((Eq(y, x), Eq(y, t(x))))
    assert coherent.functional_conditions(cart, plain, plain, both) == (True, True, False)
    assert not coherent.functional(cart, plain, plain, both)
    # y = t(x) is functional, and is the morphism t. The same relation written with an
    # existential variable, exists w. x = t(w) and y = w, is equivalent: w = t(x).
    w = Var("w", "X")
    flip = coherent.term_defined(cart, plain, plain, Eq(y, t(x)))
    assert flip is not None and flip.terms == ((0, T),)
    hidden = Exists(w, And((Eq(x, t(w)), Eq(y, w))))
    assert coherent.functional(cart, plain, plain, hidden)
    assert coherent.term_defined(cart, plain, plain, hidden) == flip
    # A relation that is not functional is not defined by a term.
    assert coherent.term_defined(cart, plain, plain, both) is None
    # Out of the fixed points, y = t(x) and y = x are the same morphism; into the fixed
    # points from the plain object there is no morphism, so no functional relation.
    (inclusion,) = cart.homs(fixed, plain)
    assert coherent.term_defined(cart, fixed, plain, Eq(y, t(x))) == inclusion
    assert coherent.term_defined(cart, fixed, plain, Eq(y, x)) == inclusion
    # The equations of the source are used: on the fixed points y = x is functional to the
    # plain object and to the fixed points, and it lands in the fixed points only because
    # t(x) = x is given.
    assert coherent.functional_conditions(cart, fixed, plain, Eq(y, x)) == (True, True, True)
    assert coherent.functional_conditions(cart, fixed, fixed, Eq(y, x)) == (True, True, True)
    assert coherent.functional_conditions(cart, plain, fixed, Eq(y, x)) == (True, False, True)
    # On the fixed points y = x or y = t(x) is single-valued, because the two agree there.
    assert coherent.functional_conditions(cart, fixed, plain, both) == (True, True, True)
    assert not any(
        coherent.functional(cart, plain, fixed, theta)
        for theta in coherent.candidates(cart, plain, fixed)
    )
    # y = x is not total-and-landing there: x need not be fixed.
    assert coherent.functional_conditions(cart, plain, fixed, Eq(y, x))[1] is False
    with pytest.raises(CoherentError, match="one variable each"):
        coherent.relation_variables(cart.obj(("X", "X")), plain)


def test_the_candidates_are_the_stated_bounded_list():
    cart, plain, _ = involution()
    # Over x, y, t(x), t(y) there are 4 terms of the one sort, so C(4, 2) = 6 equations.
    # Conjunctions of at most two: 1 (truth) + 6 + C(6, 2) = 22. Disjunctions of two
    # distinct equations: C(6, 2) = 15. With one quantified w there are 6 terms and 15
    # equations, 9 of them mention w; pairs with at least one of those: C(15, 2) - C(6, 2)
    # = 90, so 9 + 90 = 99 more.
    assert len(coherent.candidates(cart, plain, plain, extra=False, disjunctions=False)) == 22
    assert len(coherent.candidates(cart, plain, plain, extra=False)) == 22 + 15
    assert len(coherent.candidates(cart, plain, plain)) == 22 + 15 + 99
    found = coherent.candidates(cart, plain, plain)
    assert TOP in found and len(set(found)) == len(found)
    # Particular relations the list is meant to hold: the graphs of the identity and of
    # t, and one with a quantified variable.
    w = Var("w", "X")
    graphs = [f for f in found if isinstance(f, Eq) and {f.left, f.right} == {X, Y}]
    assert len(graphs) == 1
    assert any(isinstance(f, Eq) and {f.left, f.right} == {t(X), Y} for f in found)
    assert any(isinstance(f, Exists) and f.var == w for f in found)
    # Every functional candidate from plain to plain is term-defined, and the morphisms
    # reached are the two there are: the identity and t.
    reached = set()
    for theta in found:
        if coherent.functional(cart, plain, plain, theta):
            morphism = coherent.term_defined(cart, plain, plain, theta)
            assert morphism is not None
            reached.add(morphism)
    assert reached == set(cart.homs(plain, plain)) and len(reached) == 2


def test_renaming_avoids_capture():
    # Replacing y by z in "exists z. y = z" must not capture: the bound z is renamed.
    body = Exists(Z, Eq(Y, Z))
    renamed = coherent.rename(body, {"y": Z})
    assert renamed == Exists(Var("z_0", "X"), Eq(Z, Var("z_0", "X")))
    # A bound variable shadows the mapping, and other connectives are walked.
    shadow = Exists(Y, Eq(Y, X))
    assert coherent.rename(shadow, {"y": Z}) == shadow
    walked = coherent.rename(And((Eq(t(Y), X), Or((Eq(Y, Y),)), TOP)), {"y": Z})
    assert walked == And((Eq(t(Z), X), Or((Eq(Z, Z),)), TOP))
    # The fresh name skips names that are taken.
    taken = Exists(Z, And((Eq(Y, Z), Eq(Var("z_0", "X"), Z))))
    assert coherent.rename(taken, {"y": Z}).var == Var("z_1", "X")  # type: ignore[union-attr]
    # Names bound further in are also taken: the inner quantifier's name is avoided.
    nested = Exists(Z, Exists(Var("z_0", "X"), Eq(Y, Z)))
    assert coherent.rename(nested, {"y": Z}).var == Var("z_1", "X")  # type: ignore[union-attr]


def test_what_is_not_a_coherent_formula_of_the_signature_is_refused():
    cart, _, _ = involution()
    square = Cartesian(SQUARE)
    cases = [
        (cart, (X,), Pred("p", (X,)), "not a coherent formula"),
        (cart, (X,), Eq(Y, X), "y is not in scope"),
        (cart, (X,), Eq(Var("x", "Y"), X), "has sort X in scope, not Y"),
        (cart, (X,), Eq(App("s", (X,)), X), "s is not an operation"),
        (cart, (X,), Eq(App("t", (X, X)), X), "t is unary"),
        (cart, (X,), Eq(App("t", ()), X), "t is unary"),
        (cart, (X, X), TOP, "listed twice"),
        (cart, (Var("q", "Q"),), TOP, "Q is not a sort"),
        (cart, (X,), Exists(Var("q", "Q"), TOP), "Q is not a sort"),
        (square, (Var("a", "A"),), Eq(App("g", (Var("a", "A"),)), Var("a", "A")), "does not apply"),
        (
            square,
            (Var("a", "A"),),
            Eq(App("f", (Var("a", "A"),)), Var("a", "A")),
            "different sorts",
        ),
    ]
    with pytest.raises(CoherentError, match="not a term of the schema signature"):
        coherent.normal_form(cart, (X,), Eq("x", X))  # type: ignore[arg-type]
    with pytest.raises(CoherentError, match="a context is a sequence of variables"):
        coherent.normal_form(cart, ("x",), TOP)  # type: ignore[list-item]
    for scheme, context, formula, message in cases:
        with pytest.raises(CoherentError, match=message):
            coherent.normal_form(scheme, context, formula)
        with pytest.raises(CoherentError, match=message):
            coherent.entails(scheme, context, TOP, formula)
    with pytest.raises(CoherentError, match="not a coherent formula"):
        coherent.normal_form(cart, (X,), "x = x")  # type: ignore[arg-type]
    with pytest.raises(CoherentError, match="not in scope"):
        coherent.denotation(cart, (X,), Eq(Y, Y), cart.structure(cart.obj(("X",))))


def test_the_check_passes_on_each_example_with_positive_counts():
    for presentation, family, models in cartesian.examples():
        result = coherent.check(presentation, family, models)
        assert result["passed"], presentation.name
        for key in (
            "objects",
            "morphisms",
            "pool_formulas",
            "pairs",
            "entailed",
            "refuted",
            "union_cases",
            "image_cases",
            "candidates",
            "functional",
            "matched",
        ):
            assert result[key] > 0, (presentation.name, key)
        assert result["pairs"] == result["entailed"] + result["refuted"]
        assert result["matched"] == result["functional"] <= result["candidates"]
        assert result["models"] > len(models)  # the empty and one-point models are added
        assert result["term_morphisms"] > 0
        assert all(result[k] is True for k in ("sound", "countermodels", "images", "terms"))
    # Repeated objects are counted once. With no listed models the two small ones remain.
    presentation, family, models = cartesian.examples()[0]
    again = coherent.check(presentation, family + family[:2], models[:1])
    assert again["objects"] == 5 and again["passed"]
    none = coherent.check(presentation, family, [])
    assert none["passed"] and none["models"] == 2 and none["image_cases"] == 2 * 49


def test_sentences_about_existence_fail_in_the_empty_model():
    cart, _, _ = involution()
    # Over the empty context, truth does not entail that a point exists: the structure
    # with no points is a model. The check includes that model, so a wrong yes is caught.
    exists = Exists(X, TOP)
    assert not coherent.entails(cart, (), TOP, exists)
    witness = coherent.countermodel(cart, (), TOP, exists)
    assert witness is not None
    model, point = witness
    assert model.elements("X") == () and point == {}
    assert model.is_model(schema_theory(INVOLUTION))
    assert coherent.entails(cart, (X,), TOP, Exists(Y, Eq(Y, X)))
    presentation, family, models = cartesian.examples()[0]
    result = coherent.check(presentation, family, models)
    assert result["pool_dropped"] == 16 and result["models"] == len(models) + 2
    # The square has four sorts, so there are more small models than the empty one and
    # the one with a point in every sort.
    square, family, models = cartesian.examples()[2]
    mixed = coherent.check(square, family, models)
    assert mixed["passed"] and mixed["models"] > len(models) + 2
