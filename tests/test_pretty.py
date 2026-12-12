"""Rendering of terms, formulae, sequents, signatures and theories, in text and LaTeX."""

import re
from collections import Counter

import pytest

from categorical_gnn import gnn_io
from categorical_gnn.arithmetic import decimal_rationals, modular
from categorical_gnn.generative import GenerativeTheories, shape_of
from categorical_gnn.logic import (
    BOTTOM,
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
)
from categorical_gnn.pretty import (
    UNNAMED,
    FamilyListing,
    constant_collisions,
    formula_latex,
    formula_text,
    is_truncation_note,
    sequent_family,
    sequent_latex,
    sequent_text,
    signature_latex,
    signature_text,
    term_latex,
    term_text,
    theory_listing,
    theory_markdown,
)


def c(name: str) -> App:
    return App(name)


def add(left, right) -> App:
    return App("add", (left, right))


def mul(left, right) -> App:
    return App("mul", (left, right))


S0, S1, S2 = c("S:s0"), c("S:s1"), c("S:s2")
O0 = c("O:o0")
X = Var("x", "S")
HALF, MINUS_HALF = c("R:Fraction(1, 2)"), c("R:Fraction(-1, 2)")


def assert_valid_latex(text: str) -> None:
    """Structural checks for math mode: balanced braces, no bare special characters."""
    depth = 0
    previous = ""
    for position, char in enumerate(text):
        escaped = previous == "\\" and not text[: position - 1].endswith("\\")
        if char == "{" and not escaped:
            depth += 1
        elif char == "}" and not escaped:
            depth -= 1
            assert depth >= 0, f"unbalanced braces in {text!r}"
        elif char in "%#&$" and not escaped:
            raise AssertionError(f"unescaped {char!r} in {text!r}")
        elif char == "_" and not escaped:
            assert text[position + 1 : position + 2] == "{", f"bare underscore in {text!r}"
        elif char == "^" and not escaped:
            assert text[position + 1 : position + 2] == "{", f"bare caret in {text!r}"
        previous = char
    assert depth == 0, f"unbalanced braces in {text!r}"


TERM_CASES = [
    # variables and constants
    (X, "x", "x"),
    (Var("i0", "O"), "i₀", "i_{0}"),
    (Var("count", "O"), "count", r"\mathrm{count}"),
    (S0, "s₀", "s_{0}"),
    (c("O:o12"), "o₁₂", "o_{12}"),
    (c("R:0.9"), "0.9", "0.9"),
    (c("R:0"), "0", "0"),
    (c("R:1e-05"), "1e-05", r"1 \times 10^{-05}"),
    (HALF, "1/2", r"\tfrac{1}{2}"),
    (MINUS_HALF, "-1/2", r"-\tfrac{1}{2}"),
    (c("R:Fraction(3, 1)"), "3", "3"),
    (c("R:Fraction(0, 1)"), "0", "0"),
    (c("zero"), "𝟎", r"\mathbf{0}"),
    (c("one"), "𝟏", r"\mathbf{1}"),
    (c("R:overflow"), "overflow", r"\mathrm{overflow}"),
    (c("R:'a b'"), "'a b'", r"\mathrm{\prime{}a\ b\prime{}}"),
    (c("c"), "c", "c"),
    # tensor and other applications
    (App("A", (O0, S0)), "A(o₀, s₀)", "A(o_{0}, s_{0})"),
    (App("A", (Var("o", "O"), X)), "A(o, x)", "A(o, x)"),
    (App("foo", (S0,)), "foo(s₀)", r"\mathrm{foo}(s_{0})"),
    # left folds print without parentheses, right nesting keeps them
    (add(add(S0, S1), S2), "s₀ + s₁ + s₂", "s_{0} + s_{1} + s_{2}"),
    (add(S0, add(S1, S2)), "s₀ + (s₁ + s₂)", "s_{0} + (s_{1} + s_{2})"),
    (mul(mul(S0, S1), S2), "s₀ · s₁ · s₂", r"s_{0} \cdot s_{1} \cdot s_{2}"),
    (mul(S0, mul(S1, S2)), "s₀ · (s₁ · s₂)", r"s_{0} \cdot (s_{1} \cdot s_{2})"),
    # product binds tighter than sum
    (add(S0, mul(S1, S2)), "s₀ + s₁ · s₂", r"s_{0} + s_{1} \cdot s_{2}"),
    (add(mul(S0, S1), S2), "s₀ · s₁ + s₂", r"s_{0} \cdot s_{1} + s_{2}"),
    (mul(add(S0, S1), S2), "(s₀ + s₁) · s₂", r"(s_{0} + s_{1}) \cdot s_{2}"),
    (mul(S0, add(S1, S2)), "s₀ · (s₁ + s₂)", r"s_{0} \cdot (s_{1} + s_{2})"),
    (
        mul(add(S0, S1), add(S1, S2)),
        "(s₀ + s₁) · (s₁ + s₂)",
        r"(s_{0} + s_{1}) \cdot (s_{1} + s_{2})",
    ),
    (add(mul(S0, S1), mul(S1, S2)), "s₀ · s₁ + s₁ · s₂", r"s_{0} \cdot s_{1} + s_{1} \cdot s_{2}"),
    (add(add(S0, S1), add(S1, S2)), "s₀ + s₁ + (s₁ + s₂)", r"s_{0} + s_{1} + (s_{1} + s_{2})"),
    # operands that would read ambiguously are bracketed
    (add(S0, MINUS_HALF), "s₀ + (-1/2)", r"s_{0} + (-\tfrac{1}{2})"),
    (add(c("R:-0.5"), S0), "(-0.5) + s₀", r"(-0.5) + s_{0}"),
    (mul(S0, HALF), "s₀ · (1/2)", r"s_{0} \cdot (\tfrac{1}{2})"),
    (add(HALF, S0), "1/2 + s₀", r"\tfrac{1}{2} + s_{0}"),
    # arguments of an application are not bracketed
    (App("A", (O0, S0)), "A(o₀, s₀)", "A(o_{0}, s_{0})"),
    (
        add(App("A", (O0, S0)), mul(App("A", (O0, S1)), c("R:0.9"))),
        "A(o₀, s₀) + A(o₀, s₁) · 0.9",
        r"A(o_{0}, s_{0}) + A(o_{0}, s_{1}) \cdot 0.9",
    ),
    # an operation named add or mul with another arity is an ordinary application
    (App("add", (S0, S1, S2)), "add(s₀, s₁, s₂)", r"\mathrm{add}(s_{0}, s_{1}, s_{2})"),
    (App("mul", (S0,)), "mul(s₀)", r"\mathrm{mul}(s_{0})"),
]


@pytest.mark.parametrize(("term", "text", "latex"), TERM_CASES)
def test_terms_print_exactly(term, text, latex):
    assert term_text(term) == text
    assert term_latex(term) == latex
    assert_valid_latex(latex)


Y = Var("y", "S")
OUT = Var("o", "O")
RANGE_FORMULAE = [
    (TOP, "⊤", r"\top"),
    (BOTTOM, "⊥", r"\bot"),
    (Eq(X, S0), "x = s₀", "x = s_{0}"),
    (Eq(add(S0, S1), S2), "s₀ + s₁ = s₂", "s_{0} + s_{1} = s_{2}"),
    (Pred("nonneg", (c("R:0.9"),)), "0.9 ≥ 0", r"0.9 \geq 0"),
    (Pred("nonneg", (add(S0, S1),)), "s₀ + s₁ ≥ 0", r"s_{0} + s_{1} \geq 0"),
    (Pred("unit", (c("R:0.9"),)), "unit(0.9)", r"\mathrm{unit}(0.9)"),
    (
        Pred("unit", (add(App("A", (O0, S0)), App("A", (O0, S1))),)),
        "unit(A(o₀, s₀) + A(o₀, s₁))",
        r"\mathrm{unit}(A(o_{0}, s_{0}) + A(o_{0}, s_{1}))",
    ),
    (Pred("P", (X, Y)), "P(x, y)", "P(x, y)"),
    (Pred("Q"), "Q", "Q"),
    (Pred("nonneg", (X, Y)), "nonneg(x, y)", r"\mathrm{nonneg}(x, y)"),
    (And((Eq(X, S0), Eq(Y, S1))), "x = s₀ ∧ y = s₁", r"x = s_{0} \wedge y = s_{1}"),
    (Or((Eq(X, S0), Eq(X, S1))), "x = s₀ ∨ x = s₁", r"x = s_{0} \vee x = s_{1}"),
    # conjunction binds tighter than disjunction
    (
        Or((And((Eq(X, S0), Eq(Y, S0))), Eq(X, S1))),
        "x = s₀ ∧ y = s₀ ∨ x = s₁",
        r"x = s_{0} \wedge y = s_{0} \vee x = s_{1}",
    ),
    (
        And((Or((Eq(X, S0), Eq(X, S1))), Eq(Y, S0))),
        "(x = s₀ ∨ x = s₁) ∧ y = s₀",
        r"(x = s_{0} \vee x = s_{1}) \wedge y = s_{0}",
    ),
    # nesting of one connective inside itself keeps the bracketing of the tree
    (
        And((And((Eq(X, S0), Eq(Y, S0))), Eq(X, S1))),
        "(x = s₀ ∧ y = s₀) ∧ x = s₁",
        r"(x = s_{0} \wedge y = s_{0}) \wedge x = s_{1}",
    ),
    (
        Or((Eq(X, S0), Or((Eq(X, S1), Eq(X, S2))))),
        "x = s₀ ∨ (x = s₁ ∨ x = s₂)",
        r"x = s_{0} \vee (x = s_{1} \vee x = s_{2})",
    ),
    # quantifiers extend to the right and are bracketed inside a connective
    (Exists(Y, Eq(X, Y)), "∃y:S. x = y", r"\exists y:S.\, x = y"),
    (
        Exists(Y, And((Eq(X, Y), Eq(Y, S0)))),
        "∃y:S. x = y ∧ y = s₀",
        r"\exists y:S.\, x = y \wedge y = s_{0}",
    ),
    (
        And((Exists(Y, Eq(X, Y)), Eq(X, S0))),
        "(∃y:S. x = y) ∧ x = s₀",
        r"(\exists y:S.\, x = y) \wedge x = s_{0}",
    ),
    (
        Or((Eq(X, S0), Exists(Y, Eq(X, Y)))),
        "x = s₀ ∨ (∃y:S. x = y)",
        r"x = s_{0} \vee (\exists y:S.\, x = y)",
    ),
    (
        Exists(Y, Exists(Var("z", "S"), Eq(Y, Var("z", "S")))),
        "∃y:S. ∃z:S. y = z",
        r"\exists y:S.\, \exists z:S.\, y = z",
    ),
    # the empty cases and one-part cases
    (And(()), "⊤", r"\top"),
    (Or(()), "⊥", r"\bot"),
    (And((Eq(X, S0),)), "x = s₀", "x = s_{0}"),
    (
        And((Or((Eq(X, S0), Eq(X, S1))),)),
        "x = s₀ ∨ x = s₁",
        r"x = s_{0} \vee x = s_{1}",
    ),
    (Or((And((Eq(X, S0), Eq(Y, S0))),)), "x = s₀ ∧ y = s₀", r"x = s_{0} \wedge y = s_{0}"),
    (
        And((And(()), Eq(X, S0))),
        "⊤ ∧ x = s₀",
        r"\top \wedge x = s_{0}",
    ),
]


@pytest.mark.parametrize(("formula", "text", "latex"), RANGE_FORMULAE)
def test_formulae_print_exactly(formula, text, latex):
    assert formula_text(formula) == text
    assert formula_latex(formula) == latex
    assert_valid_latex(latex)


def test_unit_is_never_printed_as_an_equation():
    unit = Pred("unit", (c("R:0.9"),))
    assert "=" not in formula_text(unit) and "=" not in formula_latex(unit)


def test_a_formula_that_is_not_coherent_is_refused():
    with pytest.raises(LogicError, match="not a coherent formula"):
        formula_text("not a formula")  # type: ignore[arg-type]


def test_sequents_print_with_their_context():
    law = Sequent((Var("i0", "O"), X), TOP, Pred("nonneg", (App("A", (Var("i0", "O"), X)),)))
    assert sequent_text(law) == "⊤ ⊢_{i₀:O, x:S} A(i₀, x) ≥ 0"
    assert sequent_latex(law) == r"\top \vdash_{i_{0}:O,\,x:S} A(i_{0}, x) \geq 0"
    closed = Sequent((), TOP, Eq(App("A", (O0, S0)), c("R:0.9")), "fix:A")
    assert sequent_text(closed) == "⊤ ⊢ A(o₀, s₀) = 0.9"
    assert sequent_latex(closed) == r"\top \vdash A(o_{0}, s_{0}) = 0.9"
    distinct = Sequent((), Eq(S0, S1), BOTTOM)
    assert sequent_text(distinct) == "s₀ = s₁ ⊢ ⊥"
    assert sequent_latex(distinct) == r"s_{0} = s_{1} \vdash \bot"
    sorted_ = Sequent((Var("x", "Obs"),), Eq(Var("x", "Obs"), Var("x", "Obs")), TOP)
    assert sequent_latex(sorted_) == r"x = x \vdash_{x:\mathrm{Obs}} \top"


def test_names_with_special_characters_stay_valid_latex():
    nasty = "a_b%c#d&e$f~g^h\\i|j{k}l'm\"n o"
    for item in (Var(nasty, "S"), c("S:" + nasty), App(nasty, (S0,)), Pred(nasty, (S0,))):
        rendered = formula_latex(item) if isinstance(item, Pred) else term_latex(item)
        assert_valid_latex(rendered)
    # every special character is escaped, none is dropped
    rendered = term_latex(Var(nasty, "S"))
    for escaped in (r"\_", r"\%", r"\#", r"\&", r"\$", r"\{", r"\}", r"\ "):
        assert escaped in rendered
    # a sort with special characters is also safe
    assert_valid_latex(sequent_latex(Sequent((Var("x", "S_1"),), TOP, TOP)))


# -- injectivity -----------------------------------------------------------------


def small_terms():
    leaves = [
        X,
        S0,
        c("R:0.9"),
        HALF,
        MINUS_HALF,
        c("zero"),
        c("one"),
    ]
    level = set(leaves)
    for _round in range(2):
        grown = set(level)
        for left in level:
            for right in level:
                grown.add(add(left, right))
                grown.add(mul(left, right))
                grown.add(App("A", (left, right)))
        level = grown
    return level


def test_distinct_terms_never_print_alike():
    """Over an exhaustive family of terms the printers are injective, in both back ends."""
    terms = small_terms()
    assert len(terms) > 50_000
    assert len({term_text(t) for t in terms}) == len(terms)
    assert len({term_latex(t) for t in terms}) == len(terms)


def test_the_fold_order_of_a_sum_is_visible():
    left = add(add(S0, S1), S2)
    right = add(S0, add(S1, S2))
    assert left != right
    assert term_text(left) != term_text(right) and term_latex(left) != term_latex(right)


def test_constants_of_a_real_signature_print_distinctly():
    shape = shape_of({"A": ((1.0, 0.0), (0.0, 1.0)), "D": (0.5, 0.5)})
    for arithmetic in (modular(3), decimal_rationals()):
        signature = GenerativeTheories(shape, arithmetic).stochastic.signature
        assert constant_collisions(signature) == []
        assert constant_collisions(signature, latex=True) == []


def test_a_variable_and_a_constant_with_one_name_print_alike():
    """Documented limit: only constants are checked against each other."""
    assert term_text(Var("s0", "S")) == term_text(S0)
    assert term_latex(Var("s0", "S")) == term_latex(S0)


def test_constants_that_print_alike_are_reported():
    signature = Signature(
        ("S", "T"),
        (Operation("S:0", (), "S"), Operation("T:0", (), "T"), Operation("T:1", (), "T")),
    )
    assert constant_collisions(signature) == [["S:0", "T:0"]]
    assert constant_collisions(signature, latex=True) == [["S:0", "T:0"]]


# -- signatures ------------------------------------------------------------------


SIGNATURE = Signature(
    ("S", "R"),
    (
        Operation("S:s0", (), "S"),
        Operation("S:s1", (), "S"),
        Operation("S:s2", (), "S"),
        Operation("zero", (), "R"),
        Operation("add", ("R", "R"), "R"),
        Operation("D", ("S",), "R"),
    ),
    (Predicate("nonneg", ("R",)), Predicate("Z", ()), Predicate("rel", ("S", "R"))),
)


def test_signature_listing_exact():
    assert signature_text(SIGNATURE) == "\n".join(
        [
            "sorts: S, R",
            "constants S: s₀, s₁, s₂",
            "constants R: 𝟎",
            "add: R × R → R",
            "D: S → R",
            "nonneg: ⊆ R",
            "Z: ⊆ ()",
            "rel: ⊆ S × R",
        ]
    )
    assert signature_latex(SIGNATURE) == "\n".join(
        [
            r"\begin{array}{ll}",
            r"\mathrm{sorts} & S, R \\",
            r"\mathrm{constants}\ S & s_{0}, s_{1}, s_{2} \\",
            r"\mathrm{constants}\ R & \mathbf{0} \\",
            r"\mathrm{add} & R \times R \to R \\",
            r"D & S \to R \\",
            r"\mathrm{nonneg} & \subseteq R \\",
            r"Z & \subseteq () \\",
            r"\mathrm{rel} & \subseteq S \times R",
            r"\end{array}",
        ]
    )
    assert_valid_latex(signature_latex(SIGNATURE).replace("&", ""))


def test_signature_listing_states_what_it_leaves_out():
    text = signature_text(SIGNATURE, limit_constants=2)
    assert "constants S: s₀, s₁, … 1 more (showing 2 of 3)" in text
    assert "constants R: 𝟎" in text  # within the limit, nothing is cut
    latex = signature_latex(SIGNATURE, limit_constants=2)
    assert r"s_{0}, s_{1}, \ldots\ \mathrm{1\ more\ (showing\ 2\ of\ 3)}" in latex
    assert_valid_latex(latex.replace("&", ""))
    assert "constants S: … 3 more (showing 0 of 3)" in signature_text(SIGNATURE, limit_constants=0)
    with pytest.raises(ValueError, match="non-negative"):
        signature_text(SIGNATURE, limit_constants=-1)
    with pytest.raises(ValueError, match="non-negative"):
        signature_latex(SIGNATURE, limit_constants=-1)


# -- theories --------------------------------------------------------------------


@pytest.fixture(scope="module")
def chain_theories():
    model = gnn_io.load("markov_chain")
    return GenerativeTheories(shape_of(model.tensors), decimal_rationals()), model.tensors


def test_listing_of_the_markov_chain_theory(chain_theories):
    """Counts derived by hand for O = S = 3 over the rationals, where R is not hard coded.

    closure: one per index sort, O and S, so 2. distinct: three pairs per index sort, 6.
    table, holds and fails need R, so none. nonneg and unit: one each for A, B and D,
    so 3 and 3. The stochastic theory therefore has 14 sequents. The fixed theory adds
    one fix sequent per entry: 9 + 9 + 3 = 21.
    """
    theories, tensors = chain_theories
    stochastic = theories.stochastic
    listing = theory_listing(stochastic)
    assert [(f, n) for f, n, _ in listing] == [
        ("closure", 2),
        ("distinct", 6),
        ("nonneg", 3),
        ("unit", 3),
    ]
    assert sum(n for _f, n, _r in listing) == len(stochastic.sequents) == 14
    # every sequent is listed, rendered, and none is a truncation note
    assert all(len(r) == n and not any(map(is_truncation_note, r)) for _f, n, r in listing)
    by_name = {f: r for f, _n, r in listing}
    assert by_name["closure"] == [
        "⊤ ⊢_{x:O} x = o₀ ∨ x = o₁ ∨ x = o₂",
        "⊤ ⊢_{x:S} x = s₀ ∨ x = s₁ ∨ x = s₂",
    ]
    assert by_name["nonneg"][2] == "⊤ ⊢_{i₀:S} D(i₀) ≥ 0"
    fixed = theory_listing(theories.fixed(tensors))
    assert dict((f, n) for f, n, _ in fixed) == {
        "closure": 2,
        "distinct": 6,
        "nonneg": 3,
        "unit": 3,
        "fix": 21,
    }
    assert sum(n for _f, n, _r in fixed) == len(theories.fixed(tensors).sequents)
    # the entry for a fixed weight reads as an equation with the exact fraction
    assert "⊤ ⊢ B(s₀, s₀) = 7/10" in {f: r for f, _n, r in fixed}["fix"]


def test_listing_counts_match_the_theory_for_a_finite_arithmetic():
    shape = shape_of({"A": ((1.0, 0.0), (0.0, 1.0)), "D": (0.5, 0.5)})
    theories = GenerativeTheories(shape, modular(2))
    theory = theories.stochastic
    listing = theory_listing(theory)
    expected = Counter(sequent_family(s) for s in theory.sequents)
    assert dict((f, n) for f, n, _ in listing) == dict(expected)
    assert sum(expected.values()) == len(theory.sequents)
    assert {"closure", "distinct", "table", "holds", "fails", "nonneg", "unit"} == set(expected)
    # Z/2 has two elements, so the addition table has 4 rows and the multiplication table 4
    assert expected["table"] == 4 + 4 + 1 + 1


def test_truncation_is_stated_in_the_data(chain_theories):
    theories, _ = chain_theories
    listing = theory_listing(theories.stochastic, limit_per_family=2)
    assert all(isinstance(entry, FamilyListing) for entry in listing)
    distinct = next(entry for entry in listing if entry.family == "distinct")
    assert distinct.total == 6
    assert len(distinct.rendered) == 3
    assert distinct.rendered[-1] == "… 4 more (showing 2 of 6)"
    assert is_truncation_note(distinct.rendered[-1])
    assert not any(is_truncation_note(text) for text in distinct.rendered[:-1])
    closure = next(entry for entry in listing if entry.family == "closure")
    assert len(closure.rendered) == 2 and closure.total == 2  # nothing cut, no note
    nothing = theory_listing(theories.stochastic, limit_per_family=0)
    assert [r for _f, n, r in nothing if n == 6] == [["… 6 more (showing 0 of 6)"]]
    with pytest.raises(ValueError, match="non-negative"):
        theory_listing(theories.stochastic, limit_per_family=-1)


def test_listing_can_be_restricted_and_ordered(chain_theories):
    theories, _ = chain_theories
    listing = theory_listing(theories.stochastic, families=["unit", "closure", "unit", "tie"])
    assert [(f, n) for f, n, _ in listing] == [("unit", 3), ("closure", 2), ("tie", 0)]
    assert listing[2].rendered == []


def test_latex_listing_matches_the_sequent_renderer(chain_theories):
    theories, _ = chain_theories
    listing = theory_listing(theories.stochastic, latex=True)
    by_name = {f: r for f, _n, r in listing}
    nonneg = [s for s in theories.stochastic.sequents if s.name.startswith("nonneg:")]
    assert by_name["nonneg"] == [sequent_latex(s) for s in nonneg]
    for _family, _n, rendered in listing:
        for text in rendered:
            assert_valid_latex(text)


def test_every_sequent_of_real_theories_is_valid_latex(chain_theories):
    theories, tensors = chain_theories
    for theory in (theories.stochastic, theories.fixed(tensors)):
        for sequent in theory.sequents:
            assert_valid_latex(sequent_latex(sequent))
    finite = GenerativeTheories(shape_of({"A": ((1.0, 0.0), (0.0, 1.0))}), modular(2))
    for sequent in finite.stochastic.sequents:
        assert_valid_latex(sequent_latex(sequent))


def test_unnamed_sequents_form_their_own_family():
    signature = Signature(("S",), (Operation("S:s0", (), "S"),))
    theory = Theory(
        "T",
        signature,
        (Sequent((), TOP, Eq(S0, S0)), Sequent((), TOP, Eq(S0, S0), "path-compose:s0")),
    )
    assert [(f, n) for f, n, _ in theory_listing(theory)] == [(UNNAMED, 1), ("path-compose", 1)]
    assert sequent_family(theory.sequents[1]) == "path-compose"


def test_markdown_table_for_the_markov_chain(chain_theories):
    theories, _ = chain_theories
    theory = theories.stochastic
    table = theory_markdown(theory)
    lines = table.splitlines()
    assert lines[0] == "| family | count | sequents |"
    assert lines[1] == "|:----|----:|:--------------------------------|"
    # long rows get most of their width from the dashes of the last column
    assert lines[1].split("|")[3].count("-") > 4 * lines[1].split("|")[1].count("-")
    assert lines[2].startswith("| closure | 2 | $\\top \\vdash_{x:O} x = o_{0}")
    assert lines[-1] == f"| total | {len(theory.sequents)} | |"
    rows = [line.split(" | ") for line in lines[2:-1]]
    assert [row[0].removeprefix("| ") for row in rows] == ["closure", "distinct", "nonneg", "unit"]
    # distinct has six sequents and the default limit of three leaves three out
    distinct = next(line for line in lines if line.startswith("| distinct"))
    assert distinct.count("$") == 6 and "… 3 more (showing 3 of 6)" in distinct
    full = theory_markdown(theory, limit_per_family=None)
    assert "more (showing" not in full
    assert (
        next(line for line in full.splitlines() if line.startswith("| distinct")).count("$") == 12
    )


def test_markdown_restricted_to_families_has_no_total(chain_theories):
    theories, _ = chain_theories
    table = theory_markdown(theories.stochastic, families=["unit"])
    assert table.splitlines()[2].startswith("| unit | 3 |")
    assert "total" not in table and len(table.splitlines()) == 3


def test_markdown_cells_survive_pipes_and_dollars():
    signature = Signature(("X",), (Operation("p|q$", (), "X"), Operation("X:a|b", (), "X")))
    nasty = Theory(
        "N",
        signature,
        (
            Sequent((), TOP, Eq(App("p|q$"), App("X:a|b")), "we|ird$*_family:one"),
            Sequent((), Eq(App("p|q$"), App("X:a|b")), BOTTOM, "we|ird$*_family:two"),
        ),
    )
    table = theory_markdown(nasty)
    for line in table.splitlines():
        # every row has the same number of cell separators, counting only unescaped pipes
        assert len(re.findall(r"(?<!\\)\|", line)) == 4, line
        # an unescaped dollar sign always opens or closes inline math
        assert len(re.findall(r"(?<!\\)\$", line)) % 2 == 0, line
    row = table.splitlines()[2]
    assert row.startswith(r"| we\|ird\$\*\_family | 2 | ")
    assert r"p\vert{}q\$" in row and "a\\vert{}b" in row
    for math in re.findall(r"(?<!\\)\$(.*?)(?<!\\)\$", row):
        assert_valid_latex(math)
