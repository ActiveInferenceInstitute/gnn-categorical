"""Tie and fix declarations in GNN files: syntax, theories, and the round trip through GNN."""

from fractions import Fraction

import pytest

from categorical_gnn import cli, findings, gnn_canonical, gnn_export, gnn_io, gnn_tying, tying
from categorical_gnn.arithmetic import decimal_rationals, float64, grid, modular
from categorical_gnn.generative import GenerativeTheories, exact, shape_of

TENSORS = findings.TIED_TENSORS
TEXT = findings.TIED_DECLARATIONS


def theories_over(arithmetic, tensors=TENSORS):
    return GenerativeTheories(shape_of(tensors), arithmetic)


# -- syntax -----------------------------------------------------------------------


def test_parse_reads_ties_fixes_points_and_skips_comments():
    declared = gnn_tying.parse(
        "# heading\n\nB[0,0,0] = B[0,0,1]   # same for both actions\n"
        "A[0, 1] = A[1,0] = 0.0\nD[1] = -2.5e-1\npoint B\n"
    )
    assert declared.ties == (
        (("B", (0, 0, 0)), ("B", (0, 0, 1))),
        (("A", (0, 1)), ("A", (1, 0))),
        (("D", (1,)),),
    )
    assert declared.fixes == ((("A", (0, 1)), "0.0"), (("D", (1,)), "-2.5e-1"))
    assert declared.points == ("B",)
    assert not declared.empty
    assert gnn_tying.parse("# nothing\n\n").empty


@pytest.mark.parametrize(
    "line",
    [
        "B[0,0,0]",  # one cell, no value
        "B[0,0,0] = ",  # empty right side
        "= B[0,0,0]",  # empty left side
        "0.5 = B[0,0,0]",  # a numeral that is not last
        "B[0,0,0] = B",  # a name without indices
        "B[0,-1,0] = B[0,0,1]",  # a negative index
        "B[0,0,0] = 1/2",  # a fraction is not a GNN literal
        "pointB",  # not a point line
        "point",  # no tensor
    ],
)
def test_parse_refuses_lines_that_are_not_declarations(line):
    with pytest.raises(tying.TyingError, match="line 2"):
        gnn_tying.parse("# first\n" + line)


# -- numerals ---------------------------------------------------------------------


def test_a_numeral_is_read_as_the_arithmetic_reads_a_tensor_entry():
    for arithmetic in (decimal_rationals(), float64(), grid(2)):
        theories = theories_over(arithmetic)
        assert gnn_tying.numeral_value(theories, "0.5") == arithmetic.literal(0.5)
    assert gnn_tying.numeral_value(theories_over(decimal_rationals()), "0.1") == Fraction(1, 10)
    assert gnn_tying.numeral_value(theories_over(modular(3)), "2") == 2


def test_signs_exponents_and_non_zero_values_are_read():
    rationals = theories_over(decimal_rationals())
    assert gnn_tying.numeral_value(rationals, "-0.25") == Fraction(-1, 4)
    assert gnn_tying.numeral_value(rationals, "2.5e-1") == Fraction(1, 4)
    assert gnn_tying.numeral_value(rationals, "0.50") == Fraction(1, 2)
    assert gnn_tying.numeral_value(theories_over(float64()), "-3") == -3.0
    # A fix to a non-zero, negative value survives the writer and the reader.
    theory = gnn_tying.apply(rationals, gnn_tying.parse("D[0] = -0.25\nD[1] = 1.25"))
    text = gnn_tying.render(rationals, theory)
    assert text.splitlines() == ["D[0] = -0.25", "D[1] = 1.25"]
    assert gnn_tying.content(rationals, gnn_tying.apply(rationals, gnn_tying.parse(text))) == (
        gnn_tying.content(rationals, theory)
    )


@pytest.mark.parametrize("numeral", [".5", "5.", "+0.5", "1_0", "0x10", "1/2", "inf", "nan"])
def test_only_plain_decimals_are_numerals(numeral):
    with pytest.raises(tying.TyingError, match="neither a cell such as"):
        gnn_tying.parse(f"A[0,0] = {numeral}")
    with pytest.raises(tying.TyingError, match="not a decimal numeral"):
        gnn_tying.numeral_value(theories_over(decimal_rationals()), numeral)


def test_a_numeral_a_double_cannot_hold_is_refused_in_every_arithmetic():
    # A tensor entry reaches the arithmetic as a double. A numeral with more digits than
    # a double carries, or beyond its range, would be read as a different number.
    for arithmetic in (decimal_rationals(), float64(), modular(3)):
        theories = theories_over(arithmetic)
        for numeral in ("0.1000000000000000000001", "1e999", "-1e999"):
            with pytest.raises(tying.TyingError, match="reads back exactly"):
                gnn_tying.numeral_value(theories, numeral)
    assert gnn_tying.numeral_value(theories_over(modular(3)), "1e0") == 1


def test_numerals_outside_the_arithmetic_are_refused():
    with pytest.raises(tying.TyingError, match="not a value of grid"):
        gnn_tying.numeral_value(theories_over(grid(2)), "0.25")
    with pytest.raises(tying.TyingError, match="not a value of Z/3"):
        gnn_tying.numeral_value(theories_over(modular(3)), "0.5")
    # 5 is 2 modulo 3; a declaration that says 5 is refused, not reduced.
    with pytest.raises(tying.TyingError, match="not an element of Z/3"):
        gnn_tying.numeral_value(theories_over(modular(3)), "5")
    with pytest.raises(tying.TyingError, match="not a decimal numeral"):
        gnn_tying.numeral_value(theories_over(decimal_rationals()), "one half")


# -- theories ---------------------------------------------------------------------


def test_the_declared_theory_has_the_dimension_counted_by_hand():
    # A has 4 entries, B has 8, D has 2: 14. Four tie lines merge the 8 entries of B
    # into 4 classes. One line ties two entries of A and fixes them, leaving 2 free.
    # D is untouched. 4 + 2 + 2 = 8 free classes.
    theories = theories_over(exact(modular(2)))
    theory = gnn_tying.model_theory(theories, TEXT)
    assert theories.shape.entry_count == 14
    assert tying.dimension(theories, theory) == 8
    assert tying.count_models(theories, theory) == 2**8
    assert theory.name.startswith("Tied(")


def test_the_declared_theory_equals_the_one_built_by_the_constructors():
    theories = theories_over(decimal_rationals())
    independent, _ = tying.action_independent(theories)
    built = tying.fix_cells(
        tying.tie(independent, theories, [("A", (0, 1)), ("A", (1, 0))]),
        theories,
        {("A", (0, 1)): Fraction(0)},
    )
    declared = gnn_tying.model_theory(theories, TEXT)
    assert gnn_tying.content(theories, declared) == gnn_tying.content(theories, built)


def test_declarations_are_added_to_the_base_they_are_given():
    theories = theories_over(decimal_rationals())
    over_stochastic = gnn_tying.model_theory(theories, TEXT, base=theories.stochastic)
    names = {s.name for s in over_stochastic.sequents}
    assert {"unit:A", "nonneg:B", "tie:B", "fix:A"} <= names
    over_architecture = gnn_tying.model_theory(theories, TEXT)
    assert not any(s.name.startswith(("unit:", "nonneg:")) for s in over_architecture.sequents)
    # The law sequents are not ties or fixes, so the content is the same over both bases.
    assert gnn_tying.content(theories, over_stochastic) == gnn_tying.content(
        theories, over_architecture
    )
    # (1, 1) is tied and fixed as declared and is not a law, so it is a model over one
    # base and not over the other.
    flat = {**TENSORS, "D": (1.0, 1.0)}
    assert tying.satisfied_by(theories, over_architecture, flat)[0]
    assert tying.satisfied_by(theories, over_stochastic, flat) == (False, ["unit:D"])


def test_a_file_without_the_section_declares_nothing():
    theories = theories_over(decimal_rationals())
    assert gnn_tying.model_theory(theories, None) is theories.architecture
    assert gnn_tying.model_theory(theories, None, base=theories.stochastic) is theories.stochastic
    assert gnn_tying.satisfied(theories, None, TENSORS) == (True, [])


def test_the_tensors_satisfy_their_declarations_and_a_changed_entry_does_not():
    theories = theories_over(decimal_rationals())
    assert gnn_tying.satisfied(theories, TEXT, TENSORS) == (True, [])
    changed = {**TENSORS, "A": ((1.0, 0.5), (0.0, 0.5))}
    holds, failing = gnn_tying.satisfied(theories, TEXT, changed)
    assert not holds
    assert set(failing) == {"tie:A", "fix:A"}


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("Q[0] = Q[1]", "no tensor Q"),
        ("B[0,0,2] = B[0,0,0]", "outside B"),
        ("B[0,0] = B[0,1]", "has 3 axes"),
        ("A[0,0] = 0.0\nA[0,0] = 1.0", "to both"),
        ("A[0,0] = A[0,1] = 0.0\nA[0,1] = 1.0", "to both"),
        ("point Q", "no tensor Q"),
    ],
)
def test_declarations_that_do_not_fit_are_refused(text, message):
    with pytest.raises(tying.TyingError, match=message):
        gnn_tying.check(theories_over(decimal_rationals()), text)


def test_point_needs_a_law_axis():
    tensors = {**TENSORS, "C": (0.0, 1.0)}
    with pytest.raises(tying.TyingError, match="no law axis"):
        gnn_tying.check(theories_over(decimal_rationals(), tensors), "point C")


def test_point_adds_the_deterministic_sequent():
    theories = theories_over(decimal_rationals())
    theory = gnn_tying.check(theories, "point A\npoint A") and gnn_tying.apply(
        theories, gnn_tying.parse("point A\npoint A")
    )
    assert gnn_tying.point_tensors(theory) == ("A",)
    assert gnn_tying.satisfied(theories, "point A", TENSORS) == (True, [])
    # The second and third columns of B hold one half twice, so they are not point masses.
    assert gnn_tying.satisfied(theories, "point B", TENSORS) == (False, ["point:B"])


# -- the normal form --------------------------------------------------------------


def test_render_is_a_normal_form_that_reads_back_to_the_same_content():
    theories = theories_over(decimal_rationals())
    cases = [
        theories.architecture,
        tying.action_independent(theories)[0],
        tying.symmetric(theories, "B")[0],
        tying.zero_pattern(theories, "A", ((0, 1), (1, 0)))[0],
        tying.deterministic(theories, "A", base=tying.symmetric(theories, "B")[0])[0],
        gnn_tying.model_theory(theories, TEXT),
    ]
    for theory in cases:
        text = gnn_tying.render(theories, theory)
        again = gnn_tying.apply(theories, gnn_tying.parse(text))
        assert gnn_tying.content(theories, again) == gnn_tying.content(theories, theory)
        assert gnn_tying.render(theories, again) == text
    assert gnn_tying.render(theories, theories.architecture) == ""
    assert gnn_tying.render(theories, gnn_tying.model_theory(theories, TEXT)).splitlines() == [
        "A[0,1] = A[1,0] = 0.0",
        "B[0,0,0] = B[0,0,1]",
        "B[0,1,0] = B[0,1,1]",
        "B[1,0,0] = B[1,0,1]",
        "B[1,1,0] = B[1,1,1]",
    ]


def test_render_refuses_a_value_beyond_the_range_of_a_double():
    rationals = theories_over(decimal_rationals())
    huge = tying.fix_cells(rationals.architecture, rationals, {("D", (0,)): Fraction(10**400)})
    with pytest.raises(tying.TyingError, match="cannot be written"):
        gnn_tying.render(rationals, huge)


def test_render_refuses_values_that_have_no_decimal():
    rationals = theories_over(decimal_rationals())
    third = tying.fix_cells(rationals.architecture, rationals, {("D", (0,)): Fraction(1, 3)})
    with pytest.raises(tying.TyingError, match="no finite decimal"):
        gnn_tying.render(rationals, third)
    over_grid = theories_over(exact(grid(2)))
    overflow = tying.fix_cells(over_grid.architecture, over_grid, {("D", (0,)): "overflow"})
    with pytest.raises(tying.TyingError, match="overflow element"):
        gnn_tying.render(over_grid, overflow)


# -- the section in a GNN document ------------------------------------------------


def test_section_text_reads_one_section_and_refuses_two():
    document = "## A\nfirst\n\n## Tying\nB[0] = B[1]\n# note\n\n## Footer\nend\n### not a heading\n"
    assert gnn_io.section_text(document, "Tying") == "B[0] = B[1]\n# note"
    assert gnn_io.section_text(document, "Footer") == "end\n### not a heading"
    assert gnn_io.section_text(document, "Missing") is None
    with pytest.raises(gnn_io.GnnError, match="occurs 2 times"):
        gnn_io.section_text(document + "## Tying\nagain\n", "Tying")


def test_a_comment_written_as_a_heading_is_refused_and_not_read_as_the_end(tmp_path):
    # "## note" is a heading in GNN, so it would end the section and the fix after it
    # would be lost. The loader refuses the file; with one # the line is a comment.
    document = findings.tied_document()
    cut = document.replace("# The likelihood never reports", "## The likelihood never reports")
    assert cut != document
    path = tmp_path / "cut.md"
    path.write_text(cut, encoding="utf-8")
    with pytest.raises(gnn_io.GnnError, match="cut.md: the Tying section is followed by the"):
        gnn_io.load(path)
    with pytest.raises(gnn_io.GnnError, match="write comments with one #"):
        gnn_io.load_factorized(path)
    last = document.split("\n## Footer")[0]
    assert gnn_io.tying_text(last + "\n") == gnn_io.tying_text(document)
    assert gnn_io.tying_text(document.split("\n## Tying")[0]) is None


def test_the_repository_models_declare_no_ties():
    assert all(gnn_io.load(path).tying is None for path in findings.model_paths())


def test_a_file_with_two_tying_sections_does_not_load(tmp_path):
    path = tmp_path / "twice.md"
    path.write_text(findings.tied_document() + "\n## Tying\nD[0] = D[1]\n", encoding="utf-8")
    with pytest.raises(gnn_io.GnnError, match="twice.md: the section Tying occurs 2 times"):
        gnn_io.load(path)


def test_the_exporter_writes_the_section_and_gnn_accepts_the_file(tmp_path):
    document = gnn_export.to_gnn("Tied", TENSORS, tying=TEXT)
    assert gnn_canonical.validate_gnn(document, "tied.md").valid
    path = tmp_path / "tied.md"
    path.write_text(document, encoding="utf-8")
    back = gnn_io.load(path)
    assert back.tensors == TENSORS
    assert back.tying == TEXT.strip("\n")
    assert gnn_tying.parse(back.tying) == gnn_tying.parse(TEXT)
    assert gnn_io.action_outer(back).tying == back.tying


def test_without_declarations_the_exporter_writes_no_section():
    plain = gnn_export.to_gnn("Tied", TENSORS)
    assert "## Tying" not in plain
    with_section = gnn_export.to_gnn("Tied", TENSORS, tying=TEXT)
    assert with_section.replace("\n## Tying\n" + TEXT.strip("\n") + "\n", "") == plain


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("## Footer", "cannot start with ##"),
        ("B[0,0,9] = B[0,0,0]", "does not fit the model"),
        ("Q[0] = Q[1]", "does not fit the model"),
        ("B[0,0,0] =", "does not fit the model"),
        ("point Q", "does not fit the model"),
        # A bad cell in last and in middle place, and a second line that is bad.
        ("B[0,0,0] = B[0,0,9]", "outside B"),
        ("B[0,0,0] = B[0,9,0] = B[0,0,1]", "outside B"),
        ("B[0,0,0] = B[0,0,1]\nA[0,0] = A[5,0]", "outside A"),
        # One class fixed to two values: no theory can be built from the section.
        ("A[0,0] = 0.0\nA[0,0] = 1.0", "to both"),
    ],
)
def test_the_exporter_refuses_declarations_that_do_not_fit(text, message):
    with pytest.raises(gnn_export.ExportError, match=message):
        gnn_export.to_gnn("Tied", TENSORS, tying=text)


def test_the_exporter_refuses_point_on_a_tensor_without_a_law_axis():
    with pytest.raises(gnn_export.ExportError, match="does not fit the model: C has no law axis"):
        gnn_export.to_gnn("Tied", {**TENSORS, "C": (0.0, 1.0)}, tying="point C")


# -- the authored file ------------------------------------------------------------


def test_the_tied_file_is_what_the_exporter_writes():
    assert findings.TIED_FILE.read_text(encoding="utf-8") == findings.tied_document()


def test_the_tied_file_record_agrees_with_counts_made_here():
    record = findings.tied_file_record()
    assert record["file"] == "tied_transition.md"
    assert record["entries"] == 14
    assert (record["tie_lines"], record["fix_lines"]) == (5, 1)
    assert record["dimension"] == 8
    assert record["models"] == 2**8
    assert record["holds"] == {"rationals": True, "float64": True, "grid": True}
    assert record["gnn_valid"] and record["tensors_equal"] and record["declarations_equal"]
    assert record["normal_form"].count("\n") == 4


def test_the_record_needs_a_tying_section():
    with pytest.raises(ValueError, match="has no Tying section"):
        findings.tied_file_record(gnn_io.MODELS / "markov_chain.md")


def test_the_command_line_prints_the_tied_theory_and_exports_it(tmp_path, capsys):
    assert cli.main(["theory", str(findings.TIED_FILE), "--level", "tied"]) == 0
    printed = capsys.readouterr().out
    assert "tie (5)" in printed and "fix (1)" in printed
    target = tmp_path / "out.md"
    assert cli.main(["export", str(findings.TIED_FILE), "--output", str(target)]) == 0
    assert "ties and fixes equal" in capsys.readouterr().out
    assert gnn_io.load(target).tying == gnn_io.load(findings.TIED_FILE).tying
    plain = tmp_path / "plain.md"
    assert cli.main(["export", "markov_chain", "--output", str(plain)]) == 0
    assert "ties and fixes" not in capsys.readouterr().out


def test_the_command_line_reports_a_bad_section_as_an_expected_error(tmp_path, capsys):
    path = tmp_path / "bad.md"
    path.write_text(
        findings.tied_document().replace("A[0,1] = A[1,0] = 0.0", "A[0,9] = A[1,0]"),
        encoding="utf-8",
    )
    assert cli.main(["theory", str(path), "--level", "tied"]) == 2
    assert "outside A" in capsys.readouterr().err
