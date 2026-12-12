"""The Lean library's record, checked without Lean, and its grid against the Python one."""

from fractions import Fraction

import pytest

from categorical_gnn import lean_library as lean
from categorical_gnn.arithmetic import OVERFLOW, grid

ELEMENT = {"zero": Fraction(0), "half": Fraction(1, 2), "one": Fraction(1), "over": OVERFLOW}


def test_the_record_is_consistent():
    assert lean.verify() == []


def test_every_statement_names_a_manuscript_label_that_exists():
    text = "\n".join(
        p.read_text(encoding="utf-8") for p in (lean.ROOT / "docs" / "manuscript").glob("*.md")
    )
    statements = lean.load_statements()
    assert len({s.id for s in statements}) == len(statements) > 0
    for statement in statements:
        assert f"#{statement.manuscript}" in text, statement.manuscript
        assert statement.scope.strip()


@pytest.mark.parametrize("operation", ["add", "mul"])
def test_the_lean_grid_is_the_python_grid(operation):
    """All sixteen entries of each table agree with ``arithmetic.grid(2)``."""
    python = getattr(grid(2), operation)
    table = lean.grid_table(operation)
    assert len(table) == 16
    for (left, right), result in table.items():
        assert python(ELEMENT[left], ELEMENT[right]) == ELEMENT[result], (left, right)


def test_placeholders_are_detected_in_code_and_ignored_in_comments(tmp_path):
    library = tmp_path / "CategoricalGnn"
    library.mkdir()
    (tmp_path / "CategoricalGnn.lean").write_text("-- sorry is only mentioned here\n")
    (library / "Bad.lean").write_text(
        "/- a comment with sorry /- nested admit -/ still comment -/\n"
        "theorem t : True := by\n  sorry\naxiom cheat : False\n"
    )
    assert lean.forbidden_tokens(tmp_path) == [
        "CategoricalGnn/Bad.lean:3: sorry",
        "CategoricalGnn/Bad.lean:4: axiom",
    ]
    assert lean.forbidden_tokens() == []


def test_a_changed_file_or_a_missing_declaration_is_reported(tmp_path):
    """Copy the library, edit one file and rename one mapped declaration."""
    import shutil

    copy = tmp_path / "lean"
    shutil.copytree(lean.LEAN_ROOT, copy, ignore=shutil.ignore_patterns(".lake"))
    assert lean.verify(copy) == []
    schema = copy / "CategoricalGnn" / "Schema.lean"
    schema.write_text(schema.read_text().replace("instanceEquivModel", "renamedEquiv"))
    problems = lean.verify(copy)
    assert any("Schema.lean has changed" in p for p in problems)
    assert any("instanceEquivModel is not declared" in p for p in problems)
    (copy / "build-receipt.json").unlink()
    with pytest.raises(lean.LeanLibraryError):
        lean.verify(copy)


def test_malformed_inputs_are_refused(tmp_path):
    bad = tmp_path / "statements.yaml"
    bad.write_text("entries:\n  - id: x\n")
    with pytest.raises(lean.LeanLibraryError):
        lean.load_statements(bad)
    (tmp_path / "CategoricalGnn").mkdir()
    (tmp_path / "CategoricalGnn" / "Counterexample.lean").write_text("def other : G → G → G\n")
    with pytest.raises(lean.LeanLibraryError):
        lean.grid_table("add", tmp_path)


def test_variables_describe_the_library():
    values = lean.variables()
    assert values["LEAN_TOOLCHAIN"].startswith("leanprover/lean4:")
    assert int(values["LEAN_STATEMENTS"]) == len(lean.load_statements())
    assert int(values["LEAN_FILES"]) == len(
        list((lean.LEAN_ROOT / "CategoricalGnn").glob("*.lean"))
    )
    assert values["LEAN_STATEMENT_ROWS"].count("\n") + 1 == len(lean.load_statements())


RECEIPT_EDITS = {
    "non-standard axioms": lambda r: next(iter(r["theorems"].values())).append("Mathlib.cheat"),
    "placeholder tokens or build warnings": lambda r: r.update(forbidden_token_total=1),
    "does not record a successful build": lambda r: r.update(lake_build_final_lines=["error"]),
    "toolchain differs": lambda r: r.update(lean_toolchain="leanprover/lean4:v0"),
    "Mathlib revision differs": lambda r: r.update(mathlib_rev="0" * 40),
    "is missing": lambda r: r["files"].update({"CategoricalGnn/Gone.lean": "0" * 64}),
    "does not cover": lambda r: r["files"].pop("CategoricalGnn/Schema.lean"),
    "is not in the receipt": lambda r: r["theorems"].pop(
        "CategoricalGnn.Schema.instanceEquivModel"
    ),
}


@pytest.mark.parametrize("expected", sorted(RECEIPT_EDITS))
def test_every_kind_of_receipt_defect_is_reported(tmp_path, expected):
    """Edit one field of a copy of the receipt and require the matching problem."""
    import json
    import shutil

    copy = tmp_path / "lean"
    shutil.copytree(lean.LEAN_ROOT, copy, ignore=shutil.ignore_patterns(".lake"))
    path = copy / "build-receipt.json"
    receipt = json.loads(path.read_text())
    RECEIPT_EDITS[expected](receipt)
    path.write_text(json.dumps(receipt))
    assert any(expected in problem for problem in lean.verify(copy))


def test_write_receipt_reproduces_the_committed_receipt(tmp_path):
    """Regenerating from the sources already on disk gives back the same receipt."""
    import json
    import shutil

    copy = tmp_path / "lean"
    shutil.copytree(lean.LEAN_ROOT, copy, ignore=shutil.ignore_patterns(".lake"))
    old = json.loads((copy / "build-receipt.json").read_text())
    build_log = tmp_path / "lake-build.txt"
    build_log.write_text("\n".join(old["lake_build_final_lines"]) + "\n")
    written = lean.write_receipt(build_log, copy)
    assert written == old
    assert json.loads((copy / "build-receipt.json").read_text()) == old


def test_write_receipt_is_refused_without_a_build_log_or_a_matching_audit(tmp_path):
    import shutil

    copy = tmp_path / "lean"
    shutil.copytree(lean.LEAN_ROOT, copy, ignore=shutil.ignore_patterns(".lake"))
    with pytest.raises(lean.LeanLibraryError, match="no build log"):
        lean.write_receipt(tmp_path / "missing.txt", copy)
    audit = copy / "Audit.lean"
    audit.write_text(audit.read_text() + "\n#print axioms CategoricalGnn.doesNotExist\n")
    build_log = tmp_path / "lake-build.txt"
    build_log.write_text("Build completed successfully.\n")
    with pytest.raises(lean.LeanLibraryError, match="does not match Audit.lean"):
        lean.write_receipt(build_log, copy)


def test_a_statement_with_a_missing_file_or_python_path_is_reported(tmp_path):
    import yaml

    data = yaml.safe_load(lean.STATEMENTS.read_text())
    data["entries"][0]["lean_file"] = "CategoricalGnn/Nowhere.lean"
    data["entries"][1]["python"] = "categorical_gnn.no_such_module.thing"
    statements = tmp_path / "statements.yaml"
    statements.write_text(yaml.safe_dump(data))
    problems = lean.verify(statements=statements)
    assert any("no file CategoricalGnn/Nowhere.lean" in p for p in problems)
    assert any("does not resolve" in p for p in problems)


def test_the_bound_examples_file_is_what_the_package_writes(tmp_path):
    from categorical_gnn import factorized, findings
    from categorical_gnn.cli import main

    text = lean.bound_examples()
    assert lean.BOUND_EXAMPLES.read_text(encoding="utf-8") == text
    for name in ("factorizedPosterior", "multiAgentCoordination", "tmazeEpistemic"):
        assert f"def {name} : BoundDesc where" in text
        assert f"theorem {name}_pos : ∀ f, 0 < {name}.sS f := by decide" in text
    assert "  reads := ![![true, true], ![true, false]]" in text
    assert max(len(line) for line in text.splitlines()) <= 100
    target = tmp_path / "Examples.lean"
    assert main(["lean", "--write-examples", str(target)]) == 0
    assert target.read_text(encoding="utf-8") == text
    described = factorized.description(factorized.load(findings.factorized_paths()[0]))
    with pytest.raises(lean.LeanLibraryError, match="needs a factor and a tensor"):
        lean.bound_examples_source([{**described, "likelihoods": []}])
    with pytest.raises(lean.LeanLibraryError, match="does not give a Lean name"):
        lean.bound_examples_source([{**described, "file": "3d"}])


def test_lean_names_that_collide_or_are_keywords_are_refused():
    from categorical_gnn import factorized, findings

    described = factorized.description(factorized.load(findings.factorized_paths()[0]))
    with pytest.raises(lean.LeanLibraryError, match="two files give the same Lean name"):
        lean.bound_examples_source([{**described, "file": "a_b"}, {**described, "file": "a-b"}])
    with pytest.raises(lean.LeanLibraryError, match="gives the Lean keyword end"):
        lean.bound_examples_source([{**described, "file": "end"}])


def test_frac_renders_whole_numbers_and_fractions_and_rejects_the_rest():
    assert lean._frac(1) == "1"
    assert lean._frac(Fraction(3, 4)) == "3/4"
    with pytest.raises(lean.LeanLibraryError, match="not a tensor entry"):
        lean._frac(Fraction(-1, 2))


def test_sum_univ_covers_one_through_eight_and_rejects_other_sizes():
    assert lean._sum_univ(4) == "Fin.sum_univ_four"
    assert lean._sum_univ(8) == "Fin.sum_univ_eight"
    with pytest.raises(lean.LeanLibraryError, match="no Fin.sum_univ_n lemma"):
        lean._sum_univ(9)


def test_match_table_renders_one_match_arm_per_index_and_a_catchall():
    table = {(0, 0): Fraction(1, 2), (0, 1): Fraction(1, 4), (1, 0): Fraction(1), (1, 1): 0}
    lines = lean._match_table("f", [2, 2], table)
    assert lines[0] == "def f : Fin 2 → Fin 2 → ℚ"
    assert lines[1] == "  | i, j => match i.val, j.val with"
    assert "    | 0, 0 => 1/2" in lines
    assert "    | 1, 0 => 1" in lines
    assert lines[-1] == "    | _, _ => 0"


def test_value_table_reads_every_entry_of_a_named_tensor():
    from categorical_gnn import factorized, findings

    path = next(p for p in findings.factorized_paths() if p.name == "multi_agent_coordination.md")
    bound = factorized.load(path)
    table = lean._value_table(bound, "D_agent1")
    assert set(table) == {(0,), (1,), (2,), (3,)}
    assert all(value == Fraction(1, 4) for value in table.values())


def test_the_bound_conforms_file_is_what_the_package_writes(tmp_path):
    from categorical_gnn.cli import main

    text = lean.bound_conforms()
    assert lean.BOUND_CONFORMS.read_text(encoding="utf-8") == text
    assert "def multiAgentCoordinationDoc : GnnDocument where" in text
    assert (
        "theorem multiAgentCoordinationDoc_wellFormed : WellFormed multiAgentCoordinationDoc"
        in text
    )
    assert "def multiAgentCoordinationTensors : multiAgentCoordination.Tensors where" in text
    assert (
        "theorem multiAgentCoordinationTensors_lawful : multiAgentCoordinationTensors.Lawful"
        in text
    )
    assert "def multiAgentCoordinationNaming : multiAgentCoordination.Naming where" in text
    assert (
        "theorem multiAgentCoordinationBinds :\n"
        "    BoundDesc.Binds multiAgentCoordinationDoc multiAgentCoordinationNaming where" in text
    )
    assert (
        "theorem multiAgentCoordinationConforms :\n"
        "    BoundDesc.FactorizedConforms multiAgentCoordinationDoc "
        "multiAgentCoordinationNaming multiAgentCoordinationTensors :=" in text
    )
    assert "theorem tmazeEpistemicDoc_wellFormed : WellFormed tmazeEpistemicDoc" in text
    assert (
        "theorem tmazeEpistemicBinds :\n"
        "    BoundDesc.Binds tmazeEpistemicDoc tmazeEpistemicNaming where" in text
    )
    assert (
        "theorem tmazeEpistemicConforms :\n"
        "    BoundDesc.FactorizedConforms tmazeEpistemicDoc "
        "tmazeEpistemicNaming tmazeEpistemicTensors :=" in text
    )
    target = tmp_path / "Conforms.lean"
    assert main(["lean", "--write-conforms", str(target)]) == 0
    assert target.read_text(encoding="utf-8") == text


def test_the_well_formed_verdict_agrees_with_lean_decide():
    """The document the generator proves `WellFormed` for in Lean is well formed in Python.

    `multiAgentCoordinationDoc_wellFormed` is not itself audited in Audit.lean, but it is
    the `docWellFormed` field of `multiAgentCoordinationConforms`, which is; that theorem's
    recorded axioms are standard only if Lean's `decide` for `WellFormed multiAgentCoordinationDoc`
    went through cleanly.
    """
    from categorical_gnn import findings, gnn_document

    path = next(p for p in findings.factorized_paths() if p.name == "multi_agent_coordination.md")
    assert "theorem multiAgentCoordinationDoc_wellFormed" in lean.bound_conforms()
    assert gnn_document.is_well_formed(gnn_document.load_document(path))
    statement = next(s for s in lean.load_statements() if s.id == "bound_file_conforms")
    axioms = lean.read_receipt()["theorems"][statement.lean_declaration]
    assert set(axioms) <= lean.STANDARD_AXIOMS


def test_bound_conforms_source_supports_multifactor_likelihoods():
    from categorical_gnn import factorized, findings, gnn_document

    path = next(p for p in findings.factorized_paths() if p.name == "tmaze_epistemic.md")
    bound = factorized.load(path)
    text = lean.bound_conforms_source(bound, path, "tmazeEpistemic")
    assert "def aVal1 : Fin 3 → Fin 4 → Fin 2 → ℚ" in text
    assert "theorem tmazeEpistemicBinds :" in text
    assert "theorem tmazeEpistemicConforms :" in text
    assert gnn_document.is_well_formed(gnn_document.load_document(path))
    statement = next(s for s in lean.load_statements() if s.id == "bound_file_conforms_multifactor")
    axioms = lean.read_receipt()["theorems"][statement.lean_declaration]
    assert set(axioms) <= lean.STANDARD_AXIOMS
