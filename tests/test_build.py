"""The bundle: manuscript variables, figures, the manuscript gate and the claim ledger."""

import json
import re
from pathlib import Path

import pytest
import yaml
from matplotlib import rc_context, style

from categorical_gnn import analysis, build, ledger
from categorical_gnn.fep_formal_bridge import load_crosswalk

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def book():
    return analysis.build_ledger()


def test_crosswalk_counts_add_up():
    values = build.crosswalk_variables()
    entries = load_crosswalk().entries
    assert int(values["CROSSWALK_ENTRIES"]) == len(entries) > 0
    assert int(values["CROSSWALK_LEAN"]) + int(values["CROSSWALK_NO_LEAN"]) == len(entries)
    assert int(values["CROSSWALK_NO_LEAN"]) == sum(e.lean_declaration is None for e in entries)
    rows = values["CROSSWALK_RELATION_ROWS"].splitlines()
    assert sum(int(row.split("|")[2]) for row in rows) == len(entries)


def test_corpus_revision_binds_the_manifest_and_hydrates_the_results():
    manifest = json.loads((ROOT / "models" / "sources.json").read_text(encoding="utf-8"))
    revision = manifest["revision"][:12]
    values = build.corpus_variables()
    assert values["SAMPLE_CORPUS_REVISION"] == revision and len(revision) == 12
    results = (build.MANUSCRIPT / "04_results.md").read_text(encoding="utf-8")
    opening = next(line for line in results.splitlines() if "{{SAMPLE_CORPUS_REVISION}}" in line)
    hydrated, used = ledger.hydrate(opening, {"MODEL_COUNT": "18", **values})
    assert f"recorded source snapshot `{revision}`" in hydrated
    assert "SAMPLE_CORPUS_REVISION" in used


def test_missing_corpus_manifest_is_a_build_error(tmp_path):
    with pytest.raises(build.BuildError, match="corpus manifest"):
        build.corpus_variables(tmp_path)


def test_exemplar_facts_come_from_the_file():
    values = build.exemplar_variables()
    literal = values["ACTINF_POMDP_AGENT_UNIFORM_LITERAL"]
    source = (ROOT / "models" / "actinf_pomdp_agent.md").read_text(encoding="utf-8")
    assert f"D={{({literal}, {literal}, {literal})}}" in source
    assert "LogPreferenceVector" in values["ACTINF_POMDP_AGENT_ONTOLOGY_REPORT"]


def test_tower_models_shrink_as_sequents_grow():
    rows = build.tower_rows()
    assert [row["name"] for row in rows] == ["Architecture", "Stochastic", "Fixed"]
    sequents = [row["sequents"] for row in rows]
    models = [row["models"] for row in rows]
    assert sequents == sorted(sequents) and len(set(sequents)) == len(sequents)
    assert models == sorted(models, reverse=True) and models[-1] == 1


def test_law_records_cover_every_model_and_arithmetic(book):
    records = build.law_records(book)
    assert len(records) == sum(len(model["results"]) for model in book["models"])
    assert {record["model"] + ".md" for record in records} == {
        model["file"] for model in book["models"]
    }
    assert any(record["passed"] for record in records)
    assert any(not record["passed"] for record in records)


def test_the_manuscript_passes_its_own_gate(book):
    """No typed numerals and no undefined variables in the repository's manuscript."""
    names = build.variables(book)
    assert build.check_manuscript(names) == []
    assert all(
        re.fullmatch(r"[A-Z][A-Z0-9_]*", name) and value.strip() for name, value in names.items()
    )
    assert int(names["TEST_COUNT"]) > 0


def test_the_gate_reports_typed_numerals_and_unknown_variables(tmp_path):
    section = tmp_path / "01_section.md"
    section.write_text("There are 7 models and {{NO_SUCH_VARIABLE}} more.\n", encoding="utf-8")
    problems = build.check_manuscript({"MODEL_COUNT": "5"}, tmp_path)
    assert any("typed numeral 7" in problem for problem in problems)
    assert any("undefined variable NO_SUCH_VARIABLE" in problem for problem in problems)


@pytest.mark.parametrize(
    "placeholder",
    ["{{model_count}}", "{{ MODEL_COUNT }}", "{{}}", "{{ A B }}"],
)
def test_the_gate_rejects_a_placeholder_the_renderer_cannot_hydrate(tmp_path, placeholder):
    section = tmp_path / "01_section.md"
    section.write_text(f"There are {placeholder} models.\n", encoding="utf-8")
    problems = build.check_manuscript({"MODEL_COUNT": "5"}, tmp_path)
    assert any("malformed variable " + placeholder in problem for problem in problems)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("% {{NO_SUCH_TOKEN}}\n", "undefined variable NO_SUCH_TOKEN"),
        ("% {{model_count}}\n", "malformed variable {{model_count}}"),
        ("% {{MODEL_COUNT\n", "unmatched delimiter {{"),
    ],
)
def test_the_gate_checks_every_hydrated_input_including_preamble(tmp_path, text, expected):
    section = tmp_path / "01_section.md"
    section.write_text("Prose only.\n", encoding="utf-8")
    (tmp_path / "preamble.md").write_text(text, encoding="utf-8")
    problems = build.check_manuscript({"MODEL_COUNT": "5"}, tmp_path)
    assert any(problem.startswith("preamble.md:") and expected in problem for problem in problems)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("There are {{MODEL_COUNT models.\n", "unmatched delimiter {{"),
        ("There are {{MODEL_COUNT} models.\n", "unmatched delimiter {{"),
        ("There are MODEL_COUNT}} models.\n", "unmatched delimiter"),
        ("There are {{MODEL_COUNT}}} models.\n", "unmatched delimiter }}"),
    ],
)
def test_the_gate_rejects_unmatched_placeholder_delimiters(tmp_path, text, expected):
    section = tmp_path / "01_section.md"
    section.write_text(text, encoding="utf-8")
    problems = build.check_manuscript({"MODEL_COUNT": "5"}, tmp_path)
    assert any(expected in problem for problem in problems)


def test_bundle_is_complete_and_deterministic(tmp_path):
    first = build.build_bundle(tmp_path / "a")
    second = build.build_bundle(tmp_path / "b")
    assert first == second
    assert len(first["figures"]) == len(set(first["figures"])) > 0
    for name in (
        "ledger.json",
        "opening-rgb.json",
        "manuscript-variables.json",
        *(f"figures/{f}" for f in first["figures"]),
    ):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    cited = set()
    for path in build.manuscript_sections():
        cited |= set(re.findall(r"\]\(\.\./figures/([^)\s]+)\)", path.read_text(encoding="utf-8")))
    config = yaml.safe_load((build.MANUSCRIPT / "config.yaml").read_text())
    cover = Path(config["paper"]["cover"]["image"]).name
    opening = config["paper"]["frontmatter"]
    assert opening == [p.name for p in sorted(build.MANUSCRIPT.glob("atlas_*.md"))]
    # A distinct image on each of the four abstracts and the cover.
    paths = [cover]
    for name in opening:
        text = (build.MANUSCRIPT / name).read_text()
        match = re.fullmatch(
            r"# [^\n]+\n\n!\[.+\]\(\.\./figures/([^/)]+)\)\{#fig:[a-z_]+\}\n", text
        )
        assert match
        paths.append(match[1])
    assert len(paths) == len(set(paths)) == 5
    pixels = json.loads((tmp_path / "a" / "opening-rgb.json").read_text())
    assert set(pixels) == set(paths)
    assert len(set(pixels.values())) == len(paths)
    assert cover not in cited
    assert cited | {cover} == set(first["figures"])
    variables = json.loads((tmp_path / "a" / "manuscript-variables.json").read_text())
    assert first["variables"] == len(variables)


@pytest.fixture(scope="module")
def default_figures(book, tmp_path_factory):
    """Every manuscript figure, drawn under matplotlib's default settings."""
    with style.context("default"):
        return build.make_figures(book, tmp_path_factory.mktemp("default-figures"))


def test_no_figure_byte_depends_on_the_callers_matplotlib_settings(
    book, default_figures, foreign_rc, tmp_path
):
    """A matplotlibrc in force where the package runs changes no manuscript figure.

    Every figure the manuscript cites is drawn again under ``foreign_rc`` and compared, PNG
    and SVG, byte for byte with the same figure drawn under matplotlib's defaults.
    """
    with rc_context(foreign_rc):
        drawn = build.make_figures(book, tmp_path)
    assert [path.name for path in drawn] == [path.name for path in default_figures]
    for ours, reference in zip(drawn, default_figures, strict=True):
        for suffix in (".png", ".svg"):
            assert (
                ours.with_suffix(suffix).read_bytes() == reference.with_suffix(suffix).read_bytes()
            ), ours.with_suffix(suffix).name


def documented_claim_statuses(path):
    """Status names in the claim-status table of a guide."""
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith("| Status |"))
    statuses = set()
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        statuses.add(line.split("|")[1].strip())
    return statuses


def claim_register_rows():
    """Rows of the main claim register, with their header cells as keys."""
    lines = (ROOT / "docs" / "claims.md").read_text(encoding="utf-8").splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith("## Register"))
    header = None
    rows = []
    for line in lines[start + 1 :]:
        if line.startswith("## "):
            break
        if not line.startswith("|") or line.startswith("|:"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if cells[0] == "Statement":
            header = cells
            assert header == ["Statement", "Status", "Scope", "Where"]
            continue
        assert header is not None and len(cells) == len(header), line
        rows.append(dict(zip(header, cells, strict=True)))
    assert rows
    return rows


def test_claim_ledger_points_at_real_evidence(book):
    """Every claim names a documented status, existing files and an existing instance check."""
    claims = yaml.safe_load((ROOT / "data" / "claim_ledger.yaml").read_text())["claims"]
    statuses = documented_claim_statuses(ROOT / "docs" / "claims.md")
    assert statuses == documented_claim_statuses(ROOT / "README.md")
    assert "proposition" in statuses
    checks = {check["id"] for check in book["enumeration"]}
    assert len({claim["claim_id"] for claim in claims}) == len(claims) > 0
    for claim in claims:
        assert claim["status"] in statuses
        assert all((ROOT / path).is_file() for path in claim["evidence"])
        if "instance_check" in claim:
            assert claim["instance_check"] in checks


def test_claim_register_statuses_and_propositions_match_the_ledger():
    statuses = documented_claim_statuses(ROOT / "docs" / "claims.md")
    claims = yaml.safe_load((ROOT / "data" / "claim_ledger.yaml").read_text())["claims"]
    register_propositions = set()
    for row in claim_register_rows():
        labels = [label.strip() for label in row["Status"].split(";")]
        assert labels and all(label in statuses for label in labels), row
        if "proposition" in labels:
            found = re.findall(r"prop:[a-z][a-z0-9_]*", row["Scope"])
            assert len(found) == 1, row
            register_propositions.add(found[0])
    assert register_propositions == {
        "prop:hardcode",
        "prop:tying",
        "prop:termdefined",
        "prop:inversion",
        "prop:evaluation",
    }
    ledger_propositions = {
        claim["claim_id"]: claim for claim in claims if claim["status"] == "proposition"
    }
    assert len(ledger_propositions) == len(register_propositions)
    ledger_labels = set()
    for claim in ledger_propositions.values():
        found = re.findall(r"prop:[a-z][a-z0-9_]*", claim["source"])
        assert len(found) == 1, claim
        ledger_labels.add(found[0])
    assert ledger_labels == register_propositions


def manuscript_status_definitions():
    """The status bullets of the manuscript introduction, keyed by documented status name."""
    intro = (build.MANUSCRIPT / "01_introduction.md").read_text(encoding="utf-8")
    bullets = re.findall(r"^- \*\*([^*]+)\.\*\* (.+)$", intro, flags=re.MULTILINE)
    return {name.strip().lower().replace(" ", "-"): text.strip() for name, text in bullets}


def test_manuscript_status_declaration_matches_the_documented_statuses():
    statuses = documented_claim_statuses(ROOT / "docs" / "claims.md")
    assert statuses == {
        "cited",
        "instance-checked",
        "lean-checked",
        "lean-checked-upstream",
        "proposition",
        "analogy",
    }
    definitions = manuscript_status_definitions()
    assert set(definitions) == statuses
    assert all(definition for definition in definitions.values())
    proposition = definitions["proposition"].lower()
    assert "statement proved by hand in the manuscript" in proposition
    assert "proof in the text" in proposition
    assert "instance checks are kept distinct" in proposition
    intro = (build.MANUSCRIPT / "01_introduction.md").read_text(encoding="utf-8")
    abstract = (build.MANUSCRIPT / "00_abstract.md").read_text(encoding="utf-8")
    assert "Every claim in this paper has one of six statuses." in intro
    assert "one of six statuses" in abstract and "proposition" in abstract
    for path in sorted(build.MANUSCRIPT.glob("*.md")):
        assert "five statuses" not in path.read_text(encoding="utf-8").lower(), path.name


def test_manuscript_proposition_labels_match_the_claim_ledger():
    claims = yaml.safe_load((ROOT / "data" / "claim_ledger.yaml").read_text())["claims"]
    expected = {}
    for claim in claims:
        if claim["status"] != "proposition":
            continue
        labels = re.findall(r"prop:[a-z][a-z0-9_]*", claim["source"])
        assert len(labels) == 1, claim
        expected[labels[0]] = Path(claim["source"].split(",")[0].strip()).name
    sections = {path.name: path.read_text(encoding="utf-8") for path in build.manuscript_sections()}
    text = "\n".join(sections.values())
    blocks = re.findall(r"^::: \{\.proposition #(prop:[a-z][a-z0-9_]*)\b", text, flags=re.MULTILINE)
    assert blocks and len(blocks) == len(set(blocks))
    assert set(blocks) == set(expected)
    assert len(re.findall(r"^::: \{\.proposition\b", text, flags=re.MULTILINE)) == len(blocks)
    assert set(re.findall(r"#(prop:[a-z][a-z0-9_]*)", text)) == set(blocks)
    for label, filename in expected.items():
        assert f"#{label}" in sections[filename]


def test_experiment_plan_matches_the_manuscript():
    plan = yaml.safe_load((ROOT / "experiment_plan.yaml").read_text())
    text = "\n".join(path.read_text(encoding="utf-8") for path in build.manuscript_sections())
    labels = set(re.findall(r"#((?:fig|tbl):[a-z_]+)", text))
    assert set(plan["expected_figures"]) == {label for label in labels if label.startswith("fig:")}
    assert set(plan["expected_tables"]) == {label for label in labels if label.startswith("tbl:")}


def test_every_folder_has_its_guides():
    for folder in (
        "",
        "src/categorical_gnn",
        "tests",
        "scripts",
        "docs/manuscript",
        "docs",
        "models",
        "models/tied",
        "models/factorized",
        "models/indexed",
        "src",
        "src/categorical_gnn/data",
        "data",
        "lean",
        "lean/CategoricalGnn",
        ".github/workflows",
    ):
        for guide in ("README.md", "AGENTS.md"):
            assert (ROOT / folder / guide).is_file(), f"{folder or '.'} lacks {guide}"
