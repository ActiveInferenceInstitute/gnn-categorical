"""The command line, driven through ``main`` with real models and real files."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from categorical_gnn.cli import main
from categorical_gnn.gnn_canonical import canonical_report
from categorical_gnn.gnn_io import load
from categorical_gnn.ledger import manuscript_variables, read_ledger

ROOT = Path(__file__).resolve().parents[1]
NAMES = sorted(p.stem for p in (ROOT / "models").glob("*.md") if p.stem not in {"README", "AGENTS"})


def fits_action_outer(name):
    """Whether the model's three-axis B, read per action, has the shape of the model."""
    from categorical_gnn.generative import dimensions

    tensors = load(name).tensors
    b = tensors.get("B")
    if b is None or len(dimensions(b)) != 3:
        return False
    actions, nexts, previous = dimensions(b)
    states = dimensions(tensors["A"])[1]
    return nexts == previous == states and ("E" not in tensors or len(tensors["E"]) == actions)


def run(capsys, *argv):
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def assert_clean_error(code, out, err):
    assert code == 2 and out == ""
    assert err.startswith("categorical-gnn: error: ") and err.count("\n") == 1
    assert "Traceback" not in err


def test_models_lists_every_repository_model(capsys):
    code, out, err = run(capsys, "models")
    assert code == 0 and err == ""
    rows = [line.split("\t") for line in out.splitlines()]
    assert [r[0] for r in rows] == NAMES
    assert rows[0][1:] == ["Active Inference POMDP Agent", "ActInfPOMDP"]


def test_analyze_reports_all_models_by_default(capsys):
    code, out, err = run(capsys, "analyze")
    assert code == 0 and err == ""
    for title in (
        "Active Inference POMDP Agent",
        "Hidden Markov Model Baseline",
        "Simple MDP Agent",
    ):
        assert title in out
    # three arithmetics per model, and again for each model with an action-outer reading
    assert out.count("predicted outcome law") == 3 * len(NAMES) + 3 * sum(
        map(fits_action_outer, NAMES)
    )


def test_analyze_chooses_models_by_name_and_by_path(capsys, tmp_path):
    copy = tmp_path / "copied_chain.md"
    copy.write_bytes((ROOT / "models" / "markov_chain.md").read_bytes())
    code, out, err = run(capsys, "analyze", "static_perception", str(copy))
    assert code == 0 and err == ""
    assert out.count("sha256") == 2 and "Static Perception Model" in out
    assert "Simple Markov Chain" in out and "Hidden Markov" not in out


def test_analyze_json_matches_the_text_facts(capsys):
    code, out, _ = run(capsys, "analyze", "--json", "markov_chain", "hmm_baseline")
    assert code == 0
    data = json.loads(out)
    assert [d["file"] for d in data] == ["markov_chain.md", "hmm_baseline.md"]
    chain = data[0]
    assert chain["shape"]["sizes"] == {"O": 3, "S": 3}
    assert [r["key"] for r in chain["results"]] == ["float64", "float64_tol", "rationals"]
    assert [r["stochastic_model"] for r in chain["results"]] == [False, True, True]
    assert out == json.dumps(data, indent=2, sort_keys=True) + "\n"


def test_check_passes_and_reports_a_failing_stochastic_theory_as_a_result(capsys):
    code, out, err = run(capsys, "check")
    assert code == 0 and err == ""
    assert "16 of 16 enumeration checks passed; 0 fixing failures" in out
    assert out.count("PASS ") == 16 + 3 * len(NAMES) and "FAIL" not in out
    assert "actinf_pomdp_agent / float64: architecture model True" in out
    assert "stochastic theory fails (reported, not an error)" in out


def test_check_slow_runs_and_persists_the_opt_in_tier(capsys):
    from categorical_gnn.analysis import SLOW_CHECKS_PATH, inversion_source_sha256

    before = SLOW_CHECKS_PATH.read_bytes()
    code, out, err = run(capsys, "check", "--slow")
    assert code == 0 and err == ""
    assert "17 of 17 enumeration checks passed; 0 fixing failures" in out
    assert "PASS factorized_inversion_slow" in out
    assert SLOW_CHECKS_PATH.read_bytes() == before
    persisted = json.loads(SLOW_CHECKS_PATH.read_text(encoding="utf-8"))
    assert persisted["source_sha256"] == inversion_source_sha256()
    assert all(c["passed"] for c in persisted["checks"])


def test_ledger_writes_a_deterministic_file(capsys, tmp_path):
    target = tmp_path / "out" / "ledger.json"
    code, out, err = run(capsys, "ledger", "--output", str(target))
    assert code == 0 and err == ""
    assert out == (
        f"wrote {target}: {len(NAMES)} models, 3 factorized models, "
        "16 enumeration checks (16 passed)\n"
    )
    first = target.read_bytes()
    code, _, _ = run(capsys, "ledger", "--output", str(target))
    assert code == 0 and target.read_bytes() == first
    assert read_ledger(target)["totals"]["models"] == len(NAMES)


def test_ledger_can_read_another_models_directory(capsys, tmp_path):
    directory = tmp_path / "gnn"
    directory.mkdir()
    source = ROOT / "models" / "static_perception.md"
    (directory / source.name).write_bytes(source.read_bytes())
    target = tmp_path / "ledger.json"
    code, out, _ = run(capsys, "ledger", "--output", str(target), "--models-dir", str(directory))
    assert code == 0 and "1 models, 0 factorized models" in out
    assert [m["path"] for m in read_ledger(target)["models"]] == ["gnn/static_perception.md"]


def test_variables_come_from_a_ledger_file_or_a_fresh_build(capsys, tmp_path):
    target = tmp_path / "ledger.json"
    run(capsys, "ledger", "--output", str(target))
    code, out, err = run(capsys, "variables", "--ledger", str(target))
    assert code == 0 and err == ""
    printed = json.loads(out)
    assert printed == manuscript_variables(read_ledger(target))
    assert printed["MODEL_COUNT"] == str(len(NAMES)) and all(
        re.fullmatch(r"[A-Z][A-Z0-9_]*", k) for k in printed
    )
    code, fresh, _ = run(capsys, "variables")
    assert code == 0 and json.loads(fresh) == printed


def test_scan_finds_typed_numerals_and_exits_one(capsys, tmp_path):
    draft = tmp_path / "draft.md"
    draft.write_text("We tested {{MODEL_COUNT}} models.\n\nWe tested 5 more, see `x = 3`.\n")
    code, out, err = run(capsys, "scan", str(draft))
    assert code == 1 and err == ""
    assert out == f"{draft}:3: 5\n1 typed numerals in 1 files\n"


def test_scan_passes_clean_files_and_honors_allow(capsys, tmp_path):
    clean = tmp_path / "clean.md"
    clean.write_text("{{MODEL_COUNT}} models, see [@pugh2026].\n")
    cited = tmp_path / "cited.md"
    cited.write_text("This follows arXiv:2604.15100.\n")
    code, out, _ = run(capsys, "scan", str(clean))
    assert code == 0 and out == "0 typed numerals in 1 files\n"
    code, out, _ = run(capsys, "scan", str(clean), str(cited))
    assert code == 1 and f"{cited}:1: 2604.15100" in out
    code, out, _ = run(capsys, "scan", "--allow", "2604.15100", str(clean), str(cited))
    assert code == 0 and out == "0 typed numerals in 2 files\n"


def test_a_models_directory_without_models_is_an_error_not_an_empty_ledger(capsys, tmp_path):
    (tmp_path / "README.md").write_text("# no models\n", encoding="utf-8")
    target = tmp_path / "ledger.json"
    for directory in (tmp_path, tmp_path / "missing"):
        argv = ["ledger", "--output", str(target), "--models-dir", str(directory)]
        assert_clean_error(*run(capsys, *argv))
    assert not target.exists()


@pytest.mark.parametrize(
    "argv",
    [
        ["analyze", "no_such_model"],
        ["ledger", "--output", "{file}/x/ledger.json"],
        ["variables", "--ledger", "{missing}/ledger.json"],
        ["scan", "{missing}/draft.md"],
    ],
)
def test_expected_failures_print_one_line_and_exit_two(capsys, tmp_path, argv):
    # Every path is inside tmp_path. No user, root included, can create a directory
    # below a regular file, so the ledger cannot be written whatever the privileges.
    blocker = tmp_path / "file"
    blocker.write_text("a regular file\n", encoding="utf-8")
    paths = {"file": blocker, "missing": tmp_path / "missing"}
    assert_clean_error(*run(capsys, *(arg.format_map(paths) for arg in argv)))
    assert [p.name for p in tmp_path.iterdir()] == ["file"] and blocker.is_file()


def test_a_malformed_ledger_and_an_unreadable_directory_exit_two(capsys, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    assert_clean_error(*run(capsys, "variables", "--ledger", str(bad)))
    assert_clean_error(*run(capsys, "scan", str(tmp_path)))
    broken = tmp_path / "broken.md"
    broken.write_text("# not a GNN file\n", encoding="utf-8")
    assert_clean_error(*run(capsys, "analyze", str(broken)))


@pytest.mark.parametrize(
    "argv", [[], ["no_such_command"], ["analyze", "--nope"], ["ledger"], ["scan"]]
)
def test_usage_errors_exit_two_without_a_traceback(capsys, argv):
    assert_clean_error(*run(capsys, *argv))


def test_help_exits_zero(capsys):
    code, out, err = run(capsys, "--help")
    assert code == 0 and "analyze" in out and err == ""
    code, out, _ = run(capsys, "scan", "--help")
    assert code == 0 and "--allow" in out


def test_the_module_entry_point_runs():
    done = subprocess.run(
        [sys.executable, "-m", "categorical_gnn", "models"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert done.returncode == 0 and done.stdout.startswith("actinf_pomdp_agent\t")
    failed = subprocess.run(
        [sys.executable, "-m", "categorical_gnn", "analyze", "nope"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert failed.returncode == 2 and failed.stderr.startswith("categorical-gnn: error: ")


def test_theory_command_prints_each_format(capsys):
    assert main(["theory", "markov_chain"]) == 0
    text = capsys.readouterr().out
    assert "unit (3)" in text and "sequents" in text
    assert main(["theory", "markov_chain", "--format", "markdown", "--limit", "1"]) == 0
    assert capsys.readouterr().out.startswith("| family | count | sequents |")
    assert main(["theory", "markov_chain", "--level", "fixed", "--format", "json"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["name"].startswith("Fixed(") and document["sequents"]
    assert (
        main(["theory", "markov_chain", "--level", "architecture", "--arithmetic", "float64"]) == 0
    )
    assert "nonneg" not in capsys.readouterr().out


def test_export_command_round_trips_a_model(tmp_path, capsys):
    target = tmp_path / "out" / "chain.md"
    assert main(["export", "markov_chain", "--output", str(target)]) == 0
    assert "validation passed" in capsys.readouterr().out and target.is_file()
    assert main(["analyze", str(target)]) == 0
    assert main(["export", "no_such_model", "--output", str(target)]) == 2


@pytest.mark.parametrize("name", ("two_state_bistable", "actinf_pomdp_agent"))
def test_export_preserves_explicit_and_inferred_transition_order(name, tmp_path, capsys):
    target = tmp_path / f"{name}.md"
    before = canonical_report(load(name))
    assert before.b_source_order is not None
    assert before.b_source_order.startswith("action_")
    assert main(["export", name, "--output", str(target)]) == 0
    assert "validation passed" in capsys.readouterr().out

    after = canonical_report(load(target))
    assert after.builder_error is None
    assert after.b_source_order == "next_state_previous_state_action"
    assert after.canonical_tensors["B"] == before.canonical_tensors["B"]


def test_canonical_and_lean_commands(capsys):
    assert main(["canonical", "markov_chain", "simple_mdp"]) == 0
    out = capsys.readouterr().out
    assert "markov_chain: builder" in out and "unit as authored True" in out
    assert main(["lean"]) == 0
    assert "0 problems" in capsys.readouterr().out


def test_models_dir_and_outside_checkout_guidance(capsys, tmp_path, monkeypatch):
    subset = tmp_path / "subset"
    subset.mkdir()
    src = ROOT / "models" / "markov_chain.md"
    (subset / src.name).write_bytes(src.read_bytes())

    code, out, err = run(capsys, "models", "--models-dir", str(subset))
    assert code == 0 and err == "" and out.startswith("markov_chain\t")

    code, out, err = run(capsys, "analyze", "--models-dir", str(subset))
    assert code == 0 and err == "" and "Simple Markov Chain" in out

    code, out, err = run(capsys, "analyze", "--models-dir", str(subset), "markov_chain")
    assert code == 0 and err == "" and "Simple Markov Chain" in out

    code, out, err = run(capsys, "canonical", "--models-dir", str(subset))
    assert code == 0 and err == "" and "markov_chain: builder" in out

    # Simulate an installed wheel outside a checkout where default models/ does not exist.
    missing = tmp_path / "no-models-dir"
    monkeypatch.setenv("CATEGORICAL_GNN_MODELS_DIR", str(missing))
    code, out, err = run(capsys, "models")
    assert_clean_error(code, out, err)
    assert "--models-dir" in err and "Apache-2.0" in err

    code, out, err = run(capsys, "analyze")
    assert_clean_error(code, out, err)
    assert "--models-dir" in err

    code, out, err = run(capsys, "analyze", "markov_chain")
    assert_clean_error(code, out, err)
    assert "--models-dir" in err

    # Explicit file paths still work when the default corpus directory is absent.
    code, out, err = run(capsys, "analyze", str(subset / "markov_chain.md"))
    assert code == 0 and err == "" and "Simple Markov Chain" in out

    # Empty existing directory reports no model files.
    empty = tmp_path / "empty"
    empty.mkdir()
    assert_clean_error(*run(capsys, "models", "--models-dir", str(empty)))

    # attest without --output or --verify is a clean usage error.
    assert_clean_error(*run(capsys, "attest"))
