"""Reproducible local attestation records: generation, serialization and verification."""

import json
from hashlib import sha256
from pathlib import Path

import pytest

from categorical_gnn import attestation
from categorical_gnn.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_build_and_verify_attestation_binds_git_lean_and_corpus(tmp_path):
    gate_log = tmp_path / "gate.log"
    gate_log.write_text("Gate passed.\n", encoding="utf-8")
    lake_log = tmp_path / "lake-build.log"
    lake_log.write_text("Build completed successfully (6339 jobs).\n", encoding="utf-8")
    ledger = tmp_path / "ledger.json"
    ledger.write_text("{}\n", encoding="utf-8")
    render = tmp_path / "render.json"
    render.write_text("{}\n", encoding="utf-8")

    record = attestation.build_attestation(
        root=ROOT,
        gate_exit_code=0,
        gate_log=gate_log,
        tests_passed=1493,
        coverage_percent=98.5,
        lean_build_log=lake_log,
        lean_audit_output=ROOT / "lean" / "audit-output.txt",
        ledger_path=ledger,
        render_report_path=render,
    )
    assert record["schema_version"] == attestation.ATTESTATION_SCHEMA_VERSION
    assert len(record["git"]["commit"]) == 40 and len(record["git"]["tree"]) == 40
    assert record["gate"]["passed"] is True and record["gate"]["tests_passed"] == 1493
    assert record["gate"]["coverage_percent"] == 98.5
    assert record["lean"]["fast_gate_receipt_verified"] is True
    assert record["lean"]["fresh_lean_build"]["recorded"] is True
    assert record["lean"]["fresh_lean_build"]["build_completed"] is True
    assert record["lean"]["fresh_lean_build"]["build_had_warnings"] is False
    assert record["lean"]["fresh_lean_build"]["audit_matches_committed"] is True
    assert len(record["corpus"]["models"]) >= 5
    assert len(record["corpus"]["factorized"]) == 3
    assert set(record["corpus"]["indexed"]) == {"lamp_modes.md", "sensor_warmup.md"}
    assert {"00_abstract.md", "config.yaml", "references.bib"} <= set(
        record["corpus"]["manuscript"]
    )
    assert "ledger_sha256" in record["artifacts"]
    assert "render_report_sha256" in record["artifacts"]
    assert (
        attestation.verify_attestation(
            record,
            root=ROOT,
            gate_log=gate_log,
            lean_build_log=lake_log,
            lean_audit_output=ROOT / "lean" / "audit-output.txt",
            ledger_path=ledger,
            render_report_path=render,
        )
        == []
    )

    out = attestation.write_attestation(record, tmp_path / "att.json")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded == record
    assert attestation.serialize_attestation(record) == out.read_text(encoding="utf-8")


@pytest.mark.parametrize("value", [None, False, 0, "invalid", []])
def test_verify_attestation_requires_an_object(value):
    assert attestation.verify_attestation(value) == ["attestation is not a mapping"]


def test_verify_attestation_reports_each_malformed_section():
    record = attestation.build_attestation(root=ROOT, gate_exit_code=0)
    record.update(git="invalid", gate=[], lean=None)
    problems = attestation.verify_attestation(record, root=ROOT)
    for section in ("git", "gate", "lean"):
        assert f"{section} is not a mapping" in problems


def test_verify_attestation_rejects_malformed_fresh_build():
    record = attestation.build_attestation(root=ROOT, gate_exit_code=0)
    record["lean"]["fresh_lean_build"] = False
    assert attestation.verify_attestation(record, root=ROOT) == [
        "lean.fresh_lean_build is not a mapping"
    ]


def test_cli_attest_rejects_non_object_json(tmp_path, capsys):
    target = tmp_path / "attestation.json"
    target.write_text("[]", encoding="utf-8")
    assert main(["attest", "--verify", str(target)]) == 1
    assert "attestation is not a mapping" in capsys.readouterr().out


def test_verify_attestation_catches_every_kind_of_mismatch(tmp_path):
    lake_log = tmp_path / "lake-warn.log"
    lake_log.write_text(
        "warning: unused variable\nBuild completed successfully.\n", encoding="utf-8"
    )
    bad_audit = tmp_path / "bad-audit.txt"
    bad_audit.write_text("different\n", encoding="utf-8")

    base = attestation.build_attestation(
        root=ROOT,
        gate_exit_code=1,
        lean_build_log=lake_log,
        lean_audit_output=bad_audit,
    )
    base["schema_version"] = 99
    base["git"]["commit"] = "0" * 40
    base["git"]["tree"] = "1" * 40
    base["lean"]["receipt_sha256"] = "2" * 64
    base["lean"]["audit_output_sha256"] = "3" * 64
    base["lean"]["forbidden_token_total"] = 1
    base["corpus"]["models"] = {}

    problems = attestation.verify_attestation(base, root=ROOT)
    for fragment in (
        "schema_version",
        "commit mismatch",
        "tree mismatch",
        "gate did not pass",
        "build-receipt.json",
        "audit-output.txt",
        "forbidden tokens",
        "fresh Lean build",
        "fresh Lean audit",
        "corpus",
    ):
        assert any(fragment in problem for problem in problems), fragment


def test_verify_attestation_requires_paths_for_claimed_digests(tmp_path):
    gate_log = tmp_path / "gate.log"
    gate_log.write_text("Gate passed.\n", encoding="utf-8")
    ledger = tmp_path / "ledger.json"
    ledger.write_text("{}\n", encoding="utf-8")
    render = tmp_path / "render.json"
    render.write_text("{}\n", encoding="utf-8")
    record = attestation.build_attestation(
        root=ROOT,
        gate_exit_code=0,
        gate_log=gate_log,
        ledger_path=ledger,
        render_report_path=render,
    )
    problems = attestation.verify_attestation(record, root=ROOT)
    assert any("gate.log_sha256" in p and "gate_log" in p for p in problems)
    assert any("artifacts.ledger_sha256" in p and "ledger_path" in p for p in problems)
    changed = tmp_path / "changed.json"
    changed.write_text('{"changed": true}\n', encoding="utf-8")
    problems = attestation.verify_attestation(
        record,
        root=ROOT,
        gate_log=gate_log,
        ledger_path=changed,
        render_report_path=render,
    )
    assert any("artifacts.ledger_sha256 differs from attested digest" in p for p in problems)


def test_verify_attestation_catches_worktree_and_environment_mismatch():
    record = attestation.build_attestation(root=ROOT, gate_exit_code=0)
    assert attestation.verify_attestation(record, root=ROOT) == []
    dirty = json.loads(json.dumps(record))
    dirty["git"]["status_lines"] = [*record["git"]["status_lines"], " M unexpected.md"]
    dirty["git"]["clean"] = True
    problems = attestation.verify_attestation(dirty, root=ROOT)
    assert any("git.clean disagrees with git.status_lines" in p for p in problems)
    assert any("worktree status differs from attested record" in p for p in problems)
    wrong_env = json.loads(json.dumps(record))
    wrong_env["environment"]["pins"]["gnn"]["commit"] = "0" * 40
    wrong_env["environment"]["python_version"] = "0.0.0"
    problems = attestation.verify_attestation(wrong_env, root=ROOT)
    assert any("environment pins differ from current runtime pins" in p for p in problems)
    assert any("environment python_version mismatch" in p for p in problems)


def test_verify_attestation_catches_manuscript_and_artifact_digest_mismatch(tmp_path):
    ledger = tmp_path / "ledger.json"
    ledger.write_text("{}\n", encoding="utf-8")
    render = tmp_path / "render.json"
    render.write_text("{}\n", encoding="utf-8")
    record = attestation.build_attestation(
        root=ROOT,
        gate_exit_code=0,
        ledger_path=ledger,
        render_report_path=render,
    )
    record["corpus"]["manuscript"]["00_abstract.md"] = "0" * 64
    problems = attestation.verify_attestation(
        record, root=ROOT, ledger_path=ledger, render_report_path=render
    )
    assert any("manuscript" in problem for problem in problems)
    record = attestation.build_attestation(
        root=ROOT,
        gate_exit_code=0,
        ledger_path=ledger,
        render_report_path=render,
    )
    changed = tmp_path / "changed.json"
    changed.write_text('{"changed": true}\n', encoding="utf-8")
    problems = attestation.verify_attestation(
        record,
        root=ROOT,
        ledger_path=changed,
        render_report_path=render,
    )
    assert any("artifacts.ledger_sha256 differs from attested digest" in p for p in problems)


def test_attestation_errors_for_missing_inputs_and_non_git_root(tmp_path):
    with pytest.raises(attestation.AttestationError, match="no file"):
        attestation.file_sha256(tmp_path / "missing.txt")
    with pytest.raises(attestation.AttestationError, match="no directory"):
        attestation.directory_digests(tmp_path / "missing_dir")
    with pytest.raises(attestation.AttestationError, match="gate_tier"):
        attestation.build_attestation(root=ROOT, gate_tier="invalid")
    with pytest.raises(attestation.AttestationError, match="gate_exit_code is required"):
        attestation.build_attestation(root=ROOT)
    with pytest.raises(attestation.AttestationError, match="git rev-parse"):
        attestation.git_state(tmp_path / "not-a-git-directory")
    assert attestation._package_version("no-such-distribution-xyz") == "unknown"


def test_cli_attest_writes_and_verifies_an_attestation(tmp_path, capsys):
    target = tmp_path / "local-attestation.json"
    code = main(
        [
            "attest",
            "--output",
            str(target),
            "--gate-exit-code",
            "0",
            "--tests",
            "1493",
            "--coverage",
            "98.1",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0 and target.is_file() and "wrote " in out

    code = main(["attest", "--verify", str(target)])
    out = capsys.readouterr().out
    assert code == 0 and "0 problems" in out

    data = json.loads(target.read_text(encoding="utf-8"))
    data["gate"]["exit_code"] = 1
    data["gate"]["passed"] = False
    target.write_text(json.dumps(data), encoding="utf-8")
    code = main(["attest", "--verify", str(target)])
    out = capsys.readouterr().out
    assert code == 1 and "gate did not pass" in out


def test_cli_attest_verifies_claimed_artifact_paths(tmp_path, capsys):
    ledger = tmp_path / "ledger.json"
    ledger.write_text("{}\n", encoding="utf-8")
    target = tmp_path / "attestation.json"
    code = main(
        [
            "attest",
            "--output",
            str(target),
            "--gate-exit-code",
            "0",
            "--ledger",
            str(ledger),
        ]
    )
    assert code == 0
    capsys.readouterr()
    code = main(["attest", "--verify", str(target)])
    out = capsys.readouterr().out
    assert code == 1 and "requires ledger_path" in out
    code = main(["attest", "--verify", str(target), "--ledger", str(ledger)])
    out = capsys.readouterr().out
    assert code == 0 and "0 problems" in out


def test_cli_attest_requires_the_gate_exit_code(tmp_path, capsys):
    target = tmp_path / "attestation.json"
    code = main(["attest", "--output", str(target)])
    assert code == 2
    assert "gate-exit-code" in capsys.readouterr().err
    assert not target.exists()


def test_verify_rejects_inconsistent_gate_metadata():
    record = attestation.build_attestation(root=ROOT, gate_exit_code=0)
    record["gate"]["passed"] = False
    record["gate"]["log_sha256"] = "not-a-digest"
    record["gate"]["tests_passed"] = -1
    record["gate"]["coverage_percent"] = 140

    problems = attestation.verify_attestation(record, root=ROOT)
    assert any("exit_code" in problem for problem in problems)
    assert any("log_sha256" in problem for problem in problems)
    assert any("tests_passed" in problem for problem in problems)
    assert any("coverage_percent" in problem for problem in problems)


@pytest.mark.parametrize(
    ("log", "field", "forged"),
    [
        ("error: build failed\n", "build_completed", True),
        ("Build completed successfully.\nerror: build failed\n", "build_completed", True),
        ("error: build failed\nBuild completed successfully.\n", "build_completed", True),
        ("Build completed successfully.\nCompiling\n", "build_completed", True),
        ("not Build completed successfully.\n", "build_completed", True),
        (
            "WARNING: unused variable\nCompiling\nBuild completed successfully.\n",
            "build_had_warnings",
            False,
        ),
        ("Build completed successfully.\n", "build_final_lines", ["different output"]),
    ],
)
def test_fresh_build_claims_must_match_the_supplied_log(tmp_path, log, field, forged):
    path = tmp_path / "lake-build.log"
    path.write_text(log, encoding="utf-8")
    record = attestation.build_attestation(root=ROOT, gate_exit_code=0, lean_build_log=path)
    fresh = record["lean"]["fresh_lean_build"]
    assert fresh[field] != forged
    fresh[field] = forged
    problems = attestation.verify_attestation(record, root=ROOT, lean_build_log=path)
    assert any(f"{field} differs from the supplied build log" in problem for problem in problems)


def test_digest_bound_build_log_must_be_readable_as_text(tmp_path):
    path = tmp_path / "lake-build.log"
    path.write_text("Build completed successfully.\n", encoding="utf-8")
    record = attestation.build_attestation(root=ROOT, gate_exit_code=0, lean_build_log=path)
    path.write_bytes(b"\xff")
    record["lean"]["fresh_lean_build"]["build_log_sha256"] = sha256(b"\xff").hexdigest()
    problems = attestation.verify_attestation(record, root=ROOT, lean_build_log=path)
    assert "fresh Lean build log is not valid UTF-8" in problems


def test_recorded_fresh_lean_requires_evidence():
    record = attestation.build_attestation(root=ROOT, gate_exit_code=0)
    record["lean"]["fresh_lean_build"] = {"recorded": True}
    assert any("recorded disagrees" in p for p in attestation.verify_attestation(record, root=ROOT))


@pytest.mark.parametrize("kind", ["audit", "build"])
def test_partial_fresh_evidence_is_allowed_but_must_be_consistent(tmp_path, kind):
    if kind == "audit":
        evidence = {"lean_audit_output": ROOT / "lean" / "audit-output.txt"}
    else:
        path = tmp_path / "build.log"
        path.write_text("Build completed successfully.\n", encoding="utf-8")
        evidence = {"lean_build_log": path}
    record = attestation.build_attestation(root=ROOT, gate_exit_code=0, **evidence)
    assert not attestation.verify_attestation(record, root=ROOT, **evidence)
    fresh = record["lean"]["fresh_lean_build"]
    orphan = "build_completed" if kind == "audit" else "audit_matches_committed"
    fresh[orphan] = False
    assert any(
        "status has no" in problem
        for problem in attestation.verify_attestation(record, root=ROOT, **evidence)
    )
    del fresh[orphan]
    del fresh["audit_matches_committed" if kind == "audit" else "build_completed"]
    assert any(
        "fresh Lean" in problem
        for problem in attestation.verify_attestation(record, root=ROOT, **evidence)
    )
