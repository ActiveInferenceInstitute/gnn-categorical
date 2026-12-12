import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from categorical_gnn import native_lean_gate as gate

LEAN = Path(__file__).resolve().parents[1] / "lean"


def test_candidate_reads_committed_project_inputs(tmp_path):
    repo = tmp_path / "repository"
    subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
    (repo / "lean").mkdir()
    for name in ("lean-toolchain", "lake-manifest.json", "audit-output.txt"):
        shutil.copyfile(LEAN / name, repo / "lean" / name)
    subprocess.run(["git", "add", "lean"], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Gate test",
            "-c",
            "user.email=gate@example.com",
            "commit",
            "-qm",
            "Record the project inputs",
        ],
        cwd=repo,
        check=True,
    )
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    (repo / "lean/audit-output.txt").write_bytes(b"")
    evidence = gate.candidate(repo, revision)
    assert evidence["commit"] == revision
    assert (
        evidence["retained_audit_sha256"]
        == hashlib.sha256((LEAN / "audit-output.txt").read_bytes()).hexdigest()
    )
    assert evidence["lean_toolchain"] == (LEAN / "lean-toolchain").read_text().strip()
    manifest = json.loads((LEAN / "lake-manifest.json").read_bytes())
    assert evidence["package_commits"] == {p["name"]: p["rev"] for p in manifest["packages"]}
    with pytest.raises(ValueError, match="full Git commit SHA"):
        gate.candidate(repo, "HEAD")
    assert (
        gate.main(
            [
                "verify",
                "--repo",
                str(repo),
                "--revision",
                revision,
                "--evidence",
                str(tmp_path / "absent"),
            ]
        )
        == 1
    )


def test_retained_build_output_and_audit_bytes():
    retained = json.loads((LEAN / "build-receipt.json").read_bytes())
    audit = (LEAN / "audit-output.txt").read_bytes()
    checksum = retained["files"]["audit-output.txt"]
    completion = "\n".join(retained["lake_build_final_lines"])
    gate.check_build_and_audit(completion, audit, checksum)
    with pytest.raises(ValueError, match="live audit differs"):
        gate.check_build_and_audit(completion, audit + b"\n", checksum)
    with pytest.raises(ValueError, match="lacks a successful completion"):
        gate.check_build_and_audit("", audit, checksum)


def test_genuine_native_evidence_rejects_a_changed_audit_byte(tmp_path):
    location = os.environ.get("CGNN_NATIVE_EVIDENCE")
    if not location:
        pytest.skip("set CGNN_NATIVE_EVIDENCE to a genuine native run for this checkout's commit")
    repo = LEAN.parent
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    expected = gate.candidate(repo, revision)
    evidence = Path(location)
    gate.verify(evidence, expected)
    changed = tmp_path / "changed"
    shutil.copytree(evidence, changed)
    with (changed / "audit-output.txt").open("ab") as output:
        output.write(b"\n")
    with pytest.raises(ValueError, match="digest mismatch"):
        gate.verify(changed, expected)
    with pytest.raises(ValueError, match="live audit differs"):
        gate.verify_logs(changed, expected)


def test_capture_preserves_diagnostics_and_exit_codes(tmp_path):
    output = tmp_path / "stdout.txt"
    errors = tmp_path / "stderr.txt"
    command = [
        sys.executable,
        "-c",
        "import sys; print('stdout'); print('stderr', file=sys.stderr)",
    ]
    gate.capture(command, tmp_path, output, errors=errors)
    assert output.read_text() == "stdout\n"
    assert errors.read_text() == "stderr\n"
    failed = [sys.executable, "-c", "print('failure'); raise SystemExit(4)"]
    with pytest.raises(ValueError, match="exited 4"):
        gate.capture(failed, tmp_path, output)
    assert output.read_text() == "failure\n"
