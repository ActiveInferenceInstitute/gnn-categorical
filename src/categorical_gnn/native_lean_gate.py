"""Build and audit an immutable Categorical GNN Git commit on Linux."""

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TypedDict

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "categorical-gnn-native-lean-gate/v1"
EVIDENCE_FILES = (
    "lean-version.txt",
    "lake-version.txt",
    "cache.txt",
    "lake-build.txt",
    "audit-output.txt",
    "audit-stderr.txt",
    "package-commits.json",
    "CategoricalGnn.olean",
)


class Candidate(TypedDict):
    commit: str
    tree: str
    lean_tree: str
    lean_toolchain: str
    lake_manifest_sha256: str
    retained_audit_sha256: str
    package_commits: dict[str, str]


def require(test: object, message: str) -> None:
    if not test:
        raise ValueError(message)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git(repo: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(repo), *args])


def git_object(repo: Path, spec: str) -> str:
    return git(repo, "rev-parse", "--verify", spec).decode().strip()


def candidate(repo: Path, revision: str) -> Candidate:
    require(re.fullmatch(r"[0-9a-f]{40}", revision), "pass the immutable, full Git commit SHA")
    require(git_object(repo, f"{revision}^{{commit}}") == revision, "expected a Git commit")
    tree = git_object(repo, f"{revision}^{{tree}}")
    lean_tree = git_object(repo, f"{revision}:lean")
    toolchain = git(repo, "show", f"{revision}:lean/lean-toolchain").decode().strip()
    manifest = git(repo, "show", f"{revision}:lean/lake-manifest.json")
    audit = git(repo, "show", f"{revision}:lean/audit-output.txt")
    packages = {package["name"]: package["rev"] for package in json.loads(manifest)["packages"]}
    return {
        "commit": revision,
        "tree": tree,
        "lean_tree": lean_tree,
        "lean_toolchain": toolchain,
        "lake_manifest_sha256": digest(manifest),
        "retained_audit_sha256": digest(audit),
        "package_commits": packages,
    }


def check_version(path: Path, toolchain: str) -> None:
    release = toolchain.rsplit(":v", 1)[-1]
    version = path.read_text()
    require(
        f"version {release}," in version and "linux" in version, f"expected Lean {release} on Linux"
    )


def hashes(evidence: Path) -> dict[str, str]:
    return {name: digest((evidence / name).read_bytes()) for name in EVIDENCE_FILES}


def check_build_and_audit(build_output: str, audit: bytes, expected_audit_sha256: str) -> None:
    """Check Lake's completion line and the exact scientific audit output."""
    require(
        any(
            re.fullmatch(r"Build completed successfully \([1-9][0-9]* jobs?\)\.", line.strip())
            for line in build_output.splitlines()
        ),
        "Lake build log lacks a successful completion line",
    )
    require(digest(audit) == expected_audit_sha256, "live audit differs from the committed audit")


def verify_logs(evidence: Path, expected: Candidate) -> None:
    check_version(evidence / "lean-version.txt", expected["lean_toolchain"])
    check_build_and_audit(
        (evidence / "lake-build.txt").read_text(),
        (evidence / "audit-output.txt").read_bytes(),
        expected["retained_audit_sha256"],
    )
    require(
        json.loads((evidence / "package-commits.json").read_bytes()) == expected["package_commits"],
        "actual Lake dependency revisions differ from the committed pins",
    )
    require((evidence / "CategoricalGnn.olean").stat().st_size > 0, "missing built Lean module")


def verify(evidence: Path, expected: Candidate) -> None:
    record = json.loads((evidence / "native-lean-gate.json").read_bytes())
    require(
        record.get("schema") == SCHEMA and record.get("status") == "passed",
        "expected completed native Lean evidence",
    )
    require(
        record.get("candidate") == expected,
        "evidence does not match the specified commit and source tree",
    )
    require(record.get("files") == hashes(evidence), "native evidence file digest mismatch")
    verify_logs(evidence, expected)


def capture(command: list[str], cwd: Path, output: Path, *, errors: Path | None = None) -> None:
    with output.open("w", encoding="utf-8") as stdout:
        if errors is None:
            completed = subprocess.run(
                command, cwd=cwd, stdout=stdout, stderr=subprocess.STDOUT, check=False
            )
        else:
            with errors.open("w", encoding="utf-8") as stderr:
                completed = subprocess.run(
                    command, cwd=cwd, stdout=stdout, stderr=stderr, check=False
                )
    require(
        completed.returncode == 0,
        f"{' '.join(command)} exited {completed.returncode}. See {output}",
    )


def run(repo: Path, expected: Candidate, evidence: Path, scratch: Path | None) -> None:
    require(platform.system() == "Linux", "the native gate requires Linux")
    evidence.mkdir()
    with tempfile.TemporaryDirectory(prefix="categorical-lean-", dir=scratch) as tmp:
        checkout = Path(tmp) / "source"
        subprocess.run(
            ["git", "clone", "--quiet", "--shared", "--no-checkout", str(repo), str(checkout)],
            check=True,
        )
        git(checkout, "checkout", "--quiet", "--detach", expected["commit"])
        lean = checkout / "lean"
        capture(["lean", "--version"], lean, evidence / "lean-version.txt")
        check_version(evidence / "lean-version.txt", expected["lean_toolchain"])
        capture(["lake", "--version"], lean, evidence / "lake-version.txt")
        capture(["lake", "exe", "cache", "get"], lean, evidence / "cache.txt")
        project_module = lean / ".lake/build/lib/lean/CategoricalGnn.olean"
        require(not project_module.exists(), "the project's Lean module was already built")
        capture(["lake", "build"], lean, evidence / "lake-build.txt")
        capture(
            ["lake", "env", "lean", "Audit.lean"],
            lean,
            evidence / "audit-output.txt",
            errors=evidence / "audit-stderr.txt",
        )
        packages = {
            name: git_object(lean / ".lake/packages" / name, "HEAD")
            for name in expected["package_commits"]
        }
        (evidence / "package-commits.json").write_text(
            json.dumps(packages, indent=2, sort_keys=True) + "\n"
        )
        require(
            not git(checkout, "status", "--porcelain", "--untracked-files=no"),
            "build changed tracked candidate files",
        )
        (evidence / project_module.name).write_bytes(project_module.read_bytes())

    verify_logs(evidence, expected)
    record = {
        "schema": SCHEMA,
        "status": "passed",
        "candidate": expected,
        "files": hashes(evidence),
    }
    (evidence / "native-lean-gate.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify"))
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument(
        "--scratch", type=Path, help="parent directory for the disposable build checkout"
    )
    args = parser.parse_args(argv)
    try:
        repo = args.repo.resolve(strict=True)
        expected = candidate(repo, args.revision)
        evidence = args.evidence.resolve()
        if args.mode == "run":
            run(repo, expected, evidence, args.scratch)
        verify(evidence, expected)
    except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"native Lean gate: {exc}", file=sys.stderr)
        return 1
    print(f"Verified native Lean build and audit for {expected['commit']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
