"""Exercise the likelihood-chain CLI on the real sourced models used by the example."""

import json
from hashlib import sha256
from pathlib import Path

import pytest

from categorical_gnn import cli, composition

EXAMPLE = Path(__file__).resolve().parents[1] / "docs/examples/likelihood-chain.json"


def local_manifest(tmp_path):
    document = json.loads(EXAMPLE.read_bytes())
    for model in document["models"]:
        model["path"] = str((EXAMPLE.parent / model["path"]).resolve())
    path = tmp_path / "chain.json"
    return document, path


def test_direct_and_staged_match_hand_calculation(capsys):
    assert cli.main(["compose-likelihoods", str(EXAMPLE)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["direct"] == report["staged"] == ["53/100", "47/100"]
    assert report["claim_status"] == "instance-checked"
    assert report["upstream_theorem"]["status"] == "lean-checked-upstream"
    assert report["manifest_sha256"] == sha256(EXAMPLE.read_bytes()).hexdigest()


def test_equal_dimensions_and_reversed_labels(tmp_path, capsys):
    document, path = local_manifest(tmp_path)
    document["models"][1]["states"].reverse()
    path.write_text(json.dumps(document))
    assert cli.main(["compose-likelihoods", str(path)]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "incompatible"


@pytest.mark.parametrize(
    "field,value", [("sha256", "bad"), ("id", "sensor"), ("states", ["s", "s"])]
)
def test_invalid_manifest_is_an_input_error(tmp_path, capsys, field, value):
    document, path = local_manifest(tmp_path)
    document["models"][1][field] = value
    path.write_text(json.dumps(document))
    assert cli.main(["compose-likelihoods", str(path)]) == 2
    assert capsys.readouterr().err


def test_factorized_model_outside_single_kernel_scope(tmp_path):
    document, path = local_manifest(tmp_path)
    source = EXAMPLE.parents[2] / "models/factorized/tmaze_epistemic.md"
    document["models"][0].update(path=str(source), sha256=sha256(source.read_bytes()).hexdigest())
    path.write_text(json.dumps(document))
    assert composition.check_manifest(path)["status"] == "unsupported"


def test_declared_labels_must_match_real_kernel_dimensions(tmp_path):
    document, path = local_manifest(tmp_path)
    document["models"][0]["states"] = ["only-state"]
    path.write_text(json.dumps(document))
    report = composition.check_manifest(path)
    assert report["status"] == "incompatible"
    assert report["instance"] == "sensor"


def test_missing_or_ill_formed_json_is_a_cli_input_error(tmp_path, capsys):
    path = tmp_path / "chain.json"
    for content in (
        "",
        '{"schema":"unknown"}',
        '{"schema":"gnn-categorical-chain/v1","models":[]}',
    ):
        path.write_text(content)
        assert cli.main(["compose-likelihoods", str(path)]) == 2
        assert capsys.readouterr().err
