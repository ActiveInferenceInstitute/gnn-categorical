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


def test_routed_fisher_from_authored_probabilities(capsys):
    assert cli.main(["compose-likelihoods", str(EXAMPLE)]) == 0
    result = json.loads(capsys.readouterr().out)["directional_fisher"]
    assert result["claim_status"] == "instance-checked"
    assert result["status"] == "passed"
    # First masses are 1/2 + t, 11/20 + 7t/10 and 53/100 + 21t/50.
    # A binary law with first mass p and slope a has information a²/(p(1-p)).
    assert result["prior"]["direction"] == ["1", "-1"]
    assert result["prior"]["information"] == "4"
    sensor, readout = result["stages"]
    assert sensor["direction"] == ["7/10", "-7/10"]
    assert sensor["information"] == "196/99"
    assert sensor["loss"] == "200/99"
    assert readout["direction"] == result["direct"]["direction"] == ["21/50", "-21/50"]
    assert readout["score"] == result["direct"]["score"] == ["42/53", "-42/47"]
    assert readout["information"] == result["direct"]["information"] == "1764/2491"
    assert readout["loss"] == "313600/246609"
    assert result["direct"]["loss"] == "8200/2491"


def test_prediction_only_manifest_unchanged(tmp_path):
    document, path = local_manifest(tmp_path)
    document.pop("prior_direction")
    path.write_text(json.dumps(document))
    report = composition.check_manifest(path)
    assert report["status"] == "passed"
    assert "directional_fisher" not in report


@pytest.mark.parametrize(
    "bad", [None, "1", ["1"], ["1", "0"], ["1/0", "-1"], [0.1, -0.1], ["1e2", "-100"]]
)
def test_invalid_direction_is_an_input_error(tmp_path, capsys, bad):
    document, path = local_manifest(tmp_path)
    document["prior_direction"] = bad
    path.write_text(json.dumps(document))
    assert cli.main(["compose-likelihoods", str(path)]) == 2
    assert "direction" in capsys.readouterr().err
