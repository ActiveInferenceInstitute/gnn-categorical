"""Combined findings, each cross-checked by an independent computation."""

from fractions import Fraction

import pytest

from categorical_gnn import analysis, findings, gnn_io
from categorical_gnn.analysis import model_paths


@pytest.fixture(scope="module")
def book():
    return analysis.build_ledger()


def test_classes_partition_the_models(book):
    classes = findings.classify(book)
    names = [model["name"] for model in book["models"]]
    disjoint = classes["stochastic"] + classes["orientation"] + classes["deficit"]
    assert sorted(disjoint) == sorted(names)
    assert set(classes["rounding"]) <= set(classes["stochastic"])
    assert set(classes["float_only"]) <= set(names)
    # The POMDP exemplar's truncated prior fails in every reading.
    assert "Active Inference POMDP Agent" in classes["deficit"]


def test_the_declared_action_first_model_is_classified_by_its_declared_order(book):
    classes = findings.classify(book)
    assert "Two State Bistable POMDP" in classes["stochastic"]
    assert "Two State Bistable POMDP" not in classes["orientation"]


def test_column_sums_match_a_direct_sum_of_one_column():
    records = findings.column_sum_records(1e-6)
    chain = gnn_io.load("markov_chain")
    column = [row[0] for row in chain.tensors["B"]]
    expected = abs(sum(Fraction(repr(value)) for value in column) - 1)
    found = next(
        r
        for r in records
        if r["model"] == "markov_chain" and r["tensor"] == "B" and r["column"] == "s0"
    )
    assert found["rational_deviation"] == expected == 0
    assert found["float_deviation"] == abs(column[0] + column[1] + column[2] - 1.0) > 0
    kept = findings.deviating(records)
    assert 0 < len(kept) < len(records)
    assert all(
        any(
            r["float_deviation"] or r["rational_deviation"]
            for r in kept
            if r["model"] == k["model"] and r["tensor"] == k["tensor"]
        )
        for k in kept
    )


def test_fibers_cover_every_stochastic_coin_model():
    records = findings.fiber_records()
    # Three laws on two points for each of two columns of A and for D.
    assert sum(record["count"] for record in records) == 3**3
    assert len({record["law"] for record in records}) == len(records)


def test_gnn_canonical_comparison_covers_every_model():
    comparison = findings.canonical_comparison()
    assert len(comparison["models"]) == len(model_paths())
    assert 0 < comparison["stochasticity_tolerance"] < comparison["mass_tolerance"] < 1
    for row in comparison["models"]:
        assert (row["largest_change"] > 0) == bool(row["renormalized"])


def test_the_collision_pair_is_merged_and_separated():
    demo = findings.collision_demo()
    assert demo["indistinguishable"] and demo["left_unit"] and not demo["right_unit"]
    assert demo["merged"] == demo["separated"] == ["A"]
    assert demo["canonical_gap"]["A"] == 0.0


def test_exports_round_trip_and_the_coin_class_is_a_folder_of_models():
    trip = findings.round_trip()
    assert trip["models"] == trip["valid"] == trip["equal"] == len(model_paths())
    exported = findings.exported_class()
    assert (
        exported["members"]
        == exported["files"]
        == exported["valid"]
        == exported["stochastic"]
        == 3**3
    )


def test_tying_counts_are_powers_of_the_arithmetic_size():
    records = findings.tying_records()
    assert records[0]["hypothesis"] == "architecture"
    for record in records:
        assert record["models"] == 2 ** record["dimension"]
    assert all(r["dimension"] < records[0]["dimension"] for r in records[1:])


def test_structural_facts_agree_with_plain_loops():
    facts = findings.structural_facts()
    bandit = gnn_io.load("multi_armed_bandit")
    stored = bandit.tensors["B"]
    readings = [stored, gnn_io.action_outer(bandit).tensors["B"]]
    independent = any(
        all(len(set(cell)) == 1 for row in tensor for cell in row) for tensor in readings
    )
    assert independent == ("Multi Armed Bandit Agent" in facts["action_independent"])
    assert set(facts) == {"action_independent", "deterministic_b"}


def test_family_records_and_listing():
    records = findings.sequent_family_records(("markov_chain",))
    by_theory = {}
    for record in records:
        by_theory[record["theory"]] = by_theory.get(record["theory"], 0) + record["count"]
    assert by_theory["Arch"] < by_theory["Stoch"] < by_theory["Fixed"]
    listing = findings.coin_listing()
    assert listing.startswith("| family | count | sequents |") and "unit" in listing
    assert findings.sizes_text({"S": 2, "O": 3}) == "S=2, O=3"
