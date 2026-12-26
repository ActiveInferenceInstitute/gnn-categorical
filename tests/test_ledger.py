"""The ledger, the manuscript variables, hydration and the typed-number gate."""

import copy
import json
import re
import tomllib
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from categorical_gnn import gnn_io
from categorical_gnn.analysis import build_ledger
from categorical_gnn.arithmetic import decimal_rationals, float64
from categorical_gnn.generative import GenerativeTheories, shape_of
from categorical_gnn.ledger import (
    TOKEN_NAME,
    HydrationError,
    LedgerError,
    _put,
    hydrate,
    manuscript_variables,
    read_ledger,
    scan_literals,
    serialize_ledger,
    slug,
    write_ledger,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ledger():
    return build_ledger()


@pytest.fixture(scope="module")
def variables(ledger):
    return manuscript_variables(ledger)


# ---------------------------------------------------------------------------------------
# Reading and writing
# ---------------------------------------------------------------------------------------


def test_two_builds_are_byte_identical(ledger, tmp_path):
    first = write_ledger(ledger, tmp_path / "a" / "ledger.json")
    second = write_ledger(build_ledger(), tmp_path / "b.json")
    assert first.read_bytes() == second.read_bytes()
    text = first.read_text(encoding="utf-8")
    assert text.endswith("}\n") and not text.endswith("\n\n")
    assert text == serialize_ledger(ledger)
    assert json.loads(text) == ledger
    top = [line.split('"')[1] for line in text.splitlines() if re.match(r'^  "\w+":', line)]
    assert top == sorted(top)


def test_a_ledger_round_trips(ledger, tmp_path):
    path = write_ledger(ledger, tmp_path / "ledger.json")
    assert read_ledger(path) == ledger


def test_routed_composition_tokens_and_pre_extension_ledger(ledger, variables, tmp_path):
    chain = ledger["routed_composition"]
    assert variables["CHAIN_DIRECT"] == variables["CHAIN_STAGED"] == "53/100, 47/100"
    assert variables["CHAIN_LABELS"] == ", ".join(chain["labels"])
    assert variables["CHAIN_DIRECTION"] == "1, -1"
    assert variables["CHAIN_PRIOR_INFORMATION"] == "4"
    assert variables["CHAIN_STAGE_1_INFORMATION"] == "196/99"
    assert variables["CHAIN_STAGE_2_INFORMATION"] == "1764/2491"
    assert variables["CHAIN_TOTAL_LOSS"] == "8200/2491"
    old = copy.deepcopy(ledger)
    old["routed_composition"]["directional_fisher"]["status"] = "failed"
    with pytest.raises(LedgerError, match="Fisher check did not pass"):
        manuscript_variables(old)
    old["routed_composition"].pop("directional_fisher")
    assert "CHAIN_DIRECTION" not in manuscript_variables(old)
    assert all(len(member["sha256"]) == 64 for member in chain["models"])
    previous = {key: value for key, value in ledger.items() if key != "routed_composition"}
    assert read_ledger(write_ledger(previous, tmp_path / "old.json")) == previous
    assert "CHAIN_DIRECT" not in manuscript_variables(previous)
    with pytest.raises(LedgerError, match="did not pass"):
        manuscript_variables({**ledger, "routed_composition": {"status": "incompatible"}})


def test_indexed_evidence_and_older_ledgers(ledger, variables, tmp_path):
    assert variables["INDEXED_LAMP_MODES_DEFECT_COUNT"] == "0"
    assert variables["INDEXED_SENSOR_WARMUP_DEFECT_COUNT"] == "1"
    assert variables["INDEXED_SENSOR_WARMUP_DEFECT_0_MASS"] == "7/8"
    original = {key: value for key, value in ledger.items() if key != "indexed"}
    assert read_ledger(write_ledger(original, tmp_path / "original.json")) == original
    assert "INDEXED_LAMP_MODES_DEFECT_COUNT" not in manuscript_variables(original)


def test_unreadable_or_malformed_ledgers_are_refused(ledger, tmp_path):
    with pytest.raises(LedgerError, match="cannot read the ledger"):
        read_ledger(tmp_path / "missing.json")
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(LedgerError, match="not valid JSON"):
        read_ledger(broken)
    wrong = tmp_path / "wrong.json"
    wrong.write_text(json.dumps({"models": []}), encoding="utf-8")
    with pytest.raises(LedgerError, match="ledger keys"):
        read_ledger(wrong)
    wrong.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(LedgerError, match="ledger keys"):
        read_ledger(wrong)
    old = write_ledger({**ledger, "schema_version": 0}, tmp_path / "old.json")
    with pytest.raises(LedgerError, match="schema version 0"):
        read_ledger(old)
    # A ledger of the previous schema has no factorized key. It is refused as an old
    # version, not as a file with the wrong keys.
    previous = {k: v for k, v in ledger.items() if k != "factorized"} | {"schema_version": 1}
    with pytest.raises(LedgerError, match="schema version 1, expected 8; write the ledger again"):
        read_ledger(write_ledger(previous, tmp_path / "previous.json"))
    unversioned = write_ledger({**ledger, "schema_version": None}, tmp_path / "none.json")
    with pytest.raises(LedgerError, match="schema version None"):
        read_ledger(unversioned)


# ---------------------------------------------------------------------------------------
# Manuscript variables
# ---------------------------------------------------------------------------------------


def test_token_names_are_well_formed_and_values_are_clean(variables):
    assert len(variables) > 300
    for name, value in variables.items():
        assert TOKEN_NAME.fullmatch(name), name
        assert value.strip(), name
        if not name.endswith("_ROWS"):
            assert "|" not in value and "$" not in value and "\n" not in value, name
        else:
            assert "$" not in value


def test_row_tokens_are_pipe_tables_with_clean_cells(variables, ledger):
    expected_cells = {
        "MODEL_TABLE_ROWS": 7,
        "LAW_CHECK_ROWS": 7,
        "PREDICTION_ROWS": 4,
        "ENUMERATION_ROWS": 4,
    }
    for name, cells in expected_cells.items():
        lines = variables[name].splitlines()
        assert lines, name
        for line in lines:
            assert line.startswith("| ") and line.endswith(" |"), line
            assert line.count("|") == cells + 1, line
    count = len(ledger["models"])
    assert len(variables["MODEL_TABLE_ROWS"].splitlines()) == count
    assert len(variables["PREDICTION_ROWS"].splitlines()) == 3 * count
    assert len(variables["LAW_DECLARED_ROWS"].splitlines()) == count
    assert len(variables["PREDICTION_SUMMARY_ROWS"].splitlines()) == count
    assert len(variables["ENUMERATION_ROWS"].splitlines()) == 16


def test_per_model_tokens_agree_with_independent_computation(variables):
    model = gnn_io.load("actinf_pomdp_agent")
    for key, make in (("FLOAT64", float64()), ("RATIONALS", decimal_rationals())):
        theories = GenerativeTheories(shape_of(model.tensors), make)
        prefix = "ACTINF_POMDP_AGENT"
        assert variables[f"{prefix}_ARCH_SEQUENTS_{key}"] == str(
            len(theories.architecture.sequents)
        )
        assert variables[f"{prefix}_STOCH_SEQUENTS_{key}"] == str(len(theories.stochastic.sequents))
        assert variables[f"{prefix}_STOCH_MODEL_{key}"] == "no"
    assert variables["ACTINF_POMDP_AGENT_FAILING_FLOAT64"].startswith("unit:B at i1=s1, i2=u1")
    assert variables["ACTINF_POMDP_AGENT_OUTER_FAILING_FLOAT64"] == "unit:D; unit:E"
    assert variables["ACTINF_POMDP_AGENT_SHA256"] == model.sha256
    assert variables["ACTINF_POMDP_AGENT_SHA256_SHORT"] == model.sha256[:12]
    assert variables["ACTINF_POMDP_AGENT_SIZES"] == "O=3, S=3, U=3"
    assert variables["ACTINF_POMDP_AGENT_TENSORS"] == "A, B, C, D, E"
    assert variables["STATIC_PERCEPTION_FAILING_RATIONALS"] == "none"
    assert variables["STATIC_PERCEPTION_UNPRESERVED_RATIONALS"] == "none"
    assert variables["HMM_BASELINE_LAW_RATIONALS"] == "(1/5, 1/5, 1/5, 1/5, 1/10, 1/10)"
    assert variables["HMM_BASELINE_FAILING_FLOAT64"] == "unit:B at i1=s0"
    assert "HMM_BASELINE_OUTER_FAILING_FLOAT64" not in variables
    assert variables["MARKOV_CHAIN_FILE"] == "markov_chain.md"


def test_global_pin_and_total_tokens(variables, ledger):
    sources = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["uv"][
        "sources"
    ]
    gnn = sources["generalized-notation-notation"]["rev"]
    fep = sources["fep-formal"]["rev"]
    assert variables["GNN_REVISION_FULL"] == gnn and variables["GNN_REVISION"] == gnn[:12]
    assert variables["FEP_FORMAL_REVISION_FULL"] == fep
    assert (
        variables["FEP_FORMAL_REVISION"] == fep[:12] and len(variables["FEP_FORMAL_REVISION"]) == 12
    )
    assert variables["FEP_FORMAL_VERSION"] == "2.2.0"
    assert variables["MODEL_COUNT"] == str(len(ledger["models"]))
    assert variables["ENUM_COUNT"] == variables["ENUM_PASSED_COUNT"] == "16"
    assert variables["ENUM_FAILED_COUNT"] == "0"
    by_key = lambda key: [  # noqa: E731
        next(r for r in m["results"] if r["key"] == key)["stochastic_model"]
        for m in ledger["models"]
    ]
    assert variables["TOTAL_STOCHASTIC_MODELS_FLOAT64"] == str(sum(by_key("float64")))
    assert variables["TOTAL_STOCHASTIC_FAILURES_FLOAT64_TOL"] == str(
        len(ledger["models"]) - sum(by_key("float64_tol"))
    )
    assert variables["LEDGER_SCHEMA_VERSION"] == "8"


def test_enumeration_tokens_repeat_the_ledger_records(variables, ledger):
    for check in ledger["enumeration"]:
        prefix = f"ENUM_{slug(check['id'])}"
        assert variables[f"{prefix}_OBSERVED"] == check["observed"].replace("|", "/")
        assert variables[f"{prefix}_EXPECTED"] == check["expected"]
        assert variables[f"{prefix}_STATUS"] == "passed"
    assert variables["ENUM_PUSHOUT_OBSERVED"] == "models by carrier size [1, 8, 108]"


def test_slow_tier_tokens_repeat_the_ledger_record(variables, ledger):
    assert ledger["slow"] is not None
    assert variables["SLOW_SOURCE_SHA256_SHORT"] == ledger["slow"]["source_sha256"][:12]
    for check in ledger["slow"]["checks"]:
        prefix = f"ENUM_{slug(check['id'])}"
        assert variables[f"{prefix}_OBSERVED"] == check["observed"].replace("|", "/")
        assert variables[f"{prefix}_EXPECTED"] == check["expected"]
        assert variables[f"{prefix}_STATUS"] == "passed"
    assert variables["ENUM_FACTORIZED_INVERSION_SLOW_OBSERVED"] == (
        "models 729; cases 1458; invertible and preserved 972; not invertible and failed "
        "486; marginals agreeing 1458"
    )


def test_missing_slow_tier_omits_its_tokens(ledger):
    edited = copy.deepcopy(ledger)
    edited["slow"] = None
    tokens = manuscript_variables(edited)
    assert "SLOW_SOURCE_SHA256_SHORT" not in tokens
    assert "ENUM_FACTORIZED_INVERSION_SLOW_OBSERVED" not in tokens


def test_missing_commits_and_hostile_text_are_handled(ledger):
    edited = copy.deepcopy(ledger)
    edited["pins"]["gnn"]["commit"] = None
    edited["pins"]["fep_formal"]["version"] = None
    edited["models"][0]["name"] = "a|b $c"
    edited["enumeration"][0]["passed"] = False
    edited["totals"]["enumeration_passed"] -= 1
    tokens = manuscript_variables(edited)
    assert tokens["GNN_REVISION"] == tokens["GNN_REVISION_FULL"] == "unavailable"
    assert tokens["FEP_FORMAL_VERSION"] == "unavailable"
    assert tokens["ACTINF_POMDP_AGENT_NAME"] == "a/b c"
    assert "a/b c" in tokens["MODEL_TABLE_ROWS"] and tokens["ENUM_FAILED_COUNT"] == "1"
    assert tokens["ENUM_SCHEMA_MODELS_STATUS"] == "failed"
    assert tokens["ENUMERATION_ROWS"].count("FAILED") == 1


def test_duplicate_tokens_and_empty_values_are_refused(ledger):
    doubled = copy.deepcopy(ledger)
    doubled["models"].append(copy.deepcopy(doubled["models"][0]))
    with pytest.raises(LedgerError, match="duplicate token"):
        manuscript_variables(doubled)
    empty = copy.deepcopy(ledger)
    empty["models"][0]["name"] = ""
    with pytest.raises(LedgerError, match="empty value"):
        manuscript_variables(empty)
    odd = copy.deepcopy(ledger)
    odd["models"][0]["file"] = "!!!.md"
    with pytest.raises(LedgerError, match="no usable characters"):
        manuscript_variables(odd)


def test_slugs():
    assert slug("actinf_pomdp_agent") == "ACTINF_POMDP_AGENT"
    assert slug("float64(atol=1e-06)") == "FLOAT64_ATOL_1E_06"
    assert slug("3d-model") == "M_3D_MODEL"
    with pytest.raises(LedgerError):
        slug("---")


# ---------------------------------------------------------------------------------------
# Hydration
# ---------------------------------------------------------------------------------------


def test_hydrate_replaces_every_placeholder_and_lists_the_tokens_used():
    values = {"A": "1", "B_2": "two", "C": "{{A}}"}
    text, used = hydrate("x {{A}} y {{B_2}} z {{A}} {{C}}", values)
    assert text == "x 1 y two z 1 {{A}}" and used == ["A", "B_2", "C"]
    assert hydrate("no placeholders", values) == ("no placeholders", [])
    assert hydrate("{single} {{A}}\n{{A}}", values)[0] == "{single} 1\n1"


def test_hydrate_names_every_unknown_or_empty_token():
    with pytest.raises(HydrationError) as caught:
        hydrate(
            "{{A}} {{MISSING}} {{ALSO_MISSING}} {{EMPTY}} {{MISSING}}",
            {"A": "1", "EMPTY": " "},
        )
    message = str(caught.value)
    assert message == "unknown tokens: ALSO_MISSING, EMPTY, MISSING"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("{{ MODEL_COUNT }}", "malformed variable {{ MODEL_COUNT }}"),
        ("{{model_count}}", "malformed variable {{model_count}}"),
        ("{{}}", "malformed variable {{}}"),
        ("{{MODEL_COUNT", "unmatched delimiter {{"),
        ("MODEL_COUNT}}", "unmatched delimiter MODEL_COUNT}}"),
    ],
)
def test_hydrate_refuses_malformed_and_unmatched_placeholders(text, message):
    with pytest.raises(HydrationError, match=re.escape(message)):
        hydrate(text, {"MODEL_COUNT": "5"})


def test_hydrate_with_the_real_variables(variables):
    text, used = hydrate("{{MODEL_COUNT}} models; GNN at {{GNN_REVISION}}.", variables)
    assert text == f"{variables['MODEL_COUNT']} models; GNN at {variables['GNN_REVISION']}."
    assert used == ["GNN_REVISION", "MODEL_COUNT"]


def test_a_hydrated_manuscript_has_no_typed_literals_left_to_find(variables):
    template = "There are {{MODEL_COUNT}} models.\n\n{{MODEL_TABLE_ROWS}}\n"
    assert scan_literals(template) == []
    assert scan_literals(hydrate(template, variables)[0])


# ---------------------------------------------------------------------------------------
# The typed-number gate
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", []),
        ("No numerals here at all, only words like three.", []),
        ("There are 7 models.", [(1, "7")]),
        ("line one\nline two has 12 and 3.5", [(2, "12"), (2, "3.5")]),
        (
            "Values 3.14, 1,024, 1e-6, 0.1.0 and 1,2,3.",
            [(1, "3.14"), (1, "1,024"), (1, "1e-6"), (1, "0.1.0"), (1, "1"), (1, "2"), (1, "3")],
        ),
        ("The type float64 and S3, then .5", [(1, "64"), (1, "3"), (1, "5")]),
        (
            "Unicode \u0663, x\u00b2, \u00bd, \u2463",
            [(1, "\u0663"), (1, "\u00b2"), (1, "\u00bd"), (1, "\u2463")],
        ),
        ("Ends a sentence in 2026. Next.", [(1, "2026")]),
        ("| 5 | cell |\n|---|---|", [(1, "5")]),
        ("---\ndate: 2026-11-24\n---", [(2, "2026"), (2, "11"), (2, "24")]),
        ("Section 3 and Figure 2 are typed", [(1, "3"), (1, "2")]),
        ("doi 10.1234/abc and arXiv:2604.15100", [(1, "10.1234"), (1, "2604.15100")]),
    ],
)
def test_digit_runs_in_prose_are_literals(text, expected):
    assert scan_literals(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "{{MODEL_COUNT}} models and {{ENUM_A1}} checks",
        "inline `x = 3` and ``a ` 4 `` code",
        "```python\nx = 5\n```\nplain",
        "~~~\nx = 5\n~~~",
        "````\n```\n5\n```\n````",
        "$x_1 + 2$ and $$y = 3$$ inline",
        "$$\nx = 3\n$$",
        "before\n$$ a = 4\nb = 5 $$ after",
        "\\begin{align*}\nx &= 6\\\\\ny &= 7\n\\end{align*}",
        "\\begin{equation}x=8\\end{equation}",
        "[@pugh2026] and @fig:x1 and see @sec:3.2, @eq:main2 and [@a1; @b2]",
        "## Results {#sec:r2}\n![fig](f.png){width=50%}",
        "::: {.callout #c1}\n:::",
        "https://arxiv.org/abs/2604.15100 and www.example.com/a1 and <https://x.org/1>",
        '[text](path/file2.md) and ![alt](img3.png "title 4") and [t](u_(5))',
        "[1]: http://x.org/2\n[ref][3]",
        "A note[^1] here\n\n[^1]: text",
        "1. first\n2) second\n   3. nested\n> 4. quoted\n- 5. bullet",
        "## 3.2 Results\n# 4 Title\n### 1. Intro",
        "<!-- 5 --> text <!-- 6 -->",
        "text <!-- 5\n6\n7 --> done",
        '<img width="50" src="a1.png"> and <br/>',
        "see \\cite{pugh2026}, \\ref{eq:2}, \\label{sec:1}, \\autoref{fig:3}",
    ],
)
def test_exempt_contexts_are_not_reported(text):
    assert scan_literals(text) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("costs $5 and $10", [(1, "5"), (1, "10")]),
        ("escaped \\$5 stays prose", [(1, "5")]),
        ("[@key, p. 33]", []),
        ("[@a, Theorem 3.1; @b, Definitions 2.5 to 2.13]", []),
        ("@key says 33 things [and 4 more]", [(1, "33"), (1, "4")]),
        ("![alt 4](img.png)", [(1, "4")]),
        ("[the 8 results](a.md)", [(1, "8")]),
        ("[1]: u\nfootnote[^1]\n\n[^1]: Text with 8.", [(4, "8")]),
        ("## The 3 cases", [(1, "3")]),
        ("- 4 apples", [(1, "4")]),
        ("<b>5</b>", [(1, "5")]),
        ("{{A}} and 5", [(1, "5")]),
        ("```a`b\n9", [(2, "9")]),
        ("text <!-- 5 --> and 6", [(1, "6")]),
        ("```\ncode\n```\nafter 9\n\n$$\nx\n$$\nlast 10", [(4, "9"), (9, "10")]),
        ("one\n```\n4\n``\n5\n```\n6", [(7, "6")]),
        ("``` \n4\n~~~\n5\n```\n6", [(6, "6")]),
        ("a [@x1] b 7 \\begin{align}\n8\n\\end{align} c 9", [(1, "7"), (3, "9")]),
        ("1e5 apples and 2e", [(1, "1e5"), (1, "2")]),
        ("price \\$$5 and 6", [(1, "5"), (1, "6")]),
        # Regressions: text that only resembles a tag, a definition or a citation argument.
        ("when n<m and 5 > 3", [(1, "5"), (1, "3")]),
        ("x <b 5 >", [(1, "5")]),
        ("[Result]: 12 of 15", [(1, "12"), (1, "15")]),
        ("[Result]: 12", [(1, "12")]),
        ("see \\cite[p. 3]{k1} and \\ref[4]{k2}", [(1, "3"), (1, "4")]),
        ('<a href="x2" class=c3 disabled>5</a>', [(1, "5")]),
        ('[1]: <http://x.org/2> "Title 9"\n[2]: u', []),
    ],
)
def test_contexts_that_must_still_be_reported(text, expected):
    assert scan_literals(text) == expected


def test_non_canonical_placeholder_whitespace_is_not_exempt():
    assert scan_literals("{{ 7 }}") == [(1, "7")]


def test_the_allow_list_is_exact_text():
    text = "arXiv:2604.15100 and 2604 and 15100"
    assert scan_literals(text, allow=["2604.15100"]) == [(1, "2604"), (1, "15100")]
    assert scan_literals(text, allow={"2604.15100", "2604", "15100"}) == []
    assert scan_literals("7 and 07", allow=("7",)) == [(1, "07")]


def test_line_numbers_survive_windows_line_endings_and_blank_lines():
    assert scan_literals("a\r\n\r\nb 4\r\n") == [(3, "4")]


@given(st.integers(min_value=0, max_value=10**12))
def test_the_rule_is_generic_for_any_integer(n):
    assert scan_literals(f"The value is {n}.") == [(1, str(n))]
    assert scan_literals(f"The value is `{n}` and $x_{n}$ and @key{n}.") == []
    assert scan_literals(f"The value is {{{{T{n}}}}}.") == []
    assert scan_literals(f"```\n{n}\n```") == []
    assert scan_literals(f"[x](https://example.org/{n})") == []


def test_put_refuses_names_that_are_not_upper_snake_case():
    tokens: dict[str, str] = {}
    for bad in ("lower", "9LEADING", "HAS-DASH", ""):
        with pytest.raises(LedgerError, match="not an UPPER_SNAKE_CASE"):
            _put(tokens, bad, "x")
    _put(tokens, "OK_1", 3)
    assert tokens == {"OK_1": "3"}
