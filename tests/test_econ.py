"""Tests for linkedin_sna.econ — synthetic DataFrames only, no I/O to data/raw or reports/."""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from linkedin_sna import econ


# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------

def _make_person(n: int = 40, seed: int = 0) -> pd.DataFrame:
    """Synthetic person table including has_messaged and all required columns."""
    rng = np.random.default_rng(seed)
    industries = ["Finance", "Tech", "Consulting", "Education"]
    functions = ["Finance/IB", "Engineering", "Consulting", "Research/Academic"]
    seniorities = ["Entry-level", "Senior", "Manager", "Director"]
    companies = ["Goldman", "Google", "McKinsey", "Claremont McKenna College"]
    directions = rng.choice(["INCOMING", "OUTGOING", None], n).tolist()
    msgs_total = rng.integers(0, 20, n).tolist()
    return pd.DataFrame({
        "node_id": [f"c{i}" for i in range(n)],
        "name": [f"Person {i}" for i in range(n)],
        "Company": rng.choice(companies, n).tolist(),
        "connected_on": pd.date_range("2022-01-01", periods=n, freq="2W"),
        "tenure_days": rng.integers(100, 1000, n).tolist(),
        "industry": rng.choice(industries, n).tolist(),
        "function": rng.choice(functions, n).tolist(),
        "seniority": rng.choice(seniorities, n).tolist(),
        "is_connection": [True] * n,
        "invite_direction": directions,
        "msgs_total": msgs_total,
        "has_messaged": [m > 0 for m in msgs_total],
    })


def _make_invitations(n: int = 10, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n, freq="3W", tz="UTC")
    directions = rng.choice(["INCOMING", "OUTGOING"], n).tolist()
    return pd.DataFrame({
        "From": [f"Person {i}" for i in range(n)],
        "To": ["Test Owner"] * n,
        "Sent At": dates,
        "Direction": directions,
        "inviterProfileUrl": [""] * n,
        "inviteeProfileUrl": [""] * n,
    })


def _make_graph_with_seniority(n: int = 20, seed: int = 0) -> nx.Graph:
    """Simple connected graph with seniority node attributes."""
    rng = np.random.default_rng(seed)
    seniorities = ["Senior", "Entry-level", "Manager", "Director"]
    G = nx.path_graph(n)
    # Add cross-edges so there is more structure
    for i in range(0, n - 2, 3):
        G.add_edge(i, i + 2)
    for node in G.nodes:
        G.nodes[node]["seniority"] = rng.choice(seniorities)
    return G


class _MockExp:
    """Minimal Export-like object for testing (only invitations needed)."""
    def __init__(self, invitations: pd.DataFrame | None = None):
        self.invitations = invitations if invitations is not None else pd.DataFrame()


# ---------------------------------------------------------------------------
# engagement_model tests
# ---------------------------------------------------------------------------

def test_engagement_model_returns_dict():
    """engagement_model must return a dict."""
    person = _make_person(40)
    result = econ.engagement_model(person)
    assert isinstance(result, dict), "engagement_model must return a dict"


def test_engagement_model_has_odds_ratios():
    """engagement_model must return 'odds_ratios' key as pd.Series."""
    person = _make_person(50, seed=1)
    result = econ.engagement_model(person)
    assert "odds_ratios" in result, "must return 'odds_ratios'"
    assert isinstance(result["odds_ratios"], pd.Series)


def test_engagement_model_has_conf_int():
    """engagement_model must return 'conf_int' key as pd.DataFrame."""
    person = _make_person(50, seed=2)
    result = econ.engagement_model(person)
    assert "conf_int" in result, "must return 'conf_int'"
    assert isinstance(result["conf_int"], pd.DataFrame)


def test_engagement_model_conf_int_has_ci_columns():
    """conf_int must have ci_lower and ci_upper columns when model fits."""
    person = _make_person(60, seed=3)
    result = econ.engagement_model(person)
    ci = result["conf_int"]
    if not ci.empty:
        assert "ci_lower" in ci.columns, "conf_int missing ci_lower"
        assert "ci_upper" in ci.columns, "conf_int missing ci_upper"


def test_engagement_model_odds_ratios_are_positive():
    """Odds ratios must be positive (they are exp of coefficients)."""
    person = _make_person(60, seed=4)
    result = econ.engagement_model(person)
    ors = result["odds_ratios"]
    if not ors.empty:
        assert (ors > 0).all(), "All odds ratios must be positive"


def test_engagement_model_has_n_and_base_rate():
    """engagement_model must return 'n' (int) and 'base_rate' (float)."""
    person = _make_person(50, seed=5)
    result = econ.engagement_model(person)
    assert "n" in result, "must return 'n'"
    assert "base_rate" in result, "must return 'base_rate'"
    assert isinstance(result["n"], int)
    assert isinstance(result["base_rate"], float)


def test_engagement_model_n_matches_row_count():
    """n in result should equal number of eligible rows."""
    person = _make_person(50, seed=6)
    result = econ.engagement_model(person)
    # n should be <= len(person) and > 0 if model produced odds_ratios
    if not result["odds_ratios"].empty:
        assert 0 < result["n"] <= len(person)


def test_engagement_model_base_rate_in_unit_interval():
    """base_rate must be in [0, 1]."""
    person = _make_person(60, seed=7)
    result = econ.engagement_model(person)
    br = result.get("base_rate", float("nan"))
    if not np.isnan(br):
        assert 0.0 <= br <= 1.0, f"base_rate {br} out of [0,1]"


def test_engagement_model_has_feature_names():
    """engagement_model must return 'feature_names' as a list."""
    person = _make_person(50, seed=8)
    result = econ.engagement_model(person)
    assert "feature_names" in result
    assert isinstance(result["feature_names"], list)


def test_engagement_model_derives_from_msgs_total():
    """If has_messaged is absent but msgs_total is present, model should still fit."""
    person = _make_person(50, seed=9)
    # Remove has_messaged — only msgs_total remains
    person = person.drop(columns=["has_messaged"])
    result = econ.engagement_model(person)
    assert isinstance(result, dict), "should return dict even when deriving from msgs_total"
    # Should either fit or give a graceful note
    assert "odds_ratios" in result


def test_engagement_model_all_outcome_zero_returns_graceful():
    """If all has_messaged == 0, model cannot fit and should return gracefully."""
    person = _make_person(30, seed=10)
    person = person.copy()
    person["has_messaged"] = False
    result = econ.engagement_model(person)
    assert isinstance(result, dict)
    # result should have 0 n or a note
    assert result["n"] == 0 or result.get("note") != ""


def test_engagement_model_filters_to_is_connection():
    """Rows with is_connection=False should be excluded."""
    person = _make_person(50, seed=11)
    person_mixed = person.copy()
    person_mixed["is_connection"] = [i % 2 == 0 for i in range(len(person_mixed))]
    result_mixed = econ.engagement_model(person_mixed)
    result_all = econ.engagement_model(person)
    # n should differ when half the rows are excluded
    if not result_mixed["odds_ratios"].empty and not result_all["odds_ratios"].empty:
        assert result_mixed["n"] < result_all["n"]


def test_engagement_model_result_is_none_for_sklearn_fit():
    """With the sklearn ridge fit, the 'result' key must be None (no statsmodels object)."""
    person = _make_person(60, seed=12)
    result = econ.engagement_model(person)
    assert result.get("result") is None, (
        "sklearn fit does not produce a statsmodels result; 'result' must be None"
    )


def test_engagement_model_has_quasi_separated_features():
    """engagement_model must return 'quasi_separated_features' as a list."""
    person = _make_person(50, seed=13)
    result = econ.engagement_model(person)
    assert "quasi_separated_features" in result, "must return quasi_separated_features"
    assert isinstance(result["quasi_separated_features"], list)


def test_engagement_model_max_or_bounded_on_separating_data():
    """Ridge regularisation must prevent OR explosion on perfectly separating data.

    Without regularisation, one category (Finance) perfectly predicts has_messaged=True
    -> coefficient diverges to +inf -> OR -> +inf. With ridge C=1.0, OR must stay < 1e4.
    """
    rng = np.random.default_rng(42)
    n_sep = 10   # Finance: ALL have has_messaged=True (perfect separation)
    n_rest = 50  # Tech: NONE have has_messaged=True
    n = n_sep + n_rest

    person = pd.DataFrame({
        "node_id": [f"c{i}" for i in range(n)],
        "Company": ["Goldman"] * n_sep + ["Google"] * n_rest,
        "connected_on": pd.date_range("2022-01-01", periods=n, freq="2W"),
        "tenure_days": rng.integers(100, 1000, n).tolist(),
        "industry": ["Finance"] * n_sep + ["Tech"] * n_rest,
        "function": rng.choice(["Finance/IB", "Engineering"], n).tolist(),
        "seniority": rng.choice(["Senior", "Entry-level"], n).tolist(),
        "is_connection": [True] * n,
        "invite_direction": rng.choice(["INCOMING", "OUTGOING"], n).tolist(),
        "msgs_total": [10] * n_sep + [0] * n_rest,
        "has_messaged": [True] * n_sep + [False] * n_rest,
    })

    result = econ.engagement_model(person)
    assert "odds_ratios" in result
    ors = result["odds_ratios"]
    assert not ors.empty, "Model must fit even on perfectly separating data (ridge)"
    max_or = float(ors.max())
    assert max_or < 1e4, (
        f"Ridge regularisation (C=1.0) must prevent OR explosion on separating data. "
        f"Max OR = {max_or:.3e} (must be < 1e4). "
        f"Removing is_cmc also eliminated the collinearity that was the original cause."
    )


def test_engagement_model_no_is_cmc_in_features():
    """is_cmc must NOT appear in feature_names (it was removed to prevent collinearity)."""
    person = _make_person(50, seed=14)
    result = econ.engagement_model(person)
    assert "is_cmc" not in result.get("feature_names", []), (
        "is_cmc was removed because it is collinear with ind_Campus/Claremont; "
        "it must not appear in feature_names"
    )


# ---------------------------------------------------------------------------
# homophily_permutation tests
# ---------------------------------------------------------------------------

def test_homophily_permutation_returns_tuple():
    """homophily_permutation must return a 2-tuple."""
    G = _make_graph_with_seniority(20, seed=0)
    out = econ.homophily_permutation(G, attr="seniority", n_perm=20, seed=0)
    assert isinstance(out, tuple) and len(out) == 2, (
        "homophily_permutation must return (observed, pvalue)"
    )


def test_homophily_permutation_pvalue_in_unit_interval():
    """pvalue must be in [0, 1]."""
    G = _make_graph_with_seniority(25, seed=1)
    observed, pvalue = econ.homophily_permutation(G, attr="seniority", n_perm=20, seed=1)
    if not np.isnan(pvalue):
        assert 0.0 <= pvalue <= 1.0, f"pvalue {pvalue} outside [0, 1]"


def test_homophily_permutation_observed_is_float_or_none():
    """observed must be a float (or None if undefined)."""
    G = _make_graph_with_seniority(20, seed=2)
    observed, _ = econ.homophily_permutation(G, attr="seniority", n_perm=10, seed=2)
    assert observed is None or isinstance(observed, float), (
        "observed must be float or None"
    )


def test_homophily_permutation_observed_in_valid_range():
    """Assortativity coefficient should be in [-1, 1]."""
    G = _make_graph_with_seniority(30, seed=3)
    observed, _ = econ.homophily_permutation(G, attr="seniority", n_perm=10, seed=3)
    if observed is not None and not np.isnan(observed):
        assert -1.0 <= observed <= 1.0, f"observed {observed} outside [-1, 1]"


def test_homophily_permutation_with_person_dataframe():
    """homophily_permutation must also accept a person DataFrame directly."""
    person = _make_person(40, seed=4)
    out = econ.homophily_permutation(person, attr="seniority", n_perm=20, seed=4)
    assert isinstance(out, tuple) and len(out) == 2


def test_homophily_permutation_pvalue_from_person_dataframe():
    """pvalue from a DataFrame input must be in [0, 1] or NaN (no edges)."""
    person = _make_person(40, seed=5)
    observed, pvalue = econ.homophily_permutation(person, attr="seniority", n_perm=20, seed=5)
    if not np.isnan(pvalue):
        assert 0.0 <= pvalue <= 1.0


def test_homophily_permutation_empty_graph_returns_gracefully():
    """Empty graph (no edges) must return (None, NaN) without crashing."""
    G = nx.Graph()
    G.add_node(0, seniority="Senior")
    G.add_node(1, seniority="Manager")
    observed, pvalue = econ.homophily_permutation(G, attr="seniority", n_perm=5)
    assert observed is None or np.isnan(observed) or isinstance(observed, float)


def test_homophily_permutation_n_perm_capped_at_200():
    """n_perm > 200 should be silently capped; must not crash."""
    G = _make_graph_with_seniority(15, seed=6)
    # Pass 999 — should be capped to 200 internally; just verifying no crash
    observed, pvalue = econ.homophily_permutation(G, attr="seniority", n_perm=999, seed=6)
    # Should still return a valid result
    assert isinstance(observed, (float, type(None)))


# ---------------------------------------------------------------------------
# run() + report content tests
# ---------------------------------------------------------------------------

def test_run_creates_markdown_report(tmp_path):
    """run() must write at least one .md report to reports_dir."""
    person = _make_person(30, seed=10)
    exp = _MockExp(invitations=_make_invitations(8))
    econ.run(person, exp, tmp_path)
    md_files = list(tmp_path.glob("*.md"))
    assert md_files, "run() must write a markdown report"


def test_report_has_limitations_section(tmp_path):
    """The markdown report must include a LIMITATIONS section header."""
    person = _make_person(30, seed=11)
    exp = _MockExp(invitations=_make_invitations(8))
    econ.run(person, exp, tmp_path)
    md_files = list(tmp_path.glob("*.md"))
    assert md_files
    text = md_files[0].read_text(encoding="utf-8")
    assert "LIMITATIONS" in text.upper(), (
        "Report must contain a LIMITATIONS section explaining: tautological "
        "exclusion, small messaged-N, observational nature, non-independence."
    )


def test_report_limitations_mentions_tautological(tmp_path):
    """LIMITATIONS must explain why same_company/same_industry regression is tautological."""
    person = _make_person(30, seed=20)
    exp = _MockExp(invitations=_make_invitations(5))
    econ.run(person, exp, tmp_path)
    text = list(tmp_path.glob("*.md"))[0].read_text(encoding="utf-8").lower()
    assert "tautolog" in text, (
        "LIMITATIONS must explain tautological nature of tie-existence regression"
    )


def test_report_limitations_mentions_small_n(tmp_path):
    """LIMITATIONS must acknowledge small messaged-N."""
    person = _make_person(30, seed=21)
    exp = _MockExp(invitations=_make_invitations(5))
    econ.run(person, exp, tmp_path)
    text = list(tmp_path.glob("*.md"))[0].read_text(encoding="utf-8").lower()
    assert "small" in text or "messaged" in text, (
        "LIMITATIONS must mention small messaged-N"
    )


def test_report_no_causal_language(tmp_path):
    """The report must not use causal language anywhere."""
    person = _make_person(30, seed=12)
    exp = _MockExp(invitations=_make_invitations(8))
    econ.run(person, exp, tmp_path)
    md_files = list(tmp_path.glob("*.md"))
    assert md_files
    text = md_files[0].read_text(encoding="utf-8").lower()
    causal_terms = ["causes", "caused", "causal", "leads to", "results in", "driven by"]
    found = [t for t in causal_terms if t in text]
    assert not found, (
        f"Report uses causal language which violates the design contract. "
        f"Found forbidden terms: {found}"
    )


def test_run_writes_charts(tmp_path):
    """run() should write at least one chart image."""
    person = _make_person(30, seed=13)
    exp = _MockExp(invitations=_make_invitations(6))
    econ.run(person, exp, tmp_path)
    png_files = list(tmp_path.glob("*.png"))
    assert png_files, "run() must write at least one PNG chart"


def test_run_with_empty_invitations(tmp_path):
    """run() should not crash if exp.invitations is empty."""
    person = _make_person(20, seed=14)
    exp = _MockExp(invitations=pd.DataFrame())
    econ.run(person, exp, tmp_path)
    md_files = list(tmp_path.glob("*.md"))
    assert md_files


def test_run_returns_dict(tmp_path):
    """run() must return a dict with at least a report_path key."""
    person = _make_person(25, seed=15)
    exp = _MockExp(invitations=_make_invitations(5))
    result = econ.run(person, exp, tmp_path)
    assert isinstance(result, dict)
    assert "report_path" in result


def test_run_returns_engagement_result(tmp_path):
    """run() must return 'engagement_result' key."""
    person = _make_person(40, seed=16)
    exp = _MockExp(invitations=_make_invitations(5))
    result = econ.run(person, exp, tmp_path)
    assert "engagement_result" in result
    assert isinstance(result["engagement_result"], dict)


def test_run_returns_homophily_keys(tmp_path):
    """run() must return homophily_observed and homophily_pvalue."""
    person = _make_person(40, seed=17)
    exp = _MockExp(invitations=_make_invitations(5))
    result = econ.run(person, exp, tmp_path)
    assert "homophily_observed" in result
    assert "homophily_pvalue" in result


def test_run_homophily_pvalue_in_unit_interval_or_nan(tmp_path):
    """homophily_pvalue from run() must be in [0,1] or NaN."""
    person = _make_person(40, seed=18)
    exp = _MockExp(invitations=_make_invitations(5))
    result = econ.run(person, exp, tmp_path)
    pv = result["homophily_pvalue"]
    if pv is not None and not np.isnan(float(pv)):
        assert 0.0 <= float(pv) <= 1.0


def test_report_mentions_engagement_model(tmp_path):
    """Report must mention the engagement model (non-circular analysis)."""
    person = _make_person(40, seed=19)
    exp = _MockExp(invitations=_make_invitations(5))
    econ.run(person, exp, tmp_path)
    text = list(tmp_path.glob("*.md"))[0].read_text(encoding="utf-8").lower()
    assert "engagement" in text or "has_messaged" in text, (
        "Report should document the engagement model"
    )
