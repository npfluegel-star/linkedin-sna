"""Tests for linkedin_sna.econ — synthetic DataFrames only, no I/O to data/raw or reports/."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from linkedin_sna import econ


# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------

def _make_person(n: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    industries = ["Finance", "Tech", "Consulting", "Education"]
    functions = ["Finance/IB", "Engineering", "Consulting", "Research/Academic"]
    seniorities = ["Entry-level", "Senior", "Manager", "Director"]
    companies = ["Goldman", "Google", "McKinsey", "Claremont McKenna College"]
    directions = rng.choice(["INCOMING", "OUTGOING", None], n).tolist()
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
        "msgs_sent": rng.integers(0, 10, n).tolist(),
        "msgs_received": rng.integers(0, 10, n).tolist(),
        "msgs_total": rng.integers(0, 20, n).tolist(),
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


class _MockExp:
    """Minimal Export-like object for testing (only invitations needed)."""
    def __init__(self, invitations: pd.DataFrame | None = None):
        self.invitations = invitations if invitations is not None else pd.DataFrame()


# ---------------------------------------------------------------------------
# dyad_features tests
# ---------------------------------------------------------------------------

def test_dyad_features_has_required_columns():
    person = _make_person(10)
    pairs = [("c0", "c1"), ("c2", "c3")]
    feats = econ.dyad_features(person, pairs)
    for col in ("same_industry", "same_function", "same_seniority", "same_company", "both_cmc"):
        assert col in feats.columns, f"dyad_features missing column: {col}"
    assert len(feats) == 2


def test_dyad_features_matching_pair_gives_ones():
    """Pair with identical non-empty attributes must score 1 on every same_* feature."""
    person = pd.DataFrame({
        "node_id": ["x", "y"],
        "Company": ["Goldman Sachs", "Goldman Sachs"],
        "industry": ["Finance", "Finance"],
        "function": ["Finance/IB", "Finance/IB"],
        "seniority": ["Senior", "Senior"],
    })
    feats = econ.dyad_features(person, [("x", "y")])
    assert feats.iloc[0]["same_industry"] == 1
    assert feats.iloc[0]["same_function"] == 1
    assert feats.iloc[0]["same_seniority"] == 1
    assert feats.iloc[0]["same_company"] == 1


def test_dyad_features_different_pair_gives_zeros():
    """Pair with completely different attributes must score 0 on all same_* features."""
    person = pd.DataFrame({
        "node_id": ["x", "y"],
        "Company": ["Goldman", "Google"],
        "industry": ["Finance", "Tech"],
        "function": ["Finance/IB", "Engineering"],
        "seniority": ["Senior", "Entry-level"],
    })
    feats = econ.dyad_features(person, [("x", "y")])
    assert feats.iloc[0]["same_industry"] == 0
    assert feats.iloc[0]["same_company"] == 0
    assert feats.iloc[0]["same_function"] == 0
    assert feats.iloc[0]["same_seniority"] == 0


def test_dyad_features_both_cmc():
    """Pairs where both companies are CMC-affiliated must have both_cmc=1."""
    person = pd.DataFrame({
        "node_id": ["a", "b"],
        "Company": ["Claremont McKenna College", "claremont graduate university"],
        "industry": ["Education", "Education"],
        "function": ["Research/Academic", "Research/Academic"],
        "seniority": ["Student/Intern", "Student/Intern"],
    })
    feats = econ.dyad_features(person, [("a", "b")])
    assert feats.iloc[0]["both_cmc"] == 1


def test_dyad_features_empty_pairs_returns_empty():
    person = _make_person(5)
    feats = econ.dyad_features(person, [])
    assert len(feats) == 0


def test_dyad_features_node_ids_in_output():
    person = _make_person(6)
    feats = econ.dyad_features(person, [("c0", "c1")])
    assert "node_i" in feats.columns
    assert "node_j" in feats.columns
    assert feats.iloc[0]["node_i"] == "c0"
    assert feats.iloc[0]["node_j"] == "c1"


# ---------------------------------------------------------------------------
# fit_homophily_logit tests
# ---------------------------------------------------------------------------

def _build_test_dyads(seed: int = 0) -> pd.DataFrame:
    person = _make_person(50, seed=seed)
    return econ._build_dyad_sample(person, controls_per_tie=2, seed=42)


def test_fit_homophily_logit_returns_coefs():
    """fit_homophily_logit must return a 'coefs' key."""
    dyads = _build_test_dyads(seed=0)
    assert not dyads.empty
    result = econ.fit_homophily_logit(dyads, n_perm=19, seed=0)
    assert "coefs" in result, "Must return 'coefs'"


def test_fit_homophily_logit_returns_odds_ratios():
    """fit_homophily_logit must return an 'odds_ratios' key."""
    dyads = _build_test_dyads(seed=1)
    result = econ.fit_homophily_logit(dyads, n_perm=19, seed=1)
    assert "odds_ratios" in result, "Must return 'odds_ratios'"


def test_fit_homophily_logit_returns_perm_pvalue():
    """fit_homophily_logit must return a 'perm_pvalue' key."""
    dyads = _build_test_dyads(seed=2)
    result = econ.fit_homophily_logit(dyads, n_perm=19, seed=2)
    assert "perm_pvalue" in result, "Must return 'perm_pvalue'"


def test_fit_homophily_logit_coefs_is_series():
    dyads = _build_test_dyads(seed=3)
    result = econ.fit_homophily_logit(dyads, n_perm=9, seed=3)
    assert isinstance(result["coefs"], pd.Series)


def test_fit_homophily_logit_odds_ratios_is_series_and_positive():
    dyads = _build_test_dyads(seed=4)
    result = econ.fit_homophily_logit(dyads, n_perm=9, seed=4)
    assert isinstance(result["odds_ratios"], pd.Series)
    assert (result["odds_ratios"] > 0).all(), "Odds ratios must be positive (exp of coefs)"


def test_fit_homophily_logit_perm_pvalue_in_unit_interval():
    dyads = _build_test_dyads(seed=5)
    result = econ.fit_homophily_logit(dyads, n_perm=19, seed=5)
    pv = result["perm_pvalue"]
    assert isinstance(pv, float)
    assert 0.0 <= pv <= 1.0, f"Permutation p-value {pv} is outside [0, 1]"


def test_fit_homophily_logit_conf_int_returned():
    dyads = _build_test_dyads(seed=6)
    result = econ.fit_homophily_logit(dyads, n_perm=9, seed=6)
    assert "conf_int" in result
    assert isinstance(result["conf_int"], pd.DataFrame)


def test_fit_homophily_logit_direction_on_crafted_data():
    """same_industry coef is positive when ties are enriched for same industry."""
    rng = np.random.default_rng(42)
    n_ties, n_ctrl = 40, 80
    n = n_ties + n_ctrl
    # Ties: 90 % same_industry; controls: 15 %
    tie_si = rng.binomial(1, 0.9, n_ties).tolist()
    ctrl_si = rng.binomial(1, 0.15, n_ctrl).tolist()
    dyads = pd.DataFrame({
        "y": [1] * n_ties + [0] * n_ctrl,
        "same_industry": tie_si + ctrl_si,
        "same_function": rng.integers(0, 2, n).tolist(),
        "same_seniority": rng.integers(0, 2, n).tolist(),
        "same_company": rng.integers(0, 2, n).tolist(),
        "both_cmc": rng.integers(0, 2, n).tolist(),
    })
    result = econ.fit_homophily_logit(dyads, n_perm=9, seed=0)
    assert "coefs" in result
    if "same_industry" in result["coefs"].index:
        assert result["coefs"]["same_industry"] > 0, (
            "same_industry coef should be positive: ties enriched for same industry"
        )


def test_fit_homophily_logit_on_direct_dyad_frame():
    """Passing a DataFrame with correct columns must succeed."""
    rng = np.random.default_rng(99)
    n = 80
    dyads = pd.DataFrame({
        "y": rng.integers(0, 2, n).tolist(),
        "same_industry": rng.integers(0, 2, n).tolist(),
        "same_function": rng.integers(0, 2, n).tolist(),
        "same_seniority": rng.integers(0, 2, n).tolist(),
        "same_company": rng.integers(0, 2, n).tolist(),
        "both_cmc": rng.integers(0, 2, n).tolist(),
    })
    result = econ.fit_homophily_logit(dyads, n_perm=9, seed=7)
    assert "coefs" in result
    assert "odds_ratios" in result
    assert "perm_pvalue" in result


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
        "Report must contain a LIMITATIONS section disclosing the case-control "
        "design, non-independence of dyads, and the observational nature of findings."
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
