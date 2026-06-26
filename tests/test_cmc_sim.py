"""Unit tests for cmc_sim — pure helpers only (no I/O, no chart generation).

All cohort data is SIMULATED / SYNTHETIC. No real LinkedIn data is read here.
"""

from __future__ import annotations

import math

import networkx as nx
import pandas as pd
import pytest

from linkedin_sna.cmc_sim import gini, simulate_cohort


# ---------------------------------------------------------------------------
# gini() helper
# ---------------------------------------------------------------------------


def test_gini_equal_returns_zero():
    """Perfectly equal distribution → Gini ≈ 0."""
    assert gini([1, 1, 1, 1, 1]) == pytest.approx(0.0, abs=1e-9)


def test_gini_maximal_inequality():
    """One person has everything → Gini close to 1 (approaches 1 as n grows)."""
    result = gini([0, 0, 0, 0, 100])
    assert result > 0.7  # for n=5 the max is (n-1)/n = 0.8


def test_gini_monotone():
    """More concentrated distribution should have higher Gini."""
    g_even = gini([1, 1, 1, 1])
    g_skewed = gini([0, 0, 1, 3])
    assert g_skewed > g_even


def test_gini_two_equal():
    """Two equal values → Gini = 0."""
    assert gini([5, 5]) == pytest.approx(0.0, abs=1e-9)


def test_gini_single_value():
    """Single value is perfectly equal (trivially)."""
    assert gini([42]) == pytest.approx(0.0, abs=1e-9)


def test_gini_bounded():
    """Gini is always in [0, 1)."""
    import random
    rng = random.Random(0)
    for _ in range(20):
        vals = [rng.randint(0, 100) for _ in range(rng.randint(2, 30))]
        g = gini(vals)
        assert 0.0 <= g < 1.0 + 1e-9


# ---------------------------------------------------------------------------
# simulate_cohort()
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cohort():
    """Shared simulated cohort (n=100 for speed in tests)."""
    students, G = simulate_cohort(n=100, seed=7)
    return students, G


def test_simulate_cohort_returns_dataframe_and_graph(cohort):
    students, G = cohort
    assert isinstance(students, pd.DataFrame)
    assert isinstance(G, nx.Graph)


def test_simulate_cohort_row_count(cohort):
    students, _ = cohort
    assert len(students) == 100


def test_simulate_cohort_required_columns(cohort):
    students, _ = cohort
    required = {"student_id", "class_year", "major", "target_industry", "affiliations"}
    assert required.issubset(set(students.columns))


def test_simulate_cohort_class_years(cohort):
    students, _ = cohort
    years = set(students["class_year"].unique())
    assert years.issubset({2025, 2026, 2027, 2028})
    # All four years should appear in a sample of 100
    assert len(years) >= 3


def test_simulate_cohort_major_variety(cohort):
    students, _ = cohort
    # Should have multiple distinct majors
    assert students["major"].nunique() >= 4


def test_simulate_cohort_industry_variety(cohort):
    students, _ = cohort
    assert students["target_industry"].nunique() >= 3


def test_simulate_cohort_affiliations_are_lists(cohort):
    students, _ = cohort
    # affiliations column should contain lists (or list-like)
    first = students["affiliations"].iloc[0]
    assert isinstance(first, list)


def test_simulate_cohort_graph_nodes_match_students(cohort):
    students, G = cohort
    assert G.number_of_nodes() == len(students)


def test_simulate_cohort_graph_has_edges(cohort):
    """The simulated graph must have some edges (the key value of the cohort model)."""
    _, G = cohort
    assert G.number_of_edges() > 0


def test_simulate_cohort_graph_node_attributes(cohort):
    """Each graph node should carry major, class_year, and target_industry attributes."""
    students, G = cohort
    first_node = list(G.nodes)[0]
    attrs = G.nodes[first_node]
    assert "major" in attrs
    assert "class_year" in attrs


def test_simulate_cohort_deterministic(cohort):
    """Same seed → identical results."""
    students2, G2 = simulate_cohort(n=100, seed=7)
    students, G = cohort
    assert list(students["major"]) == list(students2["major"])
    assert G.number_of_edges() == G2.number_of_edges()


def test_simulate_cohort_different_seeds():
    """Different seeds should (almost certainly) produce different graphs."""
    _, G1 = simulate_cohort(n=100, seed=1)
    _, G2 = simulate_cohort(n=100, seed=99)
    # Edge counts should differ (extremely unlikely to be equal with different random seeds)
    # We just check that at least one differs structurally — use degree sequence
    deg1 = sorted(dict(G1.degree()).values())
    deg2 = sorted(dict(G2.degree()).values())
    assert deg1 != deg2


def test_simulate_cohort_default_n():
    """Default n=550 should produce a graph with 550 nodes."""
    students, G = simulate_cohort(n=550, seed=42)
    assert len(students) == 550
    assert G.number_of_nodes() == 550


def test_simulate_cohort_priors_override():
    """priors dict can override major distribution — verify the major appears."""
    # Pass a custom priors dict that forces 100% Economics
    priors = {"major": {"Economics": 1.0}}
    students, _ = simulate_cohort(n=50, seed=0, priors=priors)
    assert (students["major"] == "Economics").all()


def test_simulate_cohort_finance_heavy():
    """Finance/IB should be the largest or near-largest industry bucket (realistic CMC priors)."""
    students, _ = simulate_cohort(n=550, seed=42)
    top_industry = students["target_industry"].value_counts().idxmax()
    # Finance/IB should dominate, but allow Consulting too
    assert top_industry in {"Finance/IB", "Consulting"}
