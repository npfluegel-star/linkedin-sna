"""Tests for the algorithmic-self / interest-gap mirror module.

All data is fabricated — no real export files are read.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from linkedin_sna.mirror import interest_fingerprint, parse_ad_targeting, run
from linkedin_sna.li.export import Export


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _empty_export(**overrides) -> Export:
    """Return an Export with all-empty DataFrames; override any field as needed."""
    defaults = dict(
        root=Path("."),
        connections=pd.DataFrame(),
        messages=pd.DataFrame(),
        invitations=pd.DataFrame(),
        learning=pd.DataFrame(),
        positions=pd.DataFrame(),
        education=pd.DataFrame(),
        skills=pd.DataFrame(),
        company_follows=pd.DataFrame(),
        events=pd.DataFrame(),
        saved_jobs=pd.DataFrame(),
        job_prefs=pd.DataFrame(),
        ad_targeting=pd.DataFrame(),
        profile=pd.DataFrame(),
        owner_name="Test User",
    )
    defaults.update(overrides)
    return Export(**defaults)


def _person(companies: list[str]) -> pd.DataFrame:
    """Minimal person table with just node_id, name, Company, is_connection."""
    return pd.DataFrame(
        {
            "node_id": [f"c{i}" for i in range(len(companies))],
            "name": [f"Person {i}" for i in range(len(companies))],
            "Company": companies,
            "is_connection": [True] * len(companies),
        }
    )


# ---------------------------------------------------------------------------
# parse_ad_targeting
# ---------------------------------------------------------------------------


class TestParseAdTargeting:
    def test_empty_dataframe_returns_empty_dict(self):
        assert parse_ad_targeting(pd.DataFrame()) == {}

    def test_no_duplicate_columns(self):
        """Single-value columns come through unchanged."""
        df = pd.DataFrame({"Age": ["25-34"], "Gender": ["Male"]})
        result = parse_ad_targeting(df)
        assert result == {"Age": ["25-34"], "Gender": ["Male"]}

    def test_duplicate_columns_no_data_loss(self):
        """Pandas mangles 'Company Names' → 'Company Names', 'Company Names.1', etc.
        All three values must appear under the base key — none dropped."""
        df = pd.DataFrame(
            {
                "Member Age": ["25-34"],
                "Member Gender": ["Female"],
                "Company Names": ["Google"],
                "Company Names.1": ["Meta"],
                "Company Names.2": ["Apple"],
                "Job Seniority": ["Manager"],
            }
        )
        result = parse_ad_targeting(df)

        assert "Company Names" in result
        assert set(result["Company Names"]) == {"Google", "Meta", "Apple"}
        assert result["Member Age"] == ["25-34"]
        assert result["Member Gender"] == ["Female"]
        assert result["Job Seniority"] == ["Manager"]

    def test_many_duplicates_all_preserved(self):
        """Stress: five 'Interests' columns → five values under one key."""
        cols = {"Interests": ["interest_0"]}
        for i in range(1, 5):
            cols[f"Interests.{i}"] = [f"interest_{i}"]
        df = pd.DataFrame(cols)
        result = parse_ad_targeting(df)
        assert "Interests" in result
        assert len(result["Interests"]) == 5
        assert set(result["Interests"]) == {f"interest_{i}" for i in range(5)}

    def test_empty_values_excluded(self):
        """Empty strings and whitespace-only values are NOT included in the lists."""
        df = pd.DataFrame(
            {
                "Category": ["Value"],
                "Category.1": [""],
                "Category.2": ["   "],
            }
        )
        result = parse_ad_targeting(df)
        assert result == {"Category": ["Value"]}

    def test_multiple_categories_with_dupes(self):
        """Two independent categories each with duplicates are grouped independently."""
        df = pd.DataFrame(
            {
                "Interests": ["Tech"],
                "Interests.1": ["Finance"],
                "Skills": ["Python"],
                "Skills.1": ["SQL"],
            }
        )
        result = parse_ad_targeting(df)
        assert set(result["Interests"]) == {"Tech", "Finance"}
        assert set(result["Skills"]) == {"Python", "SQL"}


# ---------------------------------------------------------------------------
# interest_fingerprint
# ---------------------------------------------------------------------------


class TestInterestFingerprint:
    def test_returns_followed_companies(self):
        cf = pd.DataFrame(
            {
                "Organization": ["Google", "Stripe"],
                "Followed On": ["2024-01-01", "2024-02-01"],
            }
        )
        exp = _empty_export(company_follows=cf)
        result = interest_fingerprint(exp)
        assert "followed_companies" in result
        assert set(result["followed_companies"]) == {"Google", "Stripe"}

    def test_in_network_and_aspirational_gaps(self):
        """Google is in network (connections' employer); Stripe + OpenAI are gaps."""
        cf = pd.DataFrame(
            {
                "Organization": ["Google", "Stripe", "OpenAI"],
                "Followed On": ["2024-01-01"] * 3,
            }
        )
        exp = _empty_export(company_follows=cf)
        person = _person(["Google", "Apple"])  # Google is a connection's employer
        result = interest_fingerprint(exp, person=person)

        assert "Google" in result["in_network"]
        assert "Stripe" in result["aspirational_gaps"]
        assert "OpenAI" in result["aspirational_gaps"]
        assert "Google" not in result["aspirational_gaps"]

    def test_empty_follows_returns_empty_lists(self):
        exp = _empty_export()
        result = interest_fingerprint(exp)
        assert result["followed_companies"] == []
        assert result["in_network"] == []
        assert result["aspirational_gaps"] == []

    def test_all_followed_in_network(self):
        cf = pd.DataFrame({"Organization": ["Google"], "Followed On": ["2024-01-01"]})
        exp = _empty_export(company_follows=cf)
        person = _person(["Google", "Apple"])
        result = interest_fingerprint(exp, person=person)
        assert result["in_network"] == ["Google"]
        assert result["aspirational_gaps"] == []

    def test_no_person_table_all_become_gaps(self):
        """Without a person table, in_network is empty; all followed → aspirational_gaps."""
        cf = pd.DataFrame({"Organization": ["Google"], "Followed On": ["2024-01-01"]})
        exp = _empty_export(company_follows=cf)
        result = interest_fingerprint(exp)
        assert result["in_network"] == []
        assert result["aspirational_gaps"] == ["Google"]

    def test_learning_titles_captured(self):
        learning = pd.DataFrame({"Content Title": ["Python Basics", "Data Science 101"]})
        exp = _empty_export(learning=learning)
        result = interest_fingerprint(exp)
        assert result["learning_titles"] == ["Python Basics", "Data Science 101"]

    def test_event_names_captured(self):
        events = pd.DataFrame({"Event Name": ["Tech Summit 2024", "Founders Demo Day"]})
        exp = _empty_export(events=events)
        result = interest_fingerprint(exp)
        assert result["event_names"] == ["Tech Summit 2024", "Founders Demo Day"]

    def test_missing_columns_graceful(self):
        """DataFrames with wrong columns don't crash — they yield empty lists."""
        learning = pd.DataFrame({"Title": ["irrelevant column"]})  # not 'Content Title'
        events = pd.DataFrame({"Name": ["irrelevant"]})            # not 'Event Name'
        exp = _empty_export(learning=learning, events=events)
        result = interest_fingerprint(exp)
        assert result["learning_titles"] == []
        assert result["event_names"] == []

    def test_returns_required_keys(self):
        """Return dict always has the six expected keys even when everything is empty."""
        exp = _empty_export()
        result = interest_fingerprint(exp)
        for key in (
            "followed_companies",
            "saved_job_companies",
            "learning_titles",
            "event_names",
            "in_network",
            "aspirational_gaps",
        ):
            assert key in result, f"missing key: {key}"


# ---------------------------------------------------------------------------
# run() — smoke test
# ---------------------------------------------------------------------------


def test_run_writes_markdown_and_chart(tmp_path):
    """run() must create a .md file; chart is optional (created when data exists)."""
    cf = pd.DataFrame(
        {
            "Organization": ["Anthropic", "Stripe", "OpenAI"],
            "Followed On": ["2024-01-01"] * 3,
        }
    )
    ad = pd.DataFrame(
        {
            "Member Age": ["22-34"],
            "Member Gender": ["Male"],
            "Interests": ["Tech"],
            "Interests.1": ["AI"],
        }
    )
    exp = _empty_export(company_follows=cf, ad_targeting=ad, owner_name="Alice Example")
    person = _person(["Anthropic", "Tesla"])

    md_path = run(person, exp, tmp_path / "out")
    assert md_path.exists(), "markdown report must be written"
    text = md_path.read_text(encoding="utf-8")
    assert "Alice Example" in text
    assert "Anthropic" in text
    # Stripe and OpenAI are gaps
    assert "Stripe" in text
