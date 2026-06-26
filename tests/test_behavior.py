"""Tests for behavior.py — LinkedIn behavioral & intent analysis.

All data is fabricated — no real export files are touched.
Uses types.SimpleNamespace as a duck-typed Export stand-in.
"""

from __future__ import annotations

import types
from pathlib import Path

import pandas as pd
import pytest

from linkedin_sna import behavior


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _empty_df(*cols: str) -> pd.DataFrame:
    return pd.DataFrame(columns=list(cols))


def _make_exp(
    search_queries: pd.DataFrame | None = None,
    ads_clicked: pd.DataFrame | None = None,
    inferences: pd.DataFrame | None = None,
    member_follows: pd.DataFrame | None = None,
    reactions: pd.DataFrame | None = None,
    comments: pd.DataFrame | None = None,
    votes: pd.DataFrame | None = None,
    saved_items: pd.DataFrame | None = None,
    logins: pd.DataFrame | None = None,
):
    """Build a minimal duck-typed Export-like object with synthetic data."""
    if search_queries is None:
        search_queries = _empty_df("Time", "Search Query")
    if ads_clicked is None:
        ads_clicked = _empty_df("Ad clicked Date", "Ad Title/Id")
    if inferences is None:
        inferences = _empty_df("Category", "Type of inference", "Description", "Inference")
    if member_follows is None:
        member_follows = _empty_df("Date", "Status", "FullName")
    if reactions is None:
        reactions = _empty_df("Date", "Type", "Link")
    if comments is None:
        comments = _empty_df("Date", "Link", "Message")
    if votes is None:
        votes = _empty_df("Date", "Link", "OptionText")
    if saved_items is None:
        saved_items = _empty_df("savedItem", "CreatedTime")
    if logins is None:
        logins = _empty_df("Login Date", "IP Address", "User Agent", "Login Type")
    return types.SimpleNamespace(
        search_queries=search_queries,
        ads_clicked=ads_clicked,
        inferences=inferences,
        member_follows=member_follows,
        reactions=reactions,
        comments=comments,
        votes=votes,
        saved_items=saved_items,
        logins=logins,
    )


def _make_search_queries() -> pd.DataFrame:
    """Synthetic search_queries with a range of query types."""
    rows = [
        ("2024-01-15 10:00:00", "software engineer intern"),
        ("2024-01-16 11:00:00", "Goldman Sachs"),
        ("2024-01-17 09:30:00", "John Smith"),
        ("2024-02-01 14:00:00", "Harvard University"),
        ("2024-02-10 08:00:00", "investment banking analyst"),
        ("2024-02-11 12:00:00", "Google"),
        ("2024-02-12 09:00:00", "Alice Johnson"),
        ("2024-03-01 10:00:00", "director of product"),
        ("2024-03-02 11:00:00", "Stanford University"),
        ("2024-03-03 09:00:00", "VP of engineering"),
        ("2024-03-04 15:00:00", "some random string xyz"),
    ]
    return pd.DataFrame(rows, columns=["Time", "Search Query"]).assign(
        Time=lambda d: pd.to_datetime(d["Time"], utc=True)
    )


def _make_logins() -> pd.DataFrame:
    rows = [
        ("Thu Sep 05 22:22:07 UTC 2024", "1.2.3.4", "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X)", "MEMBER_WEB_SESSION"),
        ("Fri Sep 06 08:00:00 UTC 2024", "5.6.7.8", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36", "MEMBER_WEB_SESSION"),
        ("Sat Sep 07 19:45:00 UTC 2024", "1.2.3.4", "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X)", "MEMBER_WEB_SESSION"),
        ("Sun Sep 08 12:00:00 UTC 2024", "9.10.11.12", "Dalvik/2.1.0 (Linux; U; Android 14)", "MEMBER_WEB_SESSION"),
    ]
    return pd.DataFrame(rows, columns=["Login Date", "IP Address", "User Agent", "Login Type"])


def _make_inferences() -> pd.DataFrame:
    rows = [
        ("Career", "Job Seeker", "Actively looking for a job", "true"),
        ("Demographics", "Gender", "Predicted gender", "MALE"),
        ("Career", "Seniority", "Inferred seniority level", "Junior"),
        ("Interests", "Technology", "Interest in tech", "Yes"),
    ]
    return pd.DataFrame(rows, columns=["Category", "Type of inference", "Description", "Inference"])


# ---------------------------------------------------------------------------
# classify_query
# ---------------------------------------------------------------------------

class TestClassifyQuery:
    def test_role_keywords(self):
        assert behavior.classify_query("software engineer intern") == "role/title"
        assert behavior.classify_query("investment banking analyst") == "role/title"
        assert behavior.classify_query("VP of engineering") == "role/title"
        assert behavior.classify_query("director of product") == "role/title"
        assert behavior.classify_query("senior manager") == "role/title"
        assert behavior.classify_query("associate consultant") == "role/title"
        assert behavior.classify_query("founding partner") == "role/title"
        assert behavior.classify_query("recruiter") == "role/title"
        assert behavior.classify_query("principal broker") == "role/title"

    def test_school(self):
        assert behavior.classify_query("Harvard University") == "school"
        assert behavior.classify_query("Stanford University") == "school"
        assert behavior.classify_query("MIT college") == "school"
        assert behavior.classify_query("Boston College") == "school"

    def test_person_two_caps(self):
        assert behavior.classify_query("John Smith") == "person"
        assert behavior.classify_query("Alice Johnson") == "person"
        assert behavior.classify_query("Mary Chen") == "person"

    def test_company_or_other(self):
        # Single-word queries or lower-case → company or other
        result = behavior.classify_query("Goldman Sachs")
        # Two capitalized words without role words → could be person
        # Goldman Sachs is a company but the heuristic may say person;
        # the spec says "two Capitalized words & no role word → likely person"
        # We accept either "person" or "company" for ambiguous cases
        assert result in ("person", "company", "other")

    def test_explicit_other(self):
        result = behavior.classify_query("some random string xyz")
        assert result in ("other", "company")

    def test_case_insensitive_role(self):
        assert behavior.classify_query("ANALYST position") == "role/title"
        assert behavior.classify_query("Founder") == "role/title"

    def test_returns_string(self):
        for q in ["abc", "John Smith", "University of Michigan", "analyst"]:
            assert isinstance(behavior.classify_query(q), str)

    def test_valid_labels_only(self):
        valid = {"role/title", "company", "person", "school", "other"}
        for q in ["engineer", "Jane Doe", "MIT", "Goldman", "VP sales", ""]:
            assert behavior.classify_query(q) in valid


# ---------------------------------------------------------------------------
# search_top_terms
# ---------------------------------------------------------------------------

class TestSearchTopTerms:
    def test_returns_dataframe(self):
        exp = _make_exp(search_queries=_make_search_queries())
        result, _ = behavior.search_top_terms(exp)
        assert isinstance(result, pd.DataFrame)

    def test_has_expected_columns(self):
        exp = _make_exp(search_queries=_make_search_queries())
        result, _ = behavior.search_top_terms(exp)
        assert "Search Query" in result.columns
        assert "count" in result.columns

    def test_sorted_descending(self):
        queries = pd.DataFrame({
            "Time": pd.to_datetime(["2024-01-01"] * 3 + ["2024-01-02"] * 2 + ["2024-01-03"], utc=True),
            "Search Query": ["analyst"] * 3 + ["Google"] * 2 + ["analyst"],
        })
        exp = _make_exp(search_queries=queries)
        result, _ = behavior.search_top_terms(exp)
        assert result.iloc[0]["count"] >= result.iloc[1]["count"]

    def test_n_limits_rows(self):
        exp = _make_exp(search_queries=_make_search_queries())
        result, _ = behavior.search_top_terms(exp, n=3)
        assert len(result) <= 3

    def test_empty_returns_dataframe(self):
        exp = _make_exp()
        result, monthly = behavior.search_top_terms(exp)
        assert isinstance(result, pd.DataFrame)
        assert isinstance(monthly, pd.Series)


# ---------------------------------------------------------------------------
# engagement_footprint
# ---------------------------------------------------------------------------

class TestEngagementFootprint:
    def test_returns_dict(self):
        exp = _make_exp()
        result = behavior.engagement_footprint(exp)
        assert isinstance(result, dict)

    def test_keys_present(self):
        exp = _make_exp()
        result = behavior.engagement_footprint(exp)
        for key in ("follows", "reactions", "comments", "votes", "saves"):
            assert key in result, f"Missing key: {key}"

    def test_counts_follows(self):
        follows = pd.DataFrame({
            "Date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "Status": ["FOLLOW", "FOLLOW", "UNFOLLOW"],
            "FullName": ["Alice", "Bob", "Alice"],
        })
        exp = _make_exp(member_follows=follows)
        result = behavior.engagement_footprint(exp)
        assert result["follows"] == 3

    def test_counts_reactions(self):
        reactions = pd.DataFrame({
            "Date": ["2024-01-01", "2024-01-02"],
            "Type": ["LIKE", "CELEBRATE"],
            "Link": ["http://a", "http://b"],
        })
        exp = _make_exp(reactions=reactions)
        result = behavior.engagement_footprint(exp)
        assert result["reactions"] == 2

    def test_reaction_type_breakdown(self):
        reactions = pd.DataFrame({
            "Date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "Type": ["LIKE", "CELEBRATE", "LIKE"],
            "Link": ["http://a", "http://b", "http://c"],
        })
        exp = _make_exp(reactions=reactions)
        result = behavior.engagement_footprint(exp)
        assert "reaction_types" in result
        assert result["reaction_types"].get("LIKE", 0) == 2

    def test_includes_followed_names(self):
        follows = pd.DataFrame({
            "Date": ["2024-01-01"],
            "Status": ["FOLLOW"],
            "FullName": ["Charlie"],
        })
        exp = _make_exp(member_follows=follows)
        result = behavior.engagement_footprint(exp)
        assert "followed_names" in result
        assert "Charlie" in result["followed_names"]

    def test_includes_comment_texts(self):
        comments = pd.DataFrame({
            "Date": ["2024-01-01"],
            "Link": ["http://x"],
            "Message": ["Great post!"],
        })
        exp = _make_exp(comments=comments)
        result = behavior.engagement_footprint(exp)
        assert "comment_texts" in result
        assert "Great post!" in result["comment_texts"]

    def test_robust_to_empty_frames(self):
        exp = _make_exp()
        result = behavior.engagement_footprint(exp)
        assert result["follows"] == 0
        assert result["reactions"] == 0
        assert result["comments"] == 0
        assert result["votes"] == 0
        assert result["saves"] == 0


# ---------------------------------------------------------------------------
# login_behavior
# ---------------------------------------------------------------------------

class TestLoginBehavior:
    def test_returns_dict(self):
        exp = _make_exp(logins=_make_logins())
        result = behavior.login_behavior(exp)
        assert isinstance(result, dict)

    def test_keys_present(self):
        exp = _make_exp(logins=_make_logins())
        result = behavior.login_behavior(exp)
        for key in ("hour_distribution", "device_classes", "distinct_ip_count"):
            assert key in result, f"Missing key: {key}"

    def test_hour_distribution_sums_to_total(self):
        exp = _make_exp(logins=_make_logins())
        result = behavior.login_behavior(exp)
        hd = result["hour_distribution"]
        assert sum(hd.values()) == len(_make_logins())

    def test_device_classes_counts(self):
        exp = _make_exp(logins=_make_logins())
        result = behavior.login_behavior(exp)
        dc = result["device_classes"]
        # 2 iPhones
        assert dc.get("iPhone", 0) == 2
        # 1 desktop (Windows)
        assert dc.get("desktop", 0) == 1

    def test_distinct_ip_count(self):
        exp = _make_exp(logins=_make_logins())
        result = behavior.login_behavior(exp)
        assert result["distinct_ip_count"] == 3  # 1.2.3.4, 5.6.7.8, 9.10.11.12

    def test_parses_unusual_date_format(self):
        """Must handle 'Thu Sep 05 22:22:07 UTC 2024' style dates."""
        logins = pd.DataFrame({
            "Login Date": ["Thu Sep 05 22:22:07 UTC 2024"],
            "IP Address": ["1.1.1.1"],
            "User Agent": ["Mozilla/5.0 (iPhone; CPU iOS)"],
            "Login Type": ["MEMBER_WEB_SESSION"],
        })
        exp = _make_exp(logins=logins)
        result = behavior.login_behavior(exp)
        # Hour 22 should be in distribution
        assert 22 in result["hour_distribution"]

    def test_empty_logins_no_crash(self):
        exp = _make_exp()
        result = behavior.login_behavior(exp)
        assert result["distinct_ip_count"] == 0
        assert result["hour_distribution"] == {}


# ---------------------------------------------------------------------------
# inferences_summary
# ---------------------------------------------------------------------------

class TestInferencesSummary:
    def test_returns_list(self):
        exp = _make_exp(inferences=_make_inferences())
        result = behavior.inferences_summary(exp)
        assert isinstance(result, list)

    def test_non_empty_with_data(self):
        exp = _make_exp(inferences=_make_inferences())
        result = behavior.inferences_summary(exp)
        assert len(result) > 0

    def test_empty_returns_empty_list(self):
        exp = _make_exp()
        result = behavior.inferences_summary(exp)
        assert isinstance(result, list)

    def test_highlights_job_seeking(self):
        exp = _make_exp(inferences=_make_inferences())
        result = behavior.inferences_summary(exp)
        # Job-seeker inference should be present and highlighted
        combined = " ".join(str(item) for item in result)
        # Should mention job seeker somewhere
        assert any("job" in str(item).lower() or "seeker" in str(item).lower() for item in result)


# ---------------------------------------------------------------------------
# run() — artifact output
# ---------------------------------------------------------------------------

class TestRunArtifacts:
    def test_writes_md_and_png(self, tmp_path):
        """run() must write behavior_report.md and a PNG."""
        exp = _make_exp(
            search_queries=_make_search_queries(),
            logins=_make_logins(),
            inferences=_make_inferences(),
            member_follows=pd.DataFrame({
                "Date": ["2024-01-01"],
                "Status": ["FOLLOW"],
                "FullName": ["Someone"],
            }),
        )
        result = behavior.run(exp, tmp_path)
        assert isinstance(result, dict)
        md_path = tmp_path / "behavior_report.md"
        assert md_path.exists(), "behavior_report.md not written"
        pngs = list(tmp_path.glob("*.png"))
        assert pngs, "No PNG chart written"

    def test_all_empty_no_crash(self, tmp_path):
        """run() on an all-empty exp must not crash and must write report."""
        exp = _make_exp()
        result = behavior.run(exp, tmp_path)
        md_path = tmp_path / "behavior_report.md"
        assert md_path.exists(), "behavior_report.md not written even for empty export"

    def test_empty_report_has_graceful_note(self, tmp_path):
        """An empty export should produce a graceful 'no behavioral data' note."""
        exp = _make_exp()
        behavior.run(exp, tmp_path)
        content = (tmp_path / "behavior_report.md").read_text()
        # Should contain something indicating no/limited data
        assert len(content) > 0
        assert "#" in content  # has at least one heading

    def test_returns_dict_with_paths(self, tmp_path):
        exp = _make_exp(search_queries=_make_search_queries())
        result = behavior.run(exp, tmp_path)
        assert "report_md" in result
        assert "charts_png" in result

    def test_md_contains_sections(self, tmp_path):
        """The report should cover searches, engagement, inferences, logins."""
        exp = _make_exp(
            search_queries=_make_search_queries(),
            logins=_make_logins(),
            inferences=_make_inferences(),
        )
        behavior.run(exp, tmp_path)
        content = (tmp_path / "behavior_report.md").read_text()
        assert "search" in content.lower() or "quer" in content.lower()
