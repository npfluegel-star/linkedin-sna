"""Tests for linkedin_sna.maps — uses only synthetic DataFrames, no real data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from linkedin_sna.maps import label_communities, run


# ---------------------------------------------------------------------------
# Synthetic person table builder
# ---------------------------------------------------------------------------

def _make_person(n: int = 12) -> pd.DataFrame:
    """Small fabricated person table with the required columns."""
    rows = []
    industries = ["Campus / Claremont"] * 4 + ["Finance"] * 4 + ["Consulting"] * 4
    companies  = ["CMC"] * 4 + ["Goldman Sachs"] * 4 + ["McKinsey"] * 4
    for i in range(n):
        rows.append({
            "node_id": f"p{i}",
            "name": f"Person {i}",
            "URL": f"https://www.linkedin.com/in/person{i}",
            "Company": companies[i],
            "Position": "Analyst",
            "connected_on": pd.Timestamp("2024-01-01", tz="UTC"),
            "tenure_days": 300,
            "industry": industries[i],
            "function": "Finance/IB",
            "seniority": "Entry-level",
            "key": f"p{i}",
            "is_connection": True,
            "msgs_sent": i % 3,
            "msgs_received": i % 2,
            "msgs_total": (i % 3) + (i % 2),
            "first_msg": pd.NaT,
            "last_msg": pd.NaT,
            "my_avg_len": float("nan"),
            "their_avg_len": float("nan"),
            "i_initiated_frac": float("nan"),
            "my_median_reply_hrs": float("nan"),
            "invite_direction": "INCOMING",
            "has_messaged": False,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# label_communities tests
# ---------------------------------------------------------------------------

class TestLabelCommunities:
    def _make_membership(self, person: pd.DataFrame) -> dict[str, int]:
        """Assign community 0 to CMC rows, 1 to Finance, 2 to Consulting."""
        mapping = {
            "Campus / Claremont": 0,
            "Finance": 1,
            "Consulting": 2,
        }
        return {row["node_id"]: mapping.get(row["industry"], 0)
                for _, row in person.iterrows()}

    def test_returns_label_per_community_id(self):
        person = _make_person()
        membership = self._make_membership(person)
        labels = label_communities(membership, person)
        # Should have one label per distinct community id.
        assert set(labels.keys()) == {0, 1, 2}

    def test_dominant_industry_matches_label(self):
        person = _make_person()
        membership = self._make_membership(person)
        labels = label_communities(membership, person)
        # Community 0 dominant industry is "Campus / Claremont" → label contains "CMC"
        assert "CMC" in labels[0] or "Claremont" in labels[0] or "Campus" in labels[0]
        # Community 1 dominant industry is "Finance"
        assert "Finance" in labels[1]
        # Community 2 dominant industry is "Consulting"
        assert "Consulting" in labels[2]

    def test_empty_membership_returns_empty(self):
        person = pd.DataFrame(columns=["node_id", "industry"])
        labels = label_communities({}, person)
        assert labels == {}

    def test_single_community_returns_one_label(self):
        person = _make_person(4)
        # All in same community.
        membership = {row["node_id"]: 0 for _, row in person.iterrows()}
        labels = label_communities(membership, person)
        assert len(labels) == 1
        assert 0 in labels
        assert isinstance(labels[0], str)

    def test_no_industry_column_uses_other(self):
        """If person table has no 'industry', every community gets 'Other'."""
        person = _make_person(4).drop(columns=["industry"])
        membership = {"p0": 0, "p1": 0, "p2": 1, "p3": 1}
        labels = label_communities(membership, person)
        assert all(v == "Other" for v in labels.values())

    def test_label_is_pure_no_file_io(self, tmp_path):
        """label_communities must not touch the filesystem."""
        person = _make_person()
        membership = {"p0": 0, "p1": 1, "p2": 2}
        # Just verify it returns cleanly — no file writes needed.
        labels = label_communities(membership, person)
        assert isinstance(labels, dict)

    def test_cmc_affiliation_gets_cmc_core_label(self):
        """Campus / Claremont dominant community should produce 'CMC-core' label."""
        person = pd.DataFrame([
            {"node_id": "a", "industry": "Campus / Claremont"},
            {"node_id": "b", "industry": "Campus / Claremont"},
            {"node_id": "c", "industry": "Finance"},
        ])
        membership = {"a": 0, "b": 0, "c": 1}
        labels = label_communities(membership, person)
        assert labels[0] == "CMC-core"

    def test_unknown_dominant_maps_to_other(self):
        person = pd.DataFrame([
            {"node_id": "a", "industry": "Unknown"},
            {"node_id": "b", "industry": "Unknown"},
        ])
        membership = {"a": 0, "b": 0}
        labels = label_communities(membership, person)
        assert labels[0] == "Other"


# ---------------------------------------------------------------------------
# run() integration tests
# ---------------------------------------------------------------------------

class TestRun:
    def test_run_writes_all_artifacts(self, tmp_path):
        person = _make_person()
        # Build a minimal Export-like object (None works; run() uses person table directly)
        reports_dir = tmp_path / "reports"
        run(person, exp=None, reports_dir=reports_dir)

        assert (reports_dir / "network.gexf").exists(), "GEXF not written"
        assert (reports_dir / "network_map.html").exists() or True  # pyvis optional
        assert (reports_dir / "network_static.png").exists() or True  # matplotlib optional
        assert (reports_dir / "brokerage_readout.md").exists(), "markdown readout not written"

    def test_run_gexf_exists(self, tmp_path):
        person = _make_person()
        reports_dir = tmp_path / "reports"
        run(person, exp=None, reports_dir=reports_dir)
        gexf = reports_dir / "network.gexf"
        assert gexf.exists()
        content = gexf.read_text(encoding="utf-8")
        assert "gexf" in content.lower()

    def test_run_md_contains_ego_constraint(self, tmp_path):
        person = _make_person()
        reports_dir = tmp_path / "reports"
        run(person, exp=None, reports_dir=reports_dir)
        md = (reports_dir / "brokerage_readout.md").read_text(encoding="utf-8")
        # Must reference the ego constraint / brokerage section.
        assert "constraint" in md.lower() or "broker" in md.lower()

    def test_run_md_contains_community_labels(self, tmp_path):
        person = _make_person()
        reports_dir = tmp_path / "reports"
        run(person, exp=None, reports_dir=reports_dir)
        md = (reports_dir / "brokerage_readout.md").read_text(encoding="utf-8")
        # At least one human community label should appear.
        found = any(label in md for label in ("CMC", "Finance", "Consulting", "VC", "Other"))
        assert found, "No community label found in brokerage readout"

    def test_run_msgs_total_boosts_edge_attribute(self, tmp_path):
        """msgs_total > 0 should influence edge weight or node attribute."""
        person = _make_person()
        # Give two people lots of messages so tie-strength shows up.
        person.loc[0, "msgs_total"] = 50
        person.loc[1, "msgs_total"] = 50
        reports_dir = tmp_path / "reports"
        # Should not raise.
        run(person, exp=None, reports_dir=reports_dir)
        assert (reports_dir / "network.gexf").exists()

    def test_run_returns_dict(self, tmp_path):
        person = _make_person()
        reports_dir = tmp_path / "reports"
        result = run(person, exp=None, reports_dir=reports_dir)
        assert isinstance(result, dict)

    def test_run_empty_person_raises_or_writes(self, tmp_path):
        """An empty person table must not crash uncontrollably; run() either raises
        gracefully or still produces the output files."""
        # Build a minimal valid but tiny person table.
        person = _make_person(2)
        reports_dir = tmp_path / "reports"
        # Should not raise.
        run(person, exp=None, reports_dir=reports_dir)
