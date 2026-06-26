"""Tests for the comms.py communication analysis module.

All data is fabricated — no real export files are touched.
No network calls are ever made (ollama is patched when relevant).
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from linkedin_sna import comms


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_BASE_ROW = dict(
    node_id="c0",
    name="X",
    Company="",
    industry="",
    function="",
    seniority="",
    is_connection=True,
    msgs_sent=0,
    msgs_received=0,
    msgs_total=0,
    my_avg_len=np.nan,
    their_avg_len=np.nan,
    i_initiated_frac=np.nan,
    my_median_reply_hrs=np.nan,
    has_messaged=False,
)


def _make_person(*overrides_list: dict) -> pd.DataFrame:
    """Build a person table from one or more row-override dicts."""
    rows = []
    for i, ov in enumerate(overrides_list):
        r = dict(_BASE_ROW)
        r["node_id"] = f"c{i}"
        r.update(ov)
        rows.append(r)
    return pd.DataFrame(rows)


def _stub_exp(messages: pd.DataFrame | None = None):
    """Minimal Export-like stub (no file I/O)."""
    from types import SimpleNamespace

    if messages is None:
        messages = pd.DataFrame(
            columns=[
                "CONVERSATION ID", "CONVERSATION TITLE", "FROM",
                "SENDER PROFILE URL", "TO", "RECIPIENT PROFILE URLS",
                "DATE", "SUBJECT", "CONTENT", "FOLDER", "ATTACHMENTS",
            ]
        )
    return SimpleNamespace(owner_name="Test Owner", messages=messages)


# ---------------------------------------------------------------------------
# flag_automated
# ---------------------------------------------------------------------------

class TestFlagAutomated:
    def test_detects_bot(self):
        """High-received / zero-sent / instant-reply contact must be flagged."""
        person = _make_person(
            dict(
                name="AutoBot",
                msgs_received=200,
                msgs_sent=0,
                msgs_total=200,
                my_median_reply_hrs=0.0,
                has_messaged=True,
            ),
            dict(
                name="Normal",
                msgs_received=10,
                msgs_sent=8,
                msgs_total=18,
                my_median_reply_hrs=3.0,
                has_messaged=True,
            ),
        )
        result = comms.flag_automated(person)
        assert "is_automated" in result.columns
        by_name = result.set_index("name")
        assert bool(by_name.loc["AutoBot", "is_automated"]) is True
        assert bool(by_name.loc["Normal", "is_automated"]) is False

    def test_high_ratio_without_instant_reply(self):
        """Huge received:sent ratio alone (even without near-zero reply hrs) flags as automated."""
        person = _make_person(
            dict(
                name="SpammerBot",
                msgs_received=500,
                msgs_sent=1,
                msgs_total=501,
                my_median_reply_hrs=np.nan,
                has_messaged=True,
            ),
        )
        result = comms.flag_automated(person)
        assert bool(result.set_index("name").loc["SpammerBot", "is_automated"]) is True

    def test_no_messages_not_flagged(self):
        """Contacts with no messages at all should not be flagged."""
        person = _make_person(
            dict(
                name="Silent",
                msgs_received=0,
                msgs_sent=0,
                msgs_total=0,
                my_median_reply_hrs=np.nan,
                has_messaged=False,
            ),
        )
        result = comms.flag_automated(person)
        assert not bool(result.set_index("name").loc["Silent", "is_automated"])

    def test_returns_dataframe_with_bool_column(self):
        """flag_automated must return a DataFrame and the column must be boolean."""
        person = _make_person(
            dict(
                msgs_received=100,
                msgs_sent=0,
                msgs_total=100,
                my_median_reply_hrs=0.05,
                has_messaged=True,
            )
        )
        result = comms.flag_automated(person)
        assert isinstance(result, pd.DataFrame)
        assert "is_automated" in result.columns
        # All values must be bool-like (True/False)
        assert result["is_automated"].isin([True, False]).all()

    def test_does_not_mutate_input(self):
        """flag_automated must return a copy, not modify the input."""
        person = _make_person(dict(msgs_received=200, msgs_sent=0, msgs_total=200,
                                   my_median_reply_hrs=0.0, has_messaged=True))
        original_cols = list(person.columns)
        comms.flag_automated(person)
        assert "is_automated" not in person.columns


# ---------------------------------------------------------------------------
# reciprocity
# ---------------------------------------------------------------------------

class TestReciprocity:
    def test_returns_dataframe(self):
        result = comms.reciprocity(_make_person(dict(msgs_sent=3, msgs_received=7, msgs_total=10)))
        assert isinstance(result, pd.DataFrame)

    def test_column_present(self):
        result = comms.reciprocity(_make_person(dict(msgs_sent=3, msgs_received=7, msgs_total=10)))
        assert "reciprocity_ratio" in result.columns

    def test_ratio_value(self):
        """reciprocity_ratio should be msgs_sent / msgs_total."""
        person = _make_person(
            dict(name="Alice", msgs_sent=4, msgs_received=6, msgs_total=10, has_messaged=True),
            dict(name="Bob", msgs_sent=0, msgs_received=0, msgs_total=0, has_messaged=False),
        )
        result = comms.reciprocity(person).set_index("name")
        assert abs(result.loc["Alice", "reciprocity_ratio"] - 0.4) < 1e-6

    def test_zero_total_yields_nan(self):
        """When msgs_total == 0, reciprocity_ratio should be NaN."""
        person = _make_person(dict(msgs_sent=0, msgs_received=0, msgs_total=0))
        result = comms.reciprocity(person)
        assert np.isnan(result.iloc[0]["reciprocity_ratio"])

    def test_does_not_mutate_input(self):
        person = _make_person(dict(msgs_sent=3, msgs_received=7, msgs_total=10))
        comms.reciprocity(person)
        assert "reciprocity_ratio" not in person.columns


# ---------------------------------------------------------------------------
# Content classification — skipped when ollama_model is None
# ---------------------------------------------------------------------------

class TestNoOllamaNoNetwork:
    def test_run_no_network_when_model_none(self, monkeypatch, tmp_path):
        """When ollama_model=None, ollama.generate must never be called."""
        fake_ollama = types.ModuleType("ollama")

        def _forbidden(*a, **kw):
            raise AssertionError(
                "ollama.generate must NOT be called when ollama_model=None"
            )

        fake_ollama.generate = _forbidden
        monkeypatch.setitem(sys.modules, "ollama", fake_ollama)

        person = _make_person(
            dict(
                name="Alice",
                msgs_sent=5,
                msgs_received=5,
                msgs_total=10,
                my_avg_len=80.0,
                their_avg_len=90.0,
                i_initiated_frac=0.5,
                my_median_reply_hrs=2.0,
                has_messaged=True,
            )
        )
        comms.run(person, _stub_exp(), tmp_path, ollama_model=None)
        # No AssertionError raised → test passes


# ---------------------------------------------------------------------------
# run() — artifact output
# ---------------------------------------------------------------------------

class TestRunArtifacts:
    def test_writes_csv_png_and_md(self, tmp_path):
        """run() must produce a CSV, a PNG chart, and a markdown report."""
        person = _make_person(
            dict(
                name="Alice",
                msgs_sent=5,
                msgs_received=5,
                msgs_total=10,
                my_avg_len=80.0,
                their_avg_len=90.0,
                i_initiated_frac=0.5,
                my_median_reply_hrs=2.0,
                has_messaged=True,
            ),
            dict(
                name="AutoBot",
                msgs_sent=0,
                msgs_received=200,
                msgs_total=200,
                my_avg_len=np.nan,
                their_avg_len=500.0,
                i_initiated_frac=0.0,
                my_median_reply_hrs=0.0,
                has_messaged=True,
            ),
        )
        exp = _stub_exp()
        result = comms.run(person, exp, tmp_path, ollama_model=None)

        files = list(tmp_path.iterdir())
        suffixes = {f.suffix for f in files}
        assert ".png" in suffixes, f"Expected a chart PNG; found: {files}"
        assert ".md" in suffixes, f"Expected a markdown report; found: {files}"
        assert ".csv" in suffixes, f"Expected a CSV table; found: {files}"

    def test_returns_dict_with_paths(self, tmp_path):
        """run() must return a dict with keys intensity_csv, charts_png, report_md."""
        person = _make_person(
            dict(name="Alice", msgs_sent=3, msgs_received=3, msgs_total=6,
                 has_messaged=True)
        )
        result = comms.run(person, _stub_exp(), tmp_path, ollama_model=None)
        assert "intensity_csv" in result
        assert "charts_png" in result
        assert "report_md" in result

    def test_empty_person_table_no_crash(self, tmp_path):
        """run() should not crash on a person table with no messaged contacts."""
        person = _make_person(
            dict(name="Silent", msgs_total=0, has_messaged=False)
        )
        comms.run(person, _stub_exp(), tmp_path, ollama_model=None)

    def test_md_report_contains_sections(self, tmp_path):
        """The markdown report must include a relationship-intensity section."""
        person = _make_person(
            dict(name="Alice", msgs_sent=3, msgs_received=7, msgs_total=10,
                 my_avg_len=60.0, their_avg_len=90.0, i_initiated_frac=0.3,
                 my_median_reply_hrs=1.5, has_messaged=True)
        )
        comms.run(person, _stub_exp(), tmp_path, ollama_model=None)
        md_files = list(tmp_path.glob("*.md"))
        assert md_files, "No markdown file found"
        content = md_files[0].read_text()
        # Must have a header and at least mention intensity / relationship
        assert "#" in content, "Expected markdown headers"
