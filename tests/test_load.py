"""Guards the LinkedIn export-format quirks: preamble skipping and date parsing."""

from pathlib import Path

import pandas as pd

from linkedin_sna.load import load_connections

SAMPLE = Path(__file__).resolve().parents[1] / "data/raw/Connections.sample.csv"


def _write(tmp_path, text):
    p = tmp_path / "Connections.csv"
    p.write_text(text, encoding="utf-8")
    return p


def test_skips_notes_preamble(tmp_path):
    csv = (
        "Notes:\n"
        '"Some explanatory note from LinkedIn."\n'
        "\n"
        "First Name,Last Name,URL,Email Address,Company,Position,Connected On\n"
        "Ada,Lovelace,http://x,,Analytical Engines,Mathematician,01 Jan 2020\n"
        "Alan,Turing,http://y,,Bletchley,Cryptanalyst,02 Feb 2021\n"
    )
    df = load_connections(_write(tmp_path, csv), today="2024-01-01")
    assert len(df) == 2
    assert list(df["First Name"]) == ["Ada", "Alan"]
    assert "node_id" in df.columns and df["node_id"].is_unique


def test_handles_no_preamble(tmp_path):
    csv = (
        "First Name,Last Name,URL,Email Address,Company,Position,Connected On\n"
        "Grace,Hopper,http://z,,Navy,Rear Admiral,03 Mar 2022\n"
    )
    df = load_connections(_write(tmp_path, csv), today="2024-01-01")
    assert len(df) == 1
    assert df.iloc[0]["name"] == "Grace Hopper"


def test_parses_dates_and_tenure(tmp_path):
    csv = (
        "First Name,Last Name,URL,Email Address,Company,Position,Connected On\n"
        "Katherine,Johnson,http://z,,NASA,Mathematician,01 Jan 2023\n"
    )
    df = load_connections(_write(tmp_path, csv), today="2024-01-01")
    assert df.iloc[0]["connected_on"] == pd.Timestamp("2023-01-01")
    assert df.iloc[0]["tenure_days"] == 365


def test_drops_rows_without_affiliation(tmp_path):
    csv = (
        "First Name,Last Name,URL,Email Address,Company,Position,Connected On\n"
        "No,Affiliation,http://z,,,,01 Jan 2023\n"
        "Has,Company,http://z,,Acme,,01 Jan 2023\n"
    )
    df = load_connections(_write(tmp_path, csv), today="2024-01-01")
    assert len(df) == 1
    assert df.iloc[0]["name"] == "Has Company"


def test_sample_loads():
    df = load_connections(SAMPLE, today="2024-06-01")
    assert len(df) == 37
    assert df["node_id"].is_unique
