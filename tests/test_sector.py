"""Sector-lens tests (synthetic; no real data)."""

import types

import pandas as pd

from linkedin_sna import sector as S


def _conn():
    rows = [
        ("Tia Tech", "Anthropic", "ML Engineer", "Unknown", "Senior", 1),       # keyword match
        ("Sam Soft", "Acme Software", "Engineer", "Tech / Software", "IC", 0),   # industry + keyword
        ("Ada Apple", "Apple", "Incoming 2027 Product Intern", "Tech / Software", "Student/Intern", 0),
        ("Fin Bank", "Goldman Sachs", "Analyst", "Finance", "Entry-level", 2),   # not tech
        ("Cara Consult", "Deloitte", "Consultant", "Consulting", "Senior", 0),   # not tech
    ]
    return pd.DataFrame([
        {"node_id": f"c{i}", "name": n, "Company": co, "Position": p,
         "industry": ind, "seniority": sen, "is_connection": True, "msgs_total": m}
        for i, (n, co, p, ind, sen, m) in enumerate(rows)
    ])


def test_in_sector_industry_and_keyword():
    tech = S.SECTORS["tech"]
    assert S.in_sector("Anthropic", "Unknown", tech)          # keyword
    assert S.in_sector("Whatever", "Tech / Software", tech)   # industry
    assert not S.in_sector("Goldman Sachs", "Finance", tech)


def test_sector_slice_and_standing():
    conn = _conn()
    sl = S.sector_slice(conn, S.SECTORS["tech"])
    assert set(sl["name"]) == {"Tia Tech", "Sam Soft", "Ada Apple"}
    standing = dict(S.sector_standing(conn))
    assert standing["Tech (broad)"] == 3 and standing["Finance & IB"] == 1


def test_analyze_footholds_incoming_gaps():
    exp = types.SimpleNamespace(
        company_follows=pd.DataFrame({"Organization": ["Hebbia"]}),  # tech firm, no connection
        search_queries=pd.DataFrame({"Search Query": []}))
    a = S.analyze(_conn(), exp, "tech")
    assert a["n_foothold"] == 3
    assert any(x["company"] == "Apple" for x in a["incoming"])  # Ada is incoming
    assert "Hebbia" in a["gaps"]                                 # followed tech firm, a gap


def test_run_writes_report(tmp_path):
    res = S.run(_conn(), exp=None, reports_dir=tmp_path, sector="tech")
    from pathlib import Path
    assert Path(res["report"]).exists() and res["report"].endswith("tech_report.md")
    assert res["n_foothold"] == 3


def test_unknown_sector_raises(tmp_path):
    import pytest
    with pytest.raises(ValueError):
        S.run(_conn(), None, tmp_path, sector="nonsense")
