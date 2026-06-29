"""After-grad trajectory module tests (synthetic; no real data)."""

import types

import pandas as pd

from linkedin_sna import trajectory as T


def _conn():
    rows = [
        ("Aria Finance", "Goldman Sachs", "Investment Banking Analyst", "Finance", "Entry-level", 2),
        ("Ben Banker", "Goldman Sachs", "Associate", "Finance", "Senior", 0),
        ("Cara Consult", "Deloitte", "Senior Consultant", "Consulting", "Senior", 1),
        ("Dev Future", "Citi", "Incoming 2027 Summer Analyst", "Finance", "Student/Intern", 0),
        ("Eve Future", "PJT Partners", "Incoming Analyst", "Finance", "Student/Intern", 3),
        ("Fay Campus", "Claremont McKenna College", "Student", "Campus / Claremont", "Student/Intern", 0),
        ("Gus VC", "Counterpart Ventures", "Analyst", "Venture / PE", "Entry-level", 1),
    ]
    return pd.DataFrame([
        {"node_id": f"c{i}", "name": n, "Company": co, "Position": pos,
         "industry": ind, "seniority": sen, "is_connection": True, "msgs_total": m}
        for i, (n, co, pos, ind, sen, m) in enumerate(rows)
    ])


def test_parse_role_stages_and_year():
    assert T.parse_role("Incoming 2027 Summer Analyst", "Student/Intern") == {
        "stage": "Incoming", "future_year": "2027", "incoming": True, "summer": True}
    assert T.parse_role("Summer Analyst", "Student/Intern")["stage"] == "Summer/Intern"
    assert T.parse_role("Investment Banking Analyst", "Entry-level")["stage"] == "Analyst/Entry"
    assert T.parse_role("Managing Director", "C-Level")["stage"] == "Exec/Founder"


def test_destination_map_excludes_campus_and_counts_incoming():
    dm = T.destination_map(_conn())
    assert "Claremont McKenna College" not in dm["top_employers"]  # campus excluded
    assert dm["incoming_count"] == 2
    assert dm["incoming_by_year"].get("2027") == 1
    assert any(x["company"] == "Citi" for x in dm["incoming_class"])


def test_cohort_feeders_and_outlook():
    feeders = T.cohort_feeders(_conn())
    gs = feeders[feeders["company"] == "Goldman Sachs"].iloc[0]
    assert gs["n"] == 2 and gs["warm"]  # 2 people, one senior/messaged → warm
    look = T.outlook(_conn(), exp=None)
    assert any(f["company"] == "Goldman Sachs" for f in look["positioned_for"])


def test_gravity_vs_aspiration_shape():
    exp = types.SimpleNamespace(
        company_follows=pd.DataFrame({"Organization": ["KKR"]}),  # → Finance
        search_queries=pd.DataFrame({"Search Query": []}))
    gva = T.gravity_vs_aspiration(_conn(), exp)
    assert "deltas" in gva and gva["gravity"]
    assert all(-1.0 <= d["delta"] <= 1.0 for d in gva["deltas"])


def test_ladder_sums_and_role_models():
    lad = T.ladder(_conn())
    assert sum(lad.values()) == len(_conn())
    models = T.role_models(_conn())
    # Aria (Goldman analyst, messaged) and Gus (VC analyst) are ahead-of-you templates.
    names = {m["name"] for m in models}
    assert "Aria Finance" in names
    assert all(m["industry"] in ("Finance", "Venture / PE", "Consulting") for m in models)


def test_run_writes_artifacts(tmp_path):
    person = _conn()
    res = T.run(person, exp=None, reports_dir=tmp_path)
    from pathlib import Path
    assert Path(res["report"]).exists()
    txt = Path(res["report"]).read_text()
    assert "after-grad" in txt.lower() and "not a forecast" in txt.lower()
