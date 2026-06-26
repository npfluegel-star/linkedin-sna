"""Warm-intro engine tests (synthetic; no real data)."""

import types

import pandas as pd

from linkedin_sna import warmintro as W


def _conn():
    return pd.DataFrame([
        {"node_id": "c0", "name": "Aaron Alpha", "Company": "Goldman Sachs & Co",
         "Position": "Analyst", "industry": "Finance", "seniority": "Entry-level", "msgs_total": 0},
        {"node_id": "c1", "name": "Beth Beta", "Company": "Goldman Sachs",
         "Position": "VP", "industry": "Finance", "seniority": "VP", "msgs_total": 3},
        {"node_id": "c2", "name": "Cara Gamma", "Company": "Acme Robotics",
         "Position": "Founder", "industry": "Tech / Software", "seniority": "Founder/Owner", "msgs_total": 1},
    ])


def test_norm_and_match():
    assert W.norm_company("Goldman Sachs & Co.") == "goldman sachs"
    assert W.company_matches("Goldman Sachs", "Goldman Sachs & Co")
    assert not W.company_matches("Goldman Sachs", "Acme Robotics")


def test_find_paths_ranks_messaged_senior_first():
    paths = W.find_paths(_conn(), ["Goldman Sachs", "Stripe"])
    gs = paths[paths["target"] == "Goldman Sachs"].iloc[0]
    assert gs["n_connections"] == 2
    # Beth (VP, messaged) should outrank Aaron (entry, not messaged).
    assert gs["best_contact"] == "Beth Beta"
    assert bool(gs["talked"])
    stripe = paths[paths["target"] == "Stripe"].iloc[0]
    assert stripe["n_connections"] == 0  # gap


def test_adjacent_bridges_same_industry():
    bridges = W.adjacent_bridges(_conn(), "Finance")
    assert "Beth Beta" in bridges  # senior + messaged finance contact


def test_derive_targets_filters_person_searches():
    exp = types.SimpleNamespace(
        company_follows=pd.DataFrame({"Organization": ["Hebbia"]}),
        search_queries=pd.DataFrame({"Search Query": (
            ["goldman sachs"] * 4              # real firm (maps to Finance)
            + ["beth beta morgan stanley"] * 4  # person search (contains a connection name)
            + ["intern"] * 9                    # role word (no industry)
        )}),
    )
    targets = W.derive_targets(exp, conn=_conn(), include_searches=True)
    nt = [W.norm_company(t) for t in targets]
    assert "hebbia" in nt                 # follow kept
    assert "goldman sachs" in nt          # real firm search kept
    assert "intern" not in nt             # role word dropped
    assert not any("beth beta" in t for t in nt)  # person search dropped
