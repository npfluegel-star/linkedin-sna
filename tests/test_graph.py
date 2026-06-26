"""Graph-construction sanity checks, incl. the star-graph and clique-size invariants."""

import math

import networkx as nx
import pandas as pd

from linkedin_sna.graph import build_graph


def _df(rows):
    df = pd.DataFrame(rows)
    df["node_id"] = [f"c{i}" for i in range(len(df))]
    df["name"] = df["node_id"]
    return df


def test_company_clique_edge_count():
    # 4 people at one company, 2 at another → C(4,2) + C(2,2) = 6 + 1 = 7 edges,
    # assuming no cross-links from industry/function (left Unknown/Other here).
    df = _df([
        {"Company": "Acme", "industry": "Unknown", "function": "Other"},
        {"Company": "Acme", "industry": "Unknown", "function": "Other"},
        {"Company": "Acme", "industry": "Unknown", "function": "Other"},
        {"Company": "Acme", "industry": "Unknown", "function": "Other"},
        {"Company": "Globex", "industry": "Unknown", "function": "Other"},
        {"Company": "Globex", "industry": "Unknown", "function": "Other"},
    ])
    built = build_graph(df)
    n = 4
    assert built.projected.number_of_edges() == math.comb(n, 2) + math.comb(2, 2)


def test_with_ego_is_a_superset_star():
    df = _df([
        {"Company": "Acme", "industry": "Tech", "function": "Engineering"},
        {"Company": "Globex", "industry": "Finance", "function": "Finance"},
        {"Company": "Initech", "industry": "Consulting", "function": "Operations"},
    ])
    built = build_graph(df)
    # EGO connects to all three alters.
    assert built.with_ego.degree("EGO") == 3
    # With no shared affiliations among alters, the projected graph has no edges —
    # so ego's betweenness in the with-ego graph is ~1 (the classic star problem).
    btw = nx.betweenness_centrality(built.with_ego)
    assert btw["EGO"] == max(btw.values())
    assert btw["EGO"] > 0.9


def test_skips_oversized_groups():
    rows = [{"Company": f"co{i}", "industry": "Tech", "function": "Other"} for i in range(10)]
    df = _df(rows)
    built = build_graph(df, max_group_size=5)
    # The 10-person "Tech" industry block exceeds the cap and is skipped → no edges.
    assert built.projected.number_of_edges() == 0
    assert any(aff == "industry" and val == "Tech" for aff, val, _ in built.skipped_groups)


def test_weights_accumulate():
    # Two people sharing company AND function get a heavier edge than sharing one only.
    df = _df([
        {"Company": "Acme", "industry": "Tech", "function": "Engineering"},
        {"Company": "Acme", "industry": "Tech", "function": "Engineering"},
    ])
    built = build_graph(df)
    u, v = "c0", "c1"
    # company(1.0) + function(0.25) = 1.25 (industry "Tech" group has only 2 → also adds 0.15)
    assert built.projected[u][v]["weight"] > 1.0
