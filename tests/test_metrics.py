"""Metric-bounds and correctness checks (Blau, IQV, brokerage, structural holes)."""

import networkx as nx
import pandas as pd

from linkedin_sna import metrics as M


def test_blau_bounds_and_extremes():
    assert M.blau_index(["a", "a", "a"]) == 0.0          # homogeneous
    # Two equally-sized categories → 1 - (0.25 + 0.25) = 0.5
    assert abs(M.blau_index(["a", "a", "b", "b"]) - 0.5) < 1e-9
    # Four singletons → 1 - 4*(0.25^2) = 0.75 = 1 - 1/K, the max for K=4
    assert abs(M.blau_index(["a", "b", "c", "d"]) - 0.75) < 1e-9


def test_iqv_normalises_to_one_at_uniform():
    assert abs(M.iqv(["a", "b", "c", "d"]) - 1.0) < 1e-9
    assert M.iqv(["a", "a", "a"]) == 0.0


def test_blau_excludes_unknown():
    # Unknown is dropped, leaving a homogeneous "a" set.
    assert M.blau_index(["a", "a", "Unknown", ""]) == 0.0


def test_composition_report_shape():
    df = pd.DataFrame({"industry": ["Tech", "Tech", "Finance"], "function": ["Eng", "Eng", "Eng"]})
    rep = M.composition_report(df, columns=("industry", "function"))
    assert set(rep) == {"industry", "function"}
    assert rep["function"]["blau"] == 0.0
    assert 0.0 < rep["industry"]["blau"] <= 0.75


def _triad_graph():
    # Open triad a-v-b (a,b not adjacent); a,v,b in distinct groups → a liaison for v.
    G = nx.Graph()
    G.add_edge("v", "a")
    G.add_edge("v", "b")
    for n in ("a", "v", "b"):
        G.nodes[n]["name"] = n
    return G


def test_gould_fernandez_liaison():
    G = _triad_graph()
    membership = {"a": 0, "v": 1, "b": 2}
    bro = M.gould_fernandez_brokerage(G, membership).set_index("node_id")
    assert bro.loc["v", "liaison"] == 1
    assert bro.loc["v", "total_brokerage"] == 1
    # Leaf nodes have no pair of neighbours to broker.
    assert bro.loc["a", "total_brokerage"] == 0


def test_gould_fernandez_coordinator():
    G = _triad_graph()
    membership = {"a": 0, "v": 0, "b": 0}  # all same group
    bro = M.gould_fernandez_brokerage(G, membership).set_index("node_id")
    assert bro.loc["v", "coordinator"] == 1


def test_structural_holes_runs():
    G = nx.path_graph(["a", "b", "c"])
    for n in G:
        G.nodes[n]["name"] = n
    holes = M.structural_holes(G)
    assert set(holes["node_id"]) == {"a", "b", "c"}
    # The middle node bridges a hole → strictly less constrained than the endpoints.
    cons = holes.set_index("node_id")["constraint"]
    assert cons["b"] < cons["a"]


def test_communities_modularity_nonneg():
    G = nx.barbell_graph(4, 0)  # two cliques joined → clear communities
    for n in G:
        G.nodes[n]["name"] = str(n)
    membership, mod = M.communities(G)
    assert mod > 0
    assert len(set(membership.values())) >= 2
