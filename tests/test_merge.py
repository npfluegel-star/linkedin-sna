"""Multi-person merge engine tests (synthetic cohort; no real data)."""

from pathlib import Path

import networkx as nx

from linkedin_sna import merge


def test_canon_key_prefers_url():
    k1, m1 = merge.canon_key("https://www.linkedin.com/in/Jane/", "Jane Doe", "Acme")
    k2, m2 = merge.canon_key("https://www.linkedin.com/in/jane", "Jane D", "Other")
    assert k1 == k2 and m1 == "url"  # same person by URL despite name/company drift
    k3, m3 = merge.canon_key("", "Jane Doe", "Acme")
    assert m3 == "name" and k3.startswith("name::")


def test_demo_cohort_yields_real_edges(tmp_path):
    root = merge.make_demo_cohort(tmp_path / "cohort", n_participants=4, seed=7)
    parts = merge.load_cohort(root)
    assert len(parts) == 4

    cohort = merge.build_cohort_graph(parts)
    G = cohort.graph
    assert G.number_of_edges() > 0
    # All edges are flagged real and carry provenance.
    for _, _, d in G.edges(data=True):
        assert d["real"] is True
        assert d["sources"]

    metrics = merge.cohort_metrics(cohort)
    # Participants list each other → confirmed cohort ties exist.
    assert metrics["confirmed_cohort_ties"] >= 1
    # Overlapping lists → some people known by >=2 participants.
    assert metrics["top_shared_connections"]
    assert metrics["match_by_url"] > 0


def test_confirmed_ties_are_between_participants(tmp_path):
    root = merge.make_demo_cohort(tmp_path / "c", n_participants=3, seed=3)
    cohort = merge.build_cohort_graph(merge.load_cohort(root))
    pkeys = {p.key for p in cohort.participants}
    confirmed = [(u, v) for u, v, d in cohort.graph.edges(data=True) if d.get("confirmed")]
    for u, v in confirmed:
        assert u in pkeys and v in pkeys  # both endpoints are participants


def test_run_writes_artifacts(tmp_path):
    root = merge.make_demo_cohort(tmp_path / "c", seed=11)
    out = tmp_path / "out"
    res = merge.run(root, out)
    assert Path(res["report"]).exists()
    assert Path(res["gexf"]).exists()
    assert Path(res["web"]).exists()
    # GEXF must be reloadable (no set-typed attrs left).
    nx.read_gexf(res["gexf"])
    assert "vis-network" in Path(res["web"]).read_text()
