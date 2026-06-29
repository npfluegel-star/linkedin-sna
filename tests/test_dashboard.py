"""Dashboard generator tests (synthetic data; never touches real export)."""

from pathlib import Path

import pandas as pd

from linkedin_sna import dashboard


def _person():
    rows = []
    # Two company cliques (so the projected graph has real edges) + a loner.
    for i, (co, ind, fn) in enumerate([
        ("Goldman", "Finance", "Finance/IB"), ("Goldman", "Finance", "Finance/IB"),
        ("Goldman", "Finance", "Finance/IB"), ("CMC", "Campus / Claremont", "Student/General"),
        ("CMC", "Campus / Claremont", "Student/General"), ("CMC", "Campus / Claremont", "Research/Academic"),
        ("Loner LLC", "Unknown", "Other"),
    ]):
        rows.append({"node_id": f"c{i}", "name": f"Person {i}", "Company": co,
                     "industry": ind, "function": fn, "seniority": "Entry-level",
                     "is_connection": True, "msgs_total": i % 3})
    return pd.DataFrame(rows)


def test_payload_drops_isolates_and_labels():
    payload = dashboard.build_graph_payload(_person())
    # The Loner has no shared affiliation → dropped from the web.
    assert payload["n_nodes"] == 6
    assert payload["n_edges"] >= 4  # two cliques worth of edges
    groups = {n["group"] for n in payload["nodes"]}
    assert any("CMC" in g or "Campus" in g for g in groups) or "Other" in groups
    # legend only counts communities with >=3 members
    assert all(v >= 3 for v in payload["legend"].values())


def test_build_dashboard_writes_html(tmp_path):
    out = dashboard.build_dashboard(_person(), None, tmp_path)
    assert out.exists()
    html = out.read_text()
    assert "vis-network" in html
    assert '"id": "c0"' in html  # nodes embedded
    for ph in ("%%NODES%%", "%%CARDS%%", "%%WARM%%", "%%LINKS%%", "%%LEGEND%%"):
        assert ph not in html
    # Interactivity: click-focus, hover, and search are all wired in.
    assert "focusNode" in html and "hoverNode" in html
    assert 'id="search"' in html and "net.focus" in html


def test_color_for_known_and_unknown():
    assert dashboard._color_for("CMC-core") == dashboard._LABEL_COLORS["CMC-core"]
    assert dashboard._color_for("something weird") == dashboard._LABEL_COLORS["Other"]
