"""Render the inferred network: a Gephi-ready GEXF, an interactive HTML, a static PNG.

All three carry the computed attributes (community, betweenness, industry, …) so the
map is colored and sized by real measures rather than arbitrary defaults.
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx

# A small qualitative palette; communities cycle through it.
_PALETTE = [
    "#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948",
    "#b07aa1", "#ff9da7", "#9c755f", "#bab0ac", "#86bcb6", "#d37295",
]


def annotate(G: nx.Graph, membership: dict[str, int], betweenness: dict[str, float]) -> nx.Graph:
    """Attach ``community``, ``color``, ``betweenness`` and a display ``size`` to nodes."""
    G = G.copy()
    for n in G.nodes:
        comm = int(membership.get(n, 0))
        bt = float(betweenness.get(n, 0.0))
        G.nodes[n]["community"] = comm
        G.nodes[n]["betweenness"] = round(bt, 5)
        G.nodes[n]["color"] = _PALETTE[comm % len(_PALETTE)]
        G.nodes[n]["size"] = 8 + 60 * bt  # visual scale for pyvis
    return G


def write_gexf(G: nx.Graph, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_gexf(G, path)
    return path


def write_interactive_html(G: nx.Graph, path: str | Path) -> Path | None:
    """Write a standalone pyvis HTML map. Returns None if pyvis isn't installed."""
    try:
        from pyvis.network import Network
    except ImportError:
        return None

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    net = Network(height="800px", width="100%", bgcolor="#111111", font_color="#eeeeee",
                  notebook=False, cdn_resources="in_line")
    net.barnes_hut()
    for n, data in G.nodes(data=True):
        net.add_node(
            n,
            label=data.get("name", n),
            title=f"{data.get('name', n)} — {data.get('company', '')}\n"
                  f"{data.get('industry', '')} · {data.get('function', '')} · "
                  f"betweenness={data.get('betweenness', 0)}",
            color=data.get("color", "#4e79a7"),
            size=data.get("size", 10),
        )
    for u, v, data in G.edges(data=True):
        net.add_edge(u, v, value=float(data.get("weight", 1.0)))
    net.write_html(str(path), notebook=False)
    return path


def write_static_png(G: nx.Graph, path: str | Path, seed: int = 42) -> Path | None:
    """Write a static matplotlib snapshot. Returns None if matplotlib isn't installed."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pos = nx.spring_layout(G, seed=seed, weight="weight")
    colors = [G.nodes[n].get("color", "#4e79a7") for n in G.nodes]
    sizes = [10 + 400 * G.nodes[n].get("betweenness", 0.0) for n in G.nodes]
    fig, ax = plt.subplots(figsize=(14, 14))
    nx.draw_networkx_edges(G, pos, alpha=0.15, ax=ax)
    nx.draw_networkx_nodes(G, pos, node_color=colors, node_size=sizes, ax=ax,
                           linewidths=0.3, edgecolors="#222222")
    ax.set_axis_off()
    ax.set_title("Inferred affiliation network — color = community, size = betweenness")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path
