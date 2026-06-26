"""Estimate network reach — honestly.

The export cannot give true 2nd-degree edges, so 2nd/3rd-degree *reach* is **modeled,
not measured**. We extrapolate from your 1st-degree count under explicit assumptions
and report a **range** via a sensitivity sweep, never a single confident number.

Separately, :func:`internal_reach` reports genuinely-measured path statistics of the
*inferred* graph (mean shortest path, diameter) — real numbers, but of a proxy graph.
"""

from __future__ import annotations

import networkx as nx
import pandas as pd

# Published estimates of a typical LinkedIn user's connection count vary widely; the
# median active user sits in the low hundreds. This is a documented prior, not a fact
# about your specific contacts — override it with what you know about your network.
DEFAULT_MEAN_ALTER_DEGREE = 500

# How much your contacts' networks overlap with each other and with you (homophily +
# triadic closure). Higher ρ ⇒ far fewer *distinct* 2nd-degree people. Swept by default.
DEFAULT_OVERLAP_GRID = (0.5, 0.7, 0.85, 0.95)


def reach_estimate(
    n_first_degree: int,
    mean_alter_degree: int = DEFAULT_MEAN_ALTER_DEGREE,
    overlap_grid=DEFAULT_OVERLAP_GRID,
) -> pd.DataFrame:
    """Modeled distinct 2nd-degree reach: ``N2 ≈ N1 · ā · (1 − ρ)``.

    Returns a sensitivity table over the overlap discount ``ρ``. Treat the spread
    across rows as the real message — the point estimates are Fermi-scale.
    """
    rows = []
    for rho in overlap_grid:
        n2 = n_first_degree * mean_alter_degree * (1 - rho)
        rows.append(
            {
                "overlap_rho": rho,
                "assumed_mean_alter_degree": mean_alter_degree,
                "est_2nd_degree": int(round(n2)),
                "est_within_2_hops": int(round(n_first_degree + n2)),
            }
        )
    return pd.DataFrame(rows)


def internal_reach(G: nx.Graph) -> dict:
    """Measured path statistics of the inferred graph's largest component.

    These are real (not modeled) but describe the *proxy* affiliation graph, so they
    speak to how tightly your inferred clusters interconnect, not literal social hops.
    """
    if G.number_of_nodes() == 0:
        return {"n_nodes": 0}
    components = list(nx.connected_components(G))
    largest = max(components, key=len)
    lc = G.subgraph(largest).copy()
    out = {
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "n_components": len(components),
        "largest_component_frac": round(len(largest) / G.number_of_nodes(), 4),
        "density": round(nx.density(G), 5),
    }
    if lc.number_of_nodes() > 1:
        out["diameter"] = nx.diameter(lc)
        out["avg_shortest_path"] = round(nx.average_shortest_path_length(lc), 4)
        out["avg_clustering"] = round(nx.average_clustering(G), 4)
    return out
