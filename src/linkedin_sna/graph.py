"""Build the inferred person↔person network from shared affiliations.

LinkedIn gives us no edges, so we infer them: two connections are linked when they
share an affiliation, weighted by how strong that shared affiliation is
(same company ≫ same industry). Concretely we form a bipartite person↔affiliation
graph and project it down to a weighted person↔person graph.

Two graph variants are returned:

- ``projected`` — the alters among themselves (naturally *ego-removed*; this is what
  the structural metrics run on).
- ``with_ego`` — the same graph plus a central *you* node linked to everyone, used for
  the star-graph sanity check and for Burt's constraint *of ego*.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import networkx as nx
import pandas as pd

# How much a shared affiliation of each type contributes to an edge weight.
DEFAULT_WEIGHTS: dict[str, float] = {
    "Company": 1.0,
    "industry": 0.15,
    "function": 0.25,
}

# Affiliation values shared by more than this many people don't form a clique — a
# 600-person "Tech / Software" block is not a meaningful community signal and would
# dominate the graph (and make betweenness intractable). Such groups are skipped and
# reported. Company groups are essentially never this large.
DEFAULT_MAX_GROUP_SIZE = 120

# Values that carry no signal and must never form edges.
_EMPTY_VALUES = {"", "Unknown", "Other", "Self-Employed", "Freelance", "Self Employed"}


@dataclass
class BuiltGraph:
    projected: nx.Graph
    with_ego: nx.Graph
    skipped_groups: list[tuple[str, str, int]]  # (affiliation_type, value, size)


def _node_attrs(df: pd.DataFrame) -> dict[str, dict]:
    cols = [c for c in ["name", "Company", "Position", "industry", "function",
                        "seniority", "tenure_days"] if c in df.columns]
    attrs: dict[str, dict] = {}
    for _, row in df.iterrows():
        d = {}
        for c in cols:
            val = row[c]
            # GEXF/GraphML can't serialise NaN; coerce to a safe scalar.
            if pd.isna(val):
                val = "" if df[c].dtype == object else 0
            d[c.lower() if c != "Company" else "company"] = val
        attrs[row["node_id"]] = d
    return attrs


def build_graph(
    df: pd.DataFrame,
    weights: dict[str, float] | None = None,
    max_group_size: int = DEFAULT_MAX_GROUP_SIZE,
    min_edge_weight: float = 0.0,
) -> BuiltGraph:
    """Project shared affiliations into a weighted person↔person graph.

    Parameters
    ----------
    df:
        Enriched connections (must contain ``node_id`` plus the affiliation columns).
    weights:
        Per-affiliation edge-weight contributions. Defaults to :data:`DEFAULT_WEIGHTS`.
    max_group_size:
        Skip forming a clique for any affiliation value shared by more than this many
        people (see module docstring).
    min_edge_weight:
        Drop edges whose accumulated weight is below this threshold (legibility).
    """
    weights = weights or DEFAULT_WEIGHTS
    G = nx.Graph()
    G.add_nodes_from(df["node_id"].tolist())
    nx.set_node_attributes(G, _node_attrs(df))

    skipped: list[tuple[str, str, int]] = []

    for affiliation, weight in weights.items():
        if affiliation not in df.columns:
            continue
        for value, group in df.groupby(affiliation):
            if str(value).strip() in _EMPTY_VALUES:
                continue
            ids = group["node_id"].tolist()
            if len(ids) < 2:
                continue
            if len(ids) > max_group_size:
                skipped.append((affiliation, str(value), len(ids)))
                continue
            for a, b in combinations(ids, 2):
                if G.has_edge(a, b):
                    G[a][b]["weight"] += weight
                else:
                    G.add_edge(a, b, weight=weight)

    if min_edge_weight > 0:
        light = [(u, v) for u, v, w in G.edges(data="weight") if w < min_edge_weight]
        G.remove_edges_from(light)

    # The with-ego variant: a central "you" node tied to every connection.
    G_ego = G.copy()
    G_ego.add_node("EGO", name="You")
    for node in G.nodes:
        G_ego.add_edge("EGO", node, weight=1.0)

    return BuiltGraph(projected=G, with_ego=G_ego, skipped_groups=skipped)
