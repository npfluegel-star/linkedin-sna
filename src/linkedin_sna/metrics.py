"""Compute the IO-psych ↔ SNA measures on the enriched data and inferred graph.

Two families:

- **Composition / diversity** (Path A) — runs on node *attributes*, needs no edges.
  Blau's index and IQV quantify "how far the network spreads".
- **Structural** (Path B) — runs on the inferred *graph*: centralities, communities,
  Burt's constraint / structural holes, and a Gould–Fernandez brokerage adaptation.
"""

from __future__ import annotations

import math
from collections import Counter

import networkx as nx
import pandas as pd

# --- Composition / diversity ------------------------------------------------------


def blau_index(values) -> float:
    """Blau's index of heterogeneity: ``1 − Σ pₖ²``. 0 = homogeneous, →1 = diverse.

    Empty/Unknown categories are excluded so they don't inflate apparent diversity.
    """
    counts = Counter(v for v in values if str(v).strip() not in {"", "Unknown"})
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return 1.0 - sum((n / total) ** 2 for n in counts.values())


def iqv(values) -> float:
    """Index of Qualitative Variation: Blau normalised to [0, 1] by category count."""
    counts = Counter(v for v in values if str(v).strip() not in {"", "Unknown"})
    k = len(counts)
    if k <= 1:
        return 0.0
    return blau_index(values) / (1.0 - 1.0 / k)


def composition_report(df: pd.DataFrame, columns=("industry", "function", "seniority")) -> dict:
    """Per-attribute diversity (Blau + IQV) and category shares."""
    out: dict[str, dict] = {}
    for col in columns:
        if col not in df.columns:
            continue
        counts = Counter(v for v in df[col] if str(v).strip() not in {"", "Unknown"})
        total = sum(counts.values()) or 1
        out[col] = {
            "blau": round(blau_index(df[col]), 4),
            "iqv": round(iqv(df[col]), 4),
            "categories": len(counts),
            "shares": {k: round(n / total, 4) for k, n in counts.most_common()},
        }
    return out


# --- Structural -------------------------------------------------------------------


def _largest_component(G: nx.Graph) -> nx.Graph:
    if G.number_of_nodes() == 0:
        return G
    nodes = max(nx.connected_components(G), key=len)
    return G.subgraph(nodes).copy()


def centralities(G: nx.Graph, betweenness_k: int | None = None) -> pd.DataFrame:
    """Degree / weighted-degree / betweenness / closeness / eigenvector per node.

    ``betweenness_k`` enables approximate betweenness via node sampling for large
    graphs (passed straight to networkx). Eigenvector is computed on the largest
    component to guarantee convergence.
    """
    if G.number_of_nodes() == 0:
        return pd.DataFrame()

    deg = dict(G.degree())
    wdeg = dict(G.degree(weight="weight"))
    btw = nx.betweenness_centrality(G, weight="weight", k=betweenness_k, normalized=True,
                                    seed=42 if betweenness_k else None)
    clo = nx.closeness_centrality(G)

    eig = {n: 0.0 for n in G.nodes}
    lc = _largest_component(G)
    if lc.number_of_nodes() > 2:
        try:
            eig.update(nx.eigenvector_centrality(lc, max_iter=1000, weight="weight"))
        except nx.PowerIterationFailedConvergence:
            pass

    df = pd.DataFrame(
        {
            "node_id": list(G.nodes),
            "degree": [deg[n] for n in G.nodes],
            "weighted_degree": [round(wdeg[n], 3) for n in G.nodes],
            "betweenness": [round(btw[n], 5) for n in G.nodes],
            "closeness": [round(clo[n], 5) for n in G.nodes],
            "eigenvector": [round(eig[n], 5) for n in G.nodes],
        }
    )
    # Carry the human-readable name through for reporting.
    names = nx.get_node_attributes(G, "name")
    df["name"] = df["node_id"].map(names).fillna(df["node_id"])
    return df


def communities(G: nx.Graph, seed: int = 42) -> tuple[dict[str, int], float]:
    """Louvain community partition and its modularity.

    Returns ``({node_id: community_index}, modularity)``.
    """
    if G.number_of_edges() == 0:
        return {n: i for i, n in enumerate(G.nodes)}, 0.0
    comms = nx.community.louvain_communities(G, weight="weight", seed=seed)
    membership = {n: i for i, com in enumerate(comms) for n in com}
    mod = nx.community.modularity(G, comms, weight="weight")
    return membership, round(mod, 4)


def structural_holes(G: nx.Graph) -> pd.DataFrame:
    """Burt's constraint and effective size per node (lower constraint = more brokerage)."""
    if G.number_of_nodes() == 0:
        return pd.DataFrame()
    constraint = nx.constraint(G, weight="weight")
    eff = nx.effective_size(G, weight="weight")
    names = nx.get_node_attributes(G, "name")
    rows = []
    for n in G.nodes:
        c = constraint.get(n)
        rows.append(
            {
                "node_id": n,
                "name": names.get(n, n),
                "constraint": None if c is None or math.isnan(c) else round(c, 4),
                "effective_size": None if math.isnan(eff.get(n, float("nan"))) else round(eff[n], 3),
            }
        )
    return pd.DataFrame(rows)


def ego_constraint(G_ego: nx.Graph) -> dict:
    """Burt's constraint *of you*: how interconnected your alters are (with-ego graph).

    High ego constraint ⇒ your contacts mostly know each other (few structural holes);
    low ⇒ you bridge otherwise-disconnected worlds.

    Computed in closed form for an equal-weight ego (the ego invests equally in every
    alter): ``effective_size = N − 2t/N`` (Borgatti) and the unweighted Burt constraint
    ``Σ_j (p + p·Σ_{q~j} 1/deg(q))²`` with ``p = 1/N``. This is O(edges) — networkx's
    generic ``nx.constraint`` is O(degree²) and takes minutes on a hub tied to every
    alter, so we never call it here.
    """
    if "EGO" not in G_ego or G_ego.degree("EGO") == 0:
        return {"constraint": None, "effective_size": None}

    alters = list(G_ego.neighbors("EGO"))
    A = G_ego.subgraph(alters)  # alter↔alter ties only
    n = len(alters)
    if n == 0:
        return {"constraint": None, "effective_size": None}

    t = A.number_of_edges()
    eff = n - 2.0 * t / n
    deg = dict(A.degree())
    p = 1.0 / n
    constraint = 0.0
    for j in alters:
        indirect = sum(1.0 / deg[q] for q in A.neighbors(j) if deg.get(q, 0) > 0)
        constraint += (p + p * indirect) ** 2
    return {"constraint": round(constraint, 4), "effective_size": round(eff, 3)}


def assortativity(G: nx.Graph, attribute: str) -> float | None:
    """Attribute assortativity (homophily). Meaningful on attributes *not* used to
    build edges — e.g. ``seniority`` — where a positive value is genuine signal."""
    if G.number_of_edges() == 0:
        return None
    try:
        return round(nx.attribute_assortativity_coefficient(G, attribute), 4)
    except (KeyError, ValueError):
        return None


def gould_fernandez_brokerage(G: nx.Graph, membership: dict[str, int]) -> pd.DataFrame:
    """Undirected adaptation of Gould–Fernandez brokerage roles.

    For each broker ``v`` we examine every *open* triad ``a–v–b`` (``a`` and ``b`` are
    neighbours of ``v`` but not of each other) and classify it by the group membership
    of the three nodes:

    - **coordinator**  a, v, b all in the same group (within-group brokerage)
    - **boundary**     exactly one of a/b shares v's group — v sits on its group's edge
    - **itinerant**    v is outside; a and b share a group v doesn't belong to
    - **liaison**      a, v, b all in different groups (the rarest, widest-reaching)

    The classic five-role scheme distinguishes *gatekeeper* (brokering access **into**
    one's group) from *representative* (brokering **out**). That distinction needs edge
    *direction*, which an undirected affiliation graph doesn't carry — the same triad is
    both — so we honestly collapse them into a single ``boundary`` role rather than
    fabricate a direction. Counts are brokerage *opportunities*, not proof of mediation.
    """
    roles = ("coordinator", "boundary", "itinerant", "liaison")
    rows = []
    names = nx.get_node_attributes(G, "name")
    for v in G.nodes:
        gv = membership.get(v)
        nbrs = list(G.neighbors(v))
        tally = {r: 0 for r in roles}
        for i in range(len(nbrs)):
            for j in range(i + 1, len(nbrs)):
                a, b = nbrs[i], nbrs[j]
                if G.has_edge(a, b):
                    continue  # closed triad — no brokerage
                ga, gb = membership.get(a), membership.get(b)
                a_in, b_in = ga == gv, gb == gv
                if a_in and b_in:
                    tally["coordinator"] += 1
                elif a_in ^ b_in:
                    tally["boundary"] += 1  # gatekeeper+representative, merged
                elif ga == gb:
                    tally["itinerant"] += 1  # broker sits outside; alters share a group
                else:
                    tally["liaison"] += 1  # all three in different groups
        rows.append({"node_id": v, "name": names.get(v, v), **tally,
                     "total_brokerage": sum(tally.values())})
    return pd.DataFrame(rows)
