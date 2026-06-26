"""Upgraded network map — full person table, community labels, message tie-strength.

Build the inferred affiliation graph (reusing :mod:`linkedin_sna.graph` and
:mod:`linkedin_sna.metrics`), overlay observed message tie-strength from
``msgs_total``, annotate communities with human-readable labels derived from the
dominant ``industry``, and write four output artefacts.

Public API
----------
label_communities(membership, person) -> dict[int, str]
    Pure helper: derive a human label per community from the dominant industry.
    No file I/O; fully unit-testable.

run(person, exp, reports_dir) -> dict
    Orchestrates the full pipeline and writes:
    - ``network.gexf``
    - ``network_map.html``
    - ``network_static.png``
    - ``brokerage_readout.md``
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import networkx as nx
import pandas as pd

from . import graph as graph_mod
from . import metrics as M
from . import viz as viz_mod

# ---------------------------------------------------------------------------
# Industry → human label mapping
# ---------------------------------------------------------------------------

_INDUSTRY_LABEL: dict[str, str] = {
    "Campus / Claremont": "CMC-core",
    "Finance": "Finance",
    "Venture / PE": "VC",
    "Consulting": "Consulting",
    "Tech / Software": "Tech",
    "Healthcare / Biotech": "Healthcare",
    "Media / Entertainment": "Media",
    "Real Estate": "Real Estate",
    "Legal Services": "Legal",
    "Government / Nonprofit": "Gov/Nonprofit",
    "Education": "Education",
    "Consumer / Retail": "Consumer",
    "Energy / Utilities": "Energy",
    "Manufacturing / Industrial": "Industrial",
}


def label_communities(
    membership: dict[str, int],
    person: pd.DataFrame,
) -> dict[int, str]:
    """Derive a human-readable label per community from the dominant industry.

    Parameters
    ----------
    membership:
        ``{node_id: community_id}`` mapping produced by :func:`metrics.communities`.
    person:
        Person table (must contain ``node_id`` and optionally ``industry``).

    Returns
    -------
    ``{community_id: label_str}`` with one entry per distinct community id.
    The label is derived from the plurality industry in that community.
    """
    if not membership:
        return {}

    if "industry" not in person.columns:
        return {cid: "Other" for cid in set(membership.values())}

    # Build node_id → industry lookup.
    ind_lookup: dict[str, str] = {}
    if not person.empty:
        ind_lookup = dict(zip(person["node_id"], person["industry"]))

    # Tally industry counts per community.
    community_industry: dict[int, Counter] = {}
    for node_id, cid in membership.items():
        industry = ind_lookup.get(node_id, "Unknown")
        if not industry or str(industry).strip() in {"", "Unknown"}:
            industry = "Unknown"
        community_industry.setdefault(cid, Counter())[industry] += 1

    labels: dict[int, str] = {}
    for cid, counter in community_industry.items():
        # Drop "Unknown" if other categories are available.
        known = {k: v for k, v in counter.items() if k != "Unknown"}
        dominant = (max(known, key=known.get) if known  # type: ignore[arg-type]
                    else max(counter, key=counter.get))  # type: ignore[arg-type]
        labels[cid] = _INDUSTRY_LABEL.get(dominant, "Other")

    return labels


# ---------------------------------------------------------------------------
# Message tie-strength overlay
# ---------------------------------------------------------------------------

def _apply_msg_tie_strength(G: nx.Graph, person: pd.DataFrame) -> nx.Graph:
    """Boost node ``msgs_total`` attribute and inflate edge weights for messaged pairs.

    The ``msgs_total`` column reflects observed interaction frequency — the only
    *direct* tie-strength signal in a LinkedIn export.  We attach it as a node
    attribute (``msgs_total``) so Gephi can size / filter by it, and we inflate
    the edge weights between any two nodes where the ego has messaged both — a
    simple proxy for "these people are likely real contacts, not just inferred
    affiliation peers".
    """
    G = G.copy()

    if "msgs_total" not in person.columns or person.empty:
        return G

    # Node attribute: raw message count.
    msg_map = dict(zip(person["node_id"], person["msgs_total"].fillna(0).astype(int)))
    for n in G.nodes:
        G.nodes[n]["msgs_total"] = msg_map.get(n, 0)

    # Edge attribute: if both endpoints have messaged, add a tie-strength boost.
    for u, v, data in G.edges(data=True):
        boost = 0.0
        mu, mv = msg_map.get(u, 0), msg_map.get(v, 0)
        if mu > 0 and mv > 0:
            # Geometric-mean boost capped at +1.0 so a single heavy conversation
            # doesn't dominate the layout.
            boost = min((mu * mv) ** 0.5 / 50.0, 1.0)
        G[u][v]["tie_strength_boost"] = round(boost, 4)
        if boost > 0:
            G[u][v]["weight"] = round(data.get("weight", 1.0) + boost, 4)

    return G


# ---------------------------------------------------------------------------
# Brokerage readout markdown
# ---------------------------------------------------------------------------

def _write_brokerage_md(
    path: Path,
    person: pd.DataFrame,
    ego: dict,
    holes: pd.DataFrame,
    brokerage: pd.DataFrame,
    cent: pd.DataFrame,
    membership: dict[str, int],
    community_labels: dict[int, str],
    modularity: float,
) -> Path:
    """Write the 'who you are in the graph' markdown readout."""
    L: list[str] = []

    L.append("# Who you are in the graph — brokerage & structural-hole readout\n")
    L.append("> Edges are *inferred* from shared affiliations, not observed ties.  "
             "Read every metric through that lens.\n")

    # Communities — show the meaningful ones (>=3 members); the rest are singletons
    # (connections with a unique company → no shared-affiliation edges).
    comm_sizes: Counter[int] = Counter(membership.values())
    n_comm = len(community_labels)
    big = [(cid, sz) for cid, sz in comm_sizes.most_common() if sz >= 3]
    n_singletons = sum(1 for sz in comm_sizes.values() if sz == 1)
    L.append(f"\n**Communities detected:** {n_comm} (modularity {modularity}); "
             f"{len(big)} with ≥3 members, {n_singletons} singletons "
             f"(unique-company connections with no inferred peers).\n")
    L.append("\n| Community | Label | Members |\n|---|---|---|")
    for cid, sz in big:
        L.append(f"| {cid} | {community_labels.get(cid, 'Other')} | {sz} |")

    # Ego constraint
    L.append("\n\n## Your structural position (ego Burt's constraint)\n")
    L.append(
        f"**Constraint:** {ego.get('constraint')}  ·  "
        f"**Effective size:** {ego.get('effective_size')}\n\n"
        "Lower constraint ⇒ your contacts span more disconnected worlds "
        "(more structural holes you bridge).\n"
    )

    # Structural holes — top brokers in the alter graph
    if not holes.empty:
        top_holes = (
            holes.dropna(subset=["constraint"])
            .sort_values("constraint")
            .head(10)
        )
        L.append("\n### Least-constrained contacts (your most bridge-like alters)\n")
        L.append("\n| Name | Constraint | Effective size |\n|---|---|---|")
        for _, r in top_holes.iterrows():
            L.append(f"| {r['name']} | {r['constraint']} | {r['effective_size']} |")

    # Gould–Fernandez brokerage
    if not brokerage.empty and brokerage["total_brokerage"].sum() > 0:
        topb = brokerage.sort_values("total_brokerage", ascending=False).head(10)
        L.append("\n\n## Gould–Fernandez brokerage (undirected adaptation)\n")
        L.append("Counts are brokerage *opportunities* (open triads), not proof of mediation.\n")
        L.append("\n| Name | Liaison | Boundary | Itinerant | Coordinator | Total |\n"
                 "|---|---|---|---|---|---|")
        for _, r in topb.iterrows():
            L.append(
                f"| {r['name']} | {r['liaison']} | {r['boundary']} | "
                f"{r['itinerant']} | {r['coordinator']} | {r['total_brokerage']} |"
            )

    # Centralities
    if not cent.empty:
        L.append("\n\n## Most central connections\n")
        L.append("\n| Name | Betweenness | Eigenvector | Degree |\n|---|---|---|---|")
        for _, r in cent.sort_values("betweenness", ascending=False).head(10).iterrows():
            L.append(
                f"| {r['name']} | {r['betweenness']} | {r['eigenvector']} | {r['degree']} |"
            )

    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def run(
    person: pd.DataFrame,
    exp: object | None,
    reports_dir: str | Path,
    betweenness_k: int | None = None,
    seed: int = 42,
) -> dict:
    """Build the network map and write GEXF, HTML, PNG, and brokerage markdown.

    Parameters
    ----------
    person:
        Full person table (output of :func:`linkedin_sna.li.resolve.build_person_table`
        or any DataFrame with the required columns).
    exp:
        Raw :class:`linkedin_sna.li.export.Export` object (currently unused; reserved
        for future enrichment passes).
    reports_dir:
        Directory where artefacts will be written.
    betweenness_k:
        Optional sample size for approximate betweenness on large graphs.
    seed:
        Random seed for layout reproducibility.
    """
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build inferred affiliation graph from the connections (message/invite-only
    #    contacts carry no affiliation and would be isolate noise on the map).
    graph_input = person[person["is_connection"]] if "is_connection" in person.columns else person
    built = graph_mod.build_graph(graph_input)
    G = built.projected

    # 2. Metrics.
    cent = M.centralities(G, betweenness_k=betweenness_k)
    membership, modularity = M.communities(G, seed=seed)
    holes = M.structural_holes(G)
    ego = M.ego_constraint(built.with_ego)
    brokerage = M.gould_fernandez_brokerage(G, membership)

    # 3. Community labels.
    community_labels = label_communities(membership, person)

    # 4. Annotate community label onto each node.
    for node_id, cid in membership.items():
        if node_id in G.nodes:
            G.nodes[node_id]["community_label"] = community_labels.get(cid, "Other")

    # 5. Overlay observed message tie-strength.
    G = _apply_msg_tie_strength(G, person)

    # 6. Viz annotations (color, size, betweenness).
    btw_map: dict[str, float] = (
        dict(zip(cent["node_id"], cent["betweenness"])) if not cent.empty else {}
    )
    G_annot = viz_mod.annotate(G, membership, btw_map)

    # 7. Write artefacts.
    gexf_path = viz_mod.write_gexf(G_annot, reports_dir / "network.gexf")
    html_path = viz_mod.write_interactive_html(G_annot, reports_dir / "network_map.html")
    png_path = viz_mod.write_static_png(G_annot, reports_dir / "network_static.png",
                                        seed=seed)

    md_path = _write_brokerage_md(
        reports_dir / "brokerage_readout.md",
        person=person,
        ego=ego,
        holes=holes,
        brokerage=brokerage,
        cent=cent,
        membership=membership,
        community_labels=community_labels,
        modularity=modularity,
    )

    return {
        "n_connections": len(person),
        "n_nodes": G_annot.number_of_nodes(),
        "n_edges": G_annot.number_of_edges(),
        "n_communities": len(community_labels),
        "modularity": modularity,
        "community_labels": community_labels,
        "ego_constraint": ego,
        "artifacts": {
            "gexf": gexf_path,
            "html": html_path,
            "png": png_path,
            "md": md_path,
        },
    }
