"""End-to-end pipeline: load → enrich → graph → metrics → reach → viz → summary.

Run with ``uv run linkedin-sna`` (uses ``data/raw/Connections.csv``) or
``uv run linkedin-sna --input data/raw/Connections.sample.csv`` for the demo.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import networkx as nx

from . import enrich as enrich_mod
from . import graph as graph_mod
from . import metrics as M
from . import reach as reach_mod
from . import viz as viz_mod
from .load import load_connections

REPO_ROOT = Path(__file__).resolve().parents[2]


def run(
    input_path: Path,
    reports_dir: Path,
    cache_path: Path | None,
    ollama_model: str | None,
    betweenness_k: int | None,
) -> dict:
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1–2. Load + enrich.
    df = load_connections(input_path)
    df = enrich_mod.enrich(df, ollama_model=ollama_model, cache_path=cache_path)

    # 3. Build the inferred graph.
    built = graph_mod.build_graph(df)
    G = built.projected

    # 4. Metrics.
    composition = M.composition_report(df)
    cent = M.centralities(G, betweenness_k=betweenness_k)
    membership, modularity = M.communities(G)
    holes = M.structural_holes(G)
    ego = M.ego_constraint(built.with_ego)
    homophily = {a: M.assortativity(G, a) for a in ("seniority", "function", "industry")}
    brokerage = M.gould_fernandez_brokerage(G, membership)

    # 5. Reach.
    btw_map = dict(zip(cent["node_id"], cent["betweenness"])) if not cent.empty else {}
    reach_tbl = reach_mod.reach_estimate(len(df))
    internal = reach_mod.internal_reach(G)

    # 6. Viz.
    G_annot = viz_mod.annotate(G, membership, btw_map)
    gexf = viz_mod.write_gexf(G_annot, reports_dir / "network.gexf")
    html = viz_mod.write_interactive_html(G_annot, reports_dir / "network_map.html")
    png = viz_mod.write_static_png(G_annot, reports_dir / "network_static.png")

    # 7. Summary.
    summary_path = reports_dir / "summary.md"
    _write_summary(
        summary_path, df, composition, cent, membership, modularity, holes, ego,
        homophily, brokerage, reach_tbl, internal, built.skipped_groups,
        artifacts={"gexf": gexf, "html": html, "png": png},
    )

    return {
        "n_connections": len(df),
        "n_edges": G.number_of_edges(),
        "n_communities": len(set(membership.values())),
        "modularity": modularity,
        "summary": summary_path,
    }


def _top(df, by, n=10):
    if df.empty or by not in df.columns:
        return df
    return df.sort_values(by, ascending=False).head(n)


def _write_summary(path, df, composition, cent, membership, modularity, holes, ego,
                   homophily, brokerage, reach_tbl, internal, skipped, artifacts):
    L = []
    L.append("# Your LinkedIn network — IO-psych SNA readout\n")
    L.append("> **Read this first.** Edges here are *inferred* from shared employers, "
             "industries, and job functions — they are **not** observed relationships. "
             "Clusters reflect shared affiliations, not friendships. Reach is **modeled, "
             "not counted**. Geography and school aren't in the export. This is one "
             "snapshot, and who you connect with on LinkedIn ≠ who you actually work "
             "with. Read every number through that lens.\n")

    L.append(f"\n**Connections analysed:** {len(df)}  ·  "
             f"**Inferred edges:** {internal.get('n_edges', 0)}  ·  "
             f"**Communities:** {len(set(membership.values()))} "
             f"(modularity {modularity})\n")

    # Spread / diversity
    L.append("\n## How far your network spreads (diversity)\n")
    L.append("Blau's index: 0 = everyone alike, →1 = maximally varied. "
             "IQV normalises that to [0, 1] by category count.\n")
    L.append("\n| Dimension | Blau | IQV | Categories |\n|---|---|---|---|")
    for dim, d in composition.items():
        L.append(f"| {dim} | {d['blau']} | {d['iqv']} | {d['categories']} |")
    for dim, d in composition.items():
        top = list(d["shares"].items())[:6]
        share_str = ", ".join(f"{k} {v:.0%}" for k, v in top)
        L.append(f"\n- **{dim}**: {share_str}")

    # Brokerage / structural holes
    L.append("\n\n## Where you sit as a broker\n")
    L.append(f"**Your structural position (Burt's constraint of *you*):** "
             f"constraint = {ego['constraint']}, effective size = {ego['effective_size']}. "
             f"Lower constraint ⇒ your contacts span more disconnected worlds "
             f"(more structural holes you bridge).\n")
    if not holes.empty:
        least = holes.dropna(subset=["constraint"]).sort_values("constraint").head(8)
        L.append("\nContacts who are themselves the *least* constrained "
                 "(your most bridge-like connections):\n")
        L.append("\n| Name | Constraint | Effective size |\n|---|---|---|")
        for _, r in least.iterrows():
            L.append(f"| {r['name']} | {r['constraint']} | {r['effective_size']} |")

    # Brokerage roles
    if not brokerage.empty and brokerage["total_brokerage"].sum() > 0:
        L.append("\n\n### Top brokers (Gould–Fernandez, undirected adaptation)\n")
        L.append("Counts are brokerage *opportunities* (open triads mediated), not proof "
                 "of real mediation.\n")
        topb = _top(brokerage, "total_brokerage", 8)
        L.append("\n| Name | Liaison | Boundary | Itinerant | Coordinator | Total |"
                 "\n|---|---|---|---|---|---|")
        for _, r in topb.iterrows():
            L.append(f"| {r['name']} | {r['liaison']} | {r['boundary']} | "
                     f"{r['itinerant']} | {r['coordinator']} | {r['total_brokerage']} |")

    # Centrality
    if not cent.empty:
        L.append("\n\n## Most central connections\n")
        L.append("\n| Name | Betweenness | Eigenvector | Degree |\n|---|---|---|---|")
        for _, r in _top(cent, "betweenness", 8).iterrows():
            L.append(f"| {r['name']} | {r['betweenness']} | {r['eigenvector']} | {r['degree']} |")

    # Homophily
    L.append("\n\n## Homophily\n")
    L.append("Assortativity ∈ [−1, 1]; positive ⇒ like connects with like. "
             "**Seniority** is the honest signal here — it isn't used to build edges, "
             "so its value is genuine (industry/function are partly tautological).\n")
    L.append("\n| Attribute | Assortativity |\n|---|---|")
    for attr, val in homophily.items():
        L.append(f"| {attr} | {val} |")

    # Reach
    L.append("\n\n## Reach (modeled — not a count)\n")
    L.append("Distinct 2nd-degree people ≈ N₁ · ā · (1 − ρ). The honest output is the "
             "*range* across overlap assumptions ρ, not any single cell.\n")
    L.append("\n| Overlap ρ | Assumed ā | Est. 2nd-degree | Within 2 hops |\n|---|---|---|---|")
    for _, r in reach_tbl.iterrows():
        L.append(f"| {r['overlap_rho']} | {int(r['assumed_mean_alter_degree']):,} | "
                 f"{int(r['est_2nd_degree']):,} | {int(r['est_within_2_hops']):,} |")
    L.append(f"\n*Measured* (real, but of the inferred proxy graph): "
             f"density {internal.get('density')}, "
             f"largest component {internal.get('largest_component_frac')} of nodes"
             + (f", diameter {internal['diameter']}, avg path "
                f"{internal['avg_shortest_path']}, avg clustering "
                f"{internal['avg_clustering']}" if "diameter" in internal else "") + ".\n")

    # Artifacts + caveats
    L.append("\n## Map\n")
    L.append(f"- `{artifacts['gexf'].name}` — open in Gephi, run ForceAtlas2, color by "
             "`community`, size by `betweenness`.")
    if artifacts["html"]:
        L.append(f"- `{artifacts['html'].name}` — interactive map (open in a browser).")
    if artifacts["png"]:
        L.append(f"- `{artifacts['png'].name}` — static snapshot.")

    if skipped:
        L.append("\n## Note on skipped affiliation blocks\n")
        L.append("These affiliation values were too large to form a meaningful clique "
                 "and were skipped (they'd be one giant block, not a community):\n")
        for aff, val, size in sorted(skipped, key=lambda x: -x[2])[:10]:
            L.append(f"- {aff} = *{val}* ({size} people)")

    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description="LinkedIn → IO-psych SNA")
    p.add_argument("--input", type=Path, default=REPO_ROOT / "data/raw/Connections.csv",
                   help="Path to Connections.csv")
    p.add_argument("--reports", type=Path, default=REPO_ROOT / "reports",
                   help="Output directory")
    p.add_argument("--cache", type=Path, default=REPO_ROOT / "data/enriched/industry_cache.parquet",
                   help="Industry enrichment cache")
    p.add_argument("--ollama-model", default=None,
                   help="Local Ollama model for industry fallback (e.g. llama3.2)")
    p.add_argument("--betweenness-k", type=int, default=None,
                   help="Sample size for approximate betweenness on large graphs")
    args = p.parse_args(argv)

    if not args.input.exists():
        raise SystemExit(
            f"Input not found: {args.input}\n"
            "Drop your LinkedIn export at data/raw/Connections.csv, or try "
            "--input data/raw/Connections.sample.csv"
        )

    result = run(args.input, args.reports, args.cache, args.ollama_model, args.betweenness_k)
    print(f"Analysed {result['n_connections']} connections → "
          f"{result['n_edges']} inferred edges, {result['n_communities']} communities "
          f"(modularity {result['modularity']}).")
    print(f"Reports written to {args.reports}/ — start with summary.md")
    return result


if __name__ == "__main__":
    main()
