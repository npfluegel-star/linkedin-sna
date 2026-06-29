"""Self-contained interactive dashboard: the network "web" + headline stats + charts.

Renders a single HTML file (vis-network via CDN) — draggable nodes (people) with edges
(inferred shared-affiliation ties), colored by community, sized by betweenness, with a
stats header, a community legend/filter, and the analysis charts below.

The output contains real names, so it is written to the gitignored ``reports/`` tree and
must never be committed or deployed as-is. This generator (code) is committable.
"""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx

from . import graph as graph_mod
from . import metrics as M
from .maps import label_communities

# Color per community label (vis-network node colors).
_LABEL_COLORS = {
    "CMC-core": "#e15759",
    "Finance": "#4e79a7",
    "Consulting": "#59a14f",
    "VC": "#b07aa1",
    "Tech": "#76b7b2",
    "Healthcare": "#edc948",
    "Education": "#ff9da7",
    "Other": "#9c9c9c",
}


def _color_for(label: str) -> str:
    for key, col in _LABEL_COLORS.items():
        if key.lower() in (label or "").lower():
            return col
    return _LABEL_COLORS["Other"]


def build_graph_payload(person, betweenness_k: int | None = 120) -> dict:
    """Compute the node/edge JSON for the web (connections only, isolates dropped)."""
    conn = person[person["is_connection"]] if "is_connection" in person.columns else person
    built = graph_mod.build_graph(conn)
    G = built.projected
    G.remove_nodes_from(list(nx.isolates(G)))  # "who's connected to who" → drop loners

    membership, modularity = M.communities(G)
    labels = label_communities(membership, conn)
    # Approximate betweenness only when the graph is big enough to sample from.
    k = betweenness_k if (betweenness_k and betweenness_k < G.number_of_nodes()) else None
    cent = M.centralities(G, betweenness_k=k)
    btw = dict(zip(cent["node_id"], cent["betweenness"]))

    name = dict(zip(conn["node_id"], conn["name"]))
    comp = dict(zip(conn["node_id"], conn["Company"]))
    ind = dict(zip(conn["node_id"], conn["industry"]))
    msgs = dict(zip(conn["node_id"], conn.get("msgs_total", 0)))

    nodes = []
    for n in G.nodes:
        lab = labels.get(membership.get(n, 0), "Other")
        b = float(btw.get(n, 0.0))
        m = int(msgs.get(n, 0) or 0)
        nodes.append({
            "id": n,
            "label": str(name.get(n, "") or ""),
            "title": f"{name.get(n,'')} — {comp.get(n,'')} · {ind.get(n,'')}"
                     f"{' · ✉ '+str(m) if m else ''}",
            "group": lab,
            "color": _color_for(lab),
            "value": 2 + 60 * b,
            "borderWidth": 3 if m > 0 else 1,  # ring nodes you've actually messaged
        })
    edges = [{"from": u, "to": v, "value": float(d.get("weight", 1.0))}
             for u, v, d in G.edges(data=True)]

    # Legend = communities with >=3 members.
    from collections import Counter
    sizes = Counter(membership.values())
    legend: dict[str, int] = {}
    for cid, sz in sizes.items():
        if sz >= 3:
            legend[labels.get(cid, "Other")] = legend.get(labels.get(cid, "Other"), 0) + sz

    return {
        "nodes": nodes, "edges": edges, "legend": legend,
        "modularity": modularity,
        "n_nodes": G.number_of_nodes(), "n_edges": G.number_of_edges(),
    }


def _stat_cards(person, exp, payload, results) -> list[tuple[str, str]]:
    cards = [("Connections", str(int(person.get("is_connection", person).sum()
                                     if "is_connection" in person else len(person)))),
             ("On the map", f"{payload['n_nodes']} linked"),
             ("Inferred ties", str(payload["n_edges"])),
             ("Communities", f"mod {payload['modularity']}")]
    ego = (results or {}).get("maps", {}).get("ego_constraint", {}) if results else {}
    if ego.get("constraint") is not None:
        cards.append(("Broker constraint", str(ego["constraint"])))
    msgs = int(person.get("msgs_total", 0).sum()) if "msgs_total" in person else 0
    if msgs:
        cards.append(("Messages", str(msgs)))
    return cards


_CHARTS = [
    ("network_static.png", "Full network (incl. singletons)"),
    ("behavior_charts.png", "Search & behavior"),
    ("econ_accumulation.png", "Network growth"),
    ("econ_engagement_odds.png", "Who you message"),
    ("comms_charts.png", "Communication"),
    ("mirror_interest_chart.png", "Interest vs network"),
]

# The single source of truth for "what report is what" — used by the dashboard's
# front-door links AND by the generated INDEX.md. (filename, label, one-line description)
REPORTS = [
    ("findings.md", "Overview", "Index tying every analysis together — start here"),
    ("trajectory_report.md", "After-grad trajectory", "Where your network leads: destinations, feeders, gravity vs aspiration, role models"),
    ("warm_intro_report.md", "Warm intros", "Target firms → who you already know there + gaps"),
    ("warm_paths.csv", "Warm contacts (CSV)", "Every contact at every warm target, for working the list"),
    ("brokerage_readout.md", "Your structure", "Communities, brokerage, structural holes"),
    ("econ_report.md", "Econometrics", "Who you actually message + seniority homophily + growth"),
    ("comms_report.md", "Communication", "Reciprocity, latency, topics, sentiment"),
    ("mirror_report.md", "Algorithmic self", "What LinkedIn's ad engine thinks you are + interest gaps"),
    ("behavior_report.md", "Search & intent", "What you hunt for + engagement footprint"),
    ("tech_report.md", "Tech sector lens", "Your footholds, feeders, gaps & role models in tech"),
    ("network.gexf", "Gephi file", "Open in Gephi for the poster-quality map"),
    ("network_map.html", "Interactive network", "Standalone pyvis network web"),
]


def _links_html(reports_dir: Path) -> str:
    """A front-door strip of links to every report that exists in the directory."""
    items = []
    for fn, label, desc in REPORTS:
        if (reports_dir / fn).exists():
            items.append(f'<a class="rlink" href="{fn}" title="{desc}">{label}</a>')
    return ('<div class="links"><b>📄 Reports:</b> ' + " ".join(items) + "</div>") if items else ""


def _warm_panel(person, exp) -> str:
    """A small warm-intro panel (firms you follow → who you know there). Best-effort."""
    if exp is None or "is_connection" not in getattr(person, "columns", []):
        return ""
    try:
        from . import warmintro
        conn = person[person["is_connection"]]
        targets = warmintro.derive_targets(exp, conn=conn)
        if not targets:
            return ""
        paths = warmintro.find_paths(conn, targets)
        warm = paths[paths["n_connections"] > 0].head(8)
        gaps = list(paths[paths["n_connections"] == 0]["target"].head(10))
        if warm.empty and not gaps:
            return ""
        rows = "".join(
            f'<tr><td><b>{r.target}</b></td><td>{int(r.n_connections)}</td>'
            f'<td>{r.best_contact}</td>'
            f'<td class="{"yes" if r.talked else ""}">{"✓ messaged" if r.talked else "not yet"}</td></tr>'
            for r in warm.itertuples()
        )
        gap_html = f'<div class="gap">Gaps (no connection yet): {", ".join(gaps)}</div>' if gaps else ""
        return (f'<div class="warm"><h3>⭐ Warm intros — firms you follow</h3>'
                f'<table>{rows}</table>{gap_html}</div>')
    except Exception:
        return ""


def build_dashboard(person, exp, reports_dir, results=None) -> Path:
    reports_dir = Path(reports_dir)
    payload = build_graph_payload(person)
    cards = _stat_cards(person, exp, payload, results)
    owner = getattr(exp, "owner_name", "") if exp is not None else ""

    cards_html = "".join(
        f'<div class="card"><div class="num">{v}</div><div class="lab">{k}</div></div>'
        for k, v in cards
    )
    legend_html = "".join(
        f'<span class="leg" data-group="{lab}"><i style="background:{_color_for(lab)}"></i>'
        f'{lab} <b>{n}</b></span>'
        for lab, n in sorted(payload["legend"].items(), key=lambda x: -x[1])
    )
    charts_html = "".join(
        f'<figure><img src="{fn}" loading="lazy"><figcaption>{cap}</figcaption></figure>'
        for fn, cap in _CHARTS if (reports_dir / fn).exists()
    )

    html = (_TEMPLATE
            .replace("%%OWNER%%", owner or "you")
            .replace("%%CARDS%%", cards_html)
            .replace("%%LEGEND%%", legend_html)
            .replace("%%LINKS%%", _links_html(reports_dir))
            .replace("%%WARM%%", _warm_panel(person, exp))
            .replace("%%CHARTS%%", charts_html)
            .replace("%%NODES%%", json.dumps(payload["nodes"]))
            .replace("%%EDGES%%", json.dumps(payload["edges"])))

    out = reports_dir / "dashboard.html"
    out.write_text(html, encoding="utf-8")
    return out


def run(person, exp, reports_dir, results=None) -> dict:
    return {"dashboard": str(build_dashboard(person, exp, reports_dir, results))}


_TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LinkedIn, decoded — %%OWNER%%</title>
<script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
<style>
 :root{--bg:#0e1116;--panel:#171b22;--ink:#e6e8eb;--mut:#9aa4b2;--acc:#4e79a7}
 *{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--ink);
   font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
 header{padding:22px 26px 10px} h1{margin:0;font-size:22px;font-weight:650}
 .sub{color:var(--mut);margin:4px 0 16px}
 .cards{display:flex;flex-wrap:wrap;gap:12px;margin-bottom:8px}
 .card{background:var(--panel);border:1px solid #232a35;border-radius:12px;padding:12px 16px;min-width:120px}
 .card .num{font-size:22px;font-weight:700} .card .lab{color:var(--mut);font-size:12px;text-transform:uppercase;letter-spacing:.04em}
 .bar{display:flex;flex-wrap:wrap;gap:14px;align-items:center;padding:10px 26px;border-top:1px solid #232a35;border-bottom:1px solid #232a35}
 .leg{cursor:pointer;color:var(--mut);user-select:none;font-size:13px} .leg.off{opacity:.32}
 .leg i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:5px;vertical-align:-1px}
 .leg b{color:var(--ink)}
 #net{height:72vh;background:radial-gradient(circle at 50% 40%,#11161e,#0b0e13)}
 .hint{color:var(--mut);font-size:12px;padding:8px 26px}
 .gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:16px;padding:18px 26px 40px}
 figure{margin:0;background:#fff;border-radius:10px;overflow:hidden;border:1px solid #232a35}
 figure img{width:100%;display:block} figcaption{color:#333;font-size:12px;padding:6px 10px;background:#f3f4f6}
 .note{color:var(--mut);font-size:12px;padding:0 26px 24px;max-width:900px}
 button.toggle{background:var(--panel);color:var(--ink);border:1px solid #2b3340;border-radius:8px;padding:6px 12px;cursor:pointer;font-size:13px}
 .search{background:var(--panel);color:var(--ink);border:1px solid #2b3340;border-radius:8px;padding:6px 10px;font-size:13px;width:210px}
 .warm{margin:0 26px 6px;background:var(--panel);border:1px solid #232a35;border-radius:12px;padding:10px 16px}
 .warm h3{margin:0 0 6px;font-size:14px} .warm table{border-collapse:collapse;font-size:13px;width:100%}
 .warm td{padding:2px 10px 2px 0;color:var(--ink)} .warm .gap{color:var(--mut);font-size:12px;margin-top:6px}
 .warm .yes{color:#59a14f}
 .links{margin-top:12px;font-size:13px;color:var(--mut)} .links b{color:var(--ink)}
 .rlink{display:inline-block;margin:3px 4px;padding:4px 9px;background:var(--panel);border:1px solid #2b3340;
   border-radius:7px;color:#8ab4ff;text-decoration:none} .rlink:hover{border-color:#4e79a7}
</style></head>
<body>
<header>
 <h1>LinkedIn, decoded — %%OWNER%%</h1>
 <div class="sub">Each dot is a connection; lines join people who share an employer, industry, or function
   (inferred ties, not observed friendships). Size = brokerage (betweenness); ringed dots = people you've messaged.</div>
 <div class="cards">%%CARDS%%</div>
 %%LINKS%%
</header>
<div class="bar">%%LEGEND%%
 <input id="search" class="search" placeholder="find a person… (Enter)">
 <span id="searchstatus" style="color:#e15759;font-size:12px"></span>
 <button class="toggle" id="physics">⏸ freeze physics</button>
 <span class="hint" style="padding:0">click a node to isolate its ties · click empty space to reset</span>
</div>
%%WARM%%
<div id="net"></div>
<div class="gallery">%%CHARTS%%</div>
<p class="note">Inferred edges, modeled where noted, single snapshot — read every number through that lens.
 This file contains real names and lives only on your machine (gitignored).</p>
<script>
 const NODES=%%NODES%%, EDGES=%%EDGES%%;
 const nodes=new vis.DataSet(NODES), edges=new vis.DataSet(EDGES);
 const net=new vis.Network(document.getElementById('net'),{nodes,edges},{
   nodes:{shape:'dot',scaling:{min:4,max:46},font:{color:'#c9d1d9',size:11,face:'sans-serif'},borderWidthSelected:4},
   edges:{color:{color:'rgba(140,150,165,.16)',highlight:'#8ab4ff'},width:.4,smooth:false},
   physics:{barnesHut:{gravitationalConstant:-9000,springLength:120,springConstant:.03,damping:.5},
            stabilization:{iterations:220}},
   interaction:{hover:true,tooltipDelay:120,hideEdgesOnDrag:true}});
 let on=true; document.getElementById('physics').onclick=function(){on=!on;net.setOptions({physics:on});
   this.textContent=on?'⏸ freeze physics':'▶ resume physics';};
 document.querySelectorAll('.leg').forEach(function(el){el.onclick=function(){
   const g=el.dataset.group, off=el.classList.toggle('off');
   nodes.forEach(function(n){if(n.group===g)nodes.update({id:n.id,hidden:off});});};});
 // Click / hover to isolate a person's real ties; search to find someone.
 const oN={}; NODES.forEach(n=>oN[n.id]=n.color);
 const oE={}; edges.get().forEach(e=>oE[e.id]=e.color);
 function focusNode(id){const k=new Set(net.getConnectedNodes(id));k.add(id);const ke=new Set(net.getConnectedEdges(id));
   nodes.update(NODES.map(n=>({id:n.id,color:k.has(n.id)?oN[n.id]:'rgba(120,130,145,.10)'})));
   edges.update(Object.keys(oE).map(eid=>({id:eid,color:ke.has(eid)?oE[eid]:'rgba(120,130,145,.03)'})));}
 function restoreAll(){nodes.update(NODES.map(n=>({id:n.id,color:oN[n.id]})));
   edges.update(Object.keys(oE).map(eid=>({id:eid,color:oE[eid]})));}
 net.on('click',p=>{p.nodes.length?focusNode(p.nodes[0]):restoreAll();});
 net.on('hoverNode',p=>{if(!net.getSelectedNodes().length)focusNode(p.node);});
 net.on('blurNode',()=>{if(!net.getSelectedNodes().length)restoreAll();});
 const sb=document.getElementById('search'),ss=document.getElementById('searchstatus');
 sb.addEventListener('keydown',e=>{if(e.key!=='Enter')return;const t=sb.value.trim().toLowerCase();
   const hit=t&&NODES.find(n=>((n.label||'')+(n.title||'')).toLowerCase().includes(t));
   if(hit){net.selectNodes([hit.id]);net.focus(hit.id,{scale:1.3,animation:true});focusNode(hit.id);ss.textContent='';}
   else ss.textContent='no match';});
</script>
</body></html>
"""
