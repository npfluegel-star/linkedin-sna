"""Multi-person merge engine — stitch many LinkedIn exports into a REAL-edge graph.

A single export gives only one person's first-degree list with no edges between those
contacts. But when several people export, their lists **overlap**, and overlap is
*observed*, not inferred:

- **Confirmed cohort tie** — participant A's connection list contains participant B
  (matched by profile URL): A–B is a real LinkedIn connection.
- **Shared connection** — a non-participant C appears in two participants' lists: C is a
  real connection of both, and a real bridge between them.

So the cohort graph here has **real edges** (participant → each of their listed contacts),
unlike the single-person inferred-affiliation graph. Entity resolution is by **LinkedIn
profile URL** (the unambiguous key), with a name+company fallback that is flagged as
lower-confidence. Every edge records its provenance (which export it came from).

Input layout (each subfolder is one participant's export; works with a bare Connections.csv
or a full export folder)::

    <cohort_dir>/
      participants.json        # optional: {"<id>": {"name": "...", "url": "https://..."}}
      nick/Connections.csv
      friendA/Connections.csv
      ...

Use ``make_demo_cohort`` to generate a synthetic, fully-overlapping cohort for testing and
demonstration (no real data required).
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx
import pandas as pd

from .li.export import load_export, normalize_url
from .warmintro import norm_company


# --------------------------------------------------------------------------- #
# Entity resolution
# --------------------------------------------------------------------------- #

def canon_key(url: str, name: str = "", company: str = "") -> tuple[str, str]:
    """Return ``(key, method)`` — a canonical identity for a person.

    Profile URL is the unambiguous key ("url"). Without it we fall back to
    name+company ("name"), which is lower-confidence and flagged as such.
    """
    u = normalize_url(url)
    if u:
        return u, "url"
    nm = " ".join(str(name).lower().split())
    co = norm_company(company)
    return f"name::{nm}|{co}", "name"


@dataclass
class Participant:
    pid: str
    display_name: str
    url: str
    connections: pd.DataFrame  # columns: name, URL, Company (at minimum)
    key: str = ""
    attrs: dict = field(default_factory=dict)  # survey attributes (major, year, clubs…)


def load_attributes(root: str | Path) -> dict[str, dict]:
    """Read the optional ``attributes.csv`` survey (keyed by participant ``id``)."""
    path = Path(root) / "attributes.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    out: dict[str, dict] = {}
    for _, r in df.iterrows():
        pid = str(r.get("id", "")).strip()
        if pid:
            out[pid] = {k: str(v).strip() for k, v in r.items() if k != "id"}
    return out


def load_cohort(root: str | Path) -> list[Participant]:
    """Load every participant export under ``root`` (one subfolder each)."""
    root = Path(root)
    meta = {}
    mpath = root / "participants.json"
    if mpath.exists():
        meta = json.loads(mpath.read_text())
    attributes = load_attributes(root)

    participants: list[Participant] = []
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        exp = load_export(sub)
        conn = exp.connections
        if conn.empty:
            continue
        info = meta.get(sub.name, {})
        name = info.get("name") or exp.owner_name or sub.name
        url = info.get("url", "")
        key, _ = canon_key(url, name)
        participants.append(Participant(sub.name, name, url, conn, key,
                                        attrs=attributes.get(sub.name, {})))
    return participants


# --------------------------------------------------------------------------- #
# Graph construction (real edges)
# --------------------------------------------------------------------------- #

@dataclass
class Cohort:
    graph: nx.Graph
    participants: list[Participant]
    resolution: dict = field(default_factory=dict)


def build_cohort_graph(participants: list[Participant]) -> Cohort:
    """Build the real-edge graph: a node per person, an edge per (participant→contact)."""
    G = nx.Graph()
    participant_keys = {p.key: p for p in participants}
    method_counts: Counter[str] = Counter()
    display: dict[str, str] = {}

    # Seed participant nodes (carry survey attributes for homophily/equity).
    for p in participants:
        G.add_node(p.key, is_participant=True, label=p.display_name, known_by=set(),
                   **{f"attr_{k}": v for k, v in p.attrs.items() if v})
        display[p.key] = p.display_name

    for p in participants:
        for _, row in p.connections.iterrows():
            nm = str(row.get("name") or f"{row.get('First Name','')} {row.get('Last Name','')}").strip()
            key, method = canon_key(row.get("URL", ""), nm, row.get("Company", ""))
            method_counts[method] += 1
            if key == p.key:
                continue  # don't self-link
            if key not in G:
                G.add_node(key, is_participant=key in participant_keys,
                           label=display.get(key, nm), known_by=set())
            # Keep a human label; prefer a participant's display name.
            if not G.nodes[key].get("label"):
                G.nodes[key]["label"] = nm
            G.nodes[key]["known_by"].add(p.pid)
            if G.has_edge(p.key, key):
                G[p.key][key]["sources"].add(p.pid)
            else:
                G.add_edge(p.key, key, real=True, sources={p.pid},
                           confirmed=key in participant_keys, method=method)

    # Finalise node attributes (sets → counts/lists for serialisation friendliness).
    for n, d in G.nodes(data=True):
        d["n_known_by"] = len(d.get("known_by", ()))
        d["shared"] = d["n_known_by"] >= 2

    resolution = {
        "participants": len(participants),
        "unique_persons": G.number_of_nodes(),
        "real_edges": G.number_of_edges(),
        "match_by_url": method_counts["url"],
        "match_by_name": method_counts["name"],
    }
    return Cohort(graph=G, participants=participants, resolution=resolution)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def cohort_metrics(cohort: Cohort) -> dict:
    G = cohort.graph
    pkeys = [p.key for p in cohort.participants]
    psub = G.subgraph(pkeys).copy()  # confirmed participant↔participant ties

    # People the cohort collectively knows, ranked by how many participants list them.
    shared = sorted(
        ((d["label"], d["n_known_by"]) for n, d in G.nodes(data=True)
         if not d["is_participant"] and d["n_known_by"] >= 2),
        key=lambda x: -x[1],
    )
    # Brokers among non-participants: highest betweenness (only meaningful once edges exist).
    brokers = []
    if G.number_of_edges() > 0:
        bc = nx.betweenness_centrality(G)
        brokers = sorted(
            ((G.nodes[n]["label"], round(b, 4)) for n, b in bc.items()
             if not G.nodes[n]["is_participant"]),
            key=lambda x: -x[1])[:10]

    return {
        **cohort.resolution,
        "confirmed_cohort_ties": psub.number_of_edges(),
        "cohort_density": round(nx.density(psub), 4) if psub.number_of_nodes() > 1 else 0.0,
        "top_shared_connections": shared[:15],
        "top_brokers": brokers,
        "overlap_rate": round(
            sum(1 for n, d in G.nodes(data=True) if d["shared"]) / max(1, G.number_of_nodes()), 4),
        "homophily": cohort_homophily(cohort),
        "equity": cohort_equity(cohort),
    }


def _same_group(a: str, b: str) -> bool:
    """Two attribute values share a group if their ;/,-separated token sets intersect
    (handles single-value fields like major/year and multi-value ones like clubs)."""
    sa = {t.strip().lower() for t in re.split(r"[;,]", str(a)) if t.strip()}
    sb = {t.strip().lower() for t in re.split(r"[;,]", str(b)) if t.strip()}
    return bool(sa and sb and (sa & sb))


def cohort_homophily(cohort: Cohort, attributes=("grad_year", "major", "clubs")) -> list[dict]:
    """E–I index on confirmed participant ties for each available survey attribute.

    E–I = (external − internal) / total ties. −1 = perfectly homophilous (ties stay within
    the same group); +1 = perfectly heterophilous. Needs the attribute survey to be present.
    """
    G = cohort.graph
    pkeys = [p.key for p in cohort.participants]
    psub = G.subgraph(pkeys)
    out = []
    for attr in attributes:
        vals = {k: G.nodes[k].get(f"attr_{attr}", "") for k in pkeys}
        if not any(vals.values()):
            continue  # attribute not collected
        internal = external = 0
        for u, v in psub.edges():
            if not (vals.get(u) and vals.get(v)):
                continue
            if _same_group(vals[u], vals[v]):
                internal += 1
            else:
                external += 1
        total = internal + external
        if total:
            out.append({"attribute": attr, "internal": internal, "external": external,
                        "ei_index": round((external - internal) / total, 3)})
    return out


def cohort_equity(cohort: Cohort) -> dict:
    """Inequality of social position across participants + isolation (belonging risk)."""
    from .cmc_sim import gini  # reuse the existing Gini helper

    G = cohort.graph
    pkeys = [p.key for p in cohort.participants]
    psub = G.subgraph(pkeys)
    sizes = [len(p.connections) for p in cohort.participants]            # raw network size
    cohort_deg = [psub.degree(k) for k in pkeys]                         # ties to other participants
    isolated = [G.nodes[k]["label"] for k in pkeys if psub.degree(k) == 0]
    return {
        "network_size_gini": round(gini(sizes), 4) if sizes else 0.0,
        "cohort_degree_gini": round(gini(cohort_deg), 4) if any(cohort_deg) else 0.0,
        "n_isolated_participants": len(isolated),
        "isolated_participants": isolated,
    }


# --------------------------------------------------------------------------- #
# Demo cohort (synthetic, committable) + report + run
# --------------------------------------------------------------------------- #

def make_demo_cohort(root: str | Path, n_participants: int = 4, seed: int = 7) -> Path:
    """Write a synthetic, overlapping cohort to ``root`` (for tests & demonstration).

    Deterministic given ``seed`` (uses a simple LCG so no Math.random dependency).
    Participants share alters and list one another, so the merge yields real edges.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    state = seed

    def rnd() -> float:
        nonlocal state
        state = (1103515245 * state + 12345) % (2 ** 31)
        return state / (2 ** 31)

    names = [f"Person {i:02d}" for i in range(40)]
    urls = [f"https://www.linkedin.com/in/person{i:02d}" for i in range(40)]
    pnames = [f"Participant {chr(65+i)}" for i in range(n_participants)]
    purls = [f"https://www.linkedin.com/in/participant{chr(97+i)}" for i in range(n_participants)]

    meta = {}
    for i in range(n_participants):
        pid = f"p{chr(97+i)}"
        meta[pid] = {"name": pnames[i], "url": purls[i]}
        rows = []
        # Each participant knows a random subset of the shared alter pool...
        for j in range(40):
            if rnd() < 0.35:
                rows.append({"First Name": names[j].split()[0], "Last Name": names[j].split()[1],
                             "URL": urls[j], "Email Address": "",
                             "Company": f"Company {j % 8}", "Position": "Analyst",
                             "Connected On": "01 Jan 2025"})
        # ...and lists some of the other participants (confirmed cohort ties).
        for k in range(n_participants):
            if k != i and rnd() < 0.5:
                rows.append({"First Name": pnames[k].split()[0], "Last Name": pnames[k].split()[1],
                             "URL": purls[k], "Email Address": "",
                             "Company": "Cohort", "Position": "Student", "Connected On": "01 Jan 2025"})
        d = root / pid
        d.mkdir(exist_ok=True)
        header = ("Notes:\n\"synthetic demo cohort\"\n\n"
                  "First Name,Last Name,URL,Email Address,Company,Position,Connected On\n")
        body = "".join(
            f'{r["First Name"]},{r["Last Name"]},{r["URL"]},,{r["Company"]},{r["Position"]},{r["Connected On"]}\n'
            for r in rows)
        (d / "Connections.csv").write_text(header + body, encoding="utf-8")

    (root / "participants.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Synthetic survey attributes so homophily/equity can be demonstrated.
    majors = ["Economics", "Government", "Economics-Accounting", "Data Science"]
    years = ["2026", "2027", "2028"]
    clubs = ["Investment Fund", "Mock Trial", "Consulting Group", "Athenaeum"]
    alines = ["id,name,profile_url,consent,grad_year,major,minor,clubs,varsity_team,org_affiliations,hometown_state,notes"]
    for i in range(n_participants):
        pid = f"p{chr(97+i)}"
        mj = majors[int(rnd() * len(majors)) % len(majors)]
        yr = years[int(rnd() * len(years)) % len(years)]
        cl = clubs[int(rnd() * len(clubs)) % len(clubs)]
        alines.append(f"{pid},{pnames[i]},{purls[i]},yes,{yr},{mj},,{cl},,,CA,")
    (root / "attributes.csv").write_text("\n".join(alines) + "\n", encoding="utf-8")
    return root


def write_report(cohort: Cohort, metrics: dict, out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    L = ["# Cohort network — REAL edges from merged exports\n",
         "> Every edge here is observed (a participant listing a real connection), not "
         "inferred. Entity resolution is by LinkedIn profile URL where available.\n",
         f"\n**Participants:** {metrics['participants']}  ·  **Unique people:** {metrics['unique_persons']}"
         f"  ·  **Real edges:** {metrics['real_edges']}\n",
         f"\n**Confirmed ties among participants:** {metrics['confirmed_cohort_ties']} "
         f"(cohort density {metrics['cohort_density']})\n",
         f"\n**Resolution:** {metrics['match_by_url']} contacts matched by profile URL, "
         f"{metrics['match_by_name']} by name+company (lower confidence).\n",
         f"\n**Overlap rate:** {metrics['overlap_rate']:.0%} of people are known by ≥2 participants.\n"]
    if metrics["top_shared_connections"]:
        L.append("\n## People the cohort collectively knows (real shared connections)\n")
        L.append("\n| Person | Known by N participants |\n|---|---|")
        for nm, n in metrics["top_shared_connections"]:
            L.append(f"| {nm} | {n} |")
    if metrics["top_brokers"]:
        L.append("\n\n## Brokers (highest betweenness among shared contacts)\n")
        L.append("\n| Person | Betweenness |\n|---|---|")
        for nm, b in metrics["top_brokers"]:
            L.append(f"| {nm} | {b} |")

    eq = metrics.get("equity", {})
    if eq:
        L.append("\n\n## Equity & belonging\n")
        L.append(f"- Network-size inequality (Gini of each participant's connection count): "
                 f"**{eq.get('network_size_gini')}**.")
        L.append(f"- Cohort-embeddedness inequality (Gini of ties to other participants): "
                 f"**{eq.get('cohort_degree_gini')}**.")
        iso = eq.get("isolated_participants", [])
        L.append(f"- **Isolated participants** (no confirmed tie to anyone else in the cohort — "
                 f"a belonging/retention flag): {len(iso)}"
                 + (f" — {', '.join(iso)}" if iso else ""))

    homo = metrics.get("homophily", [])
    if homo:
        L.append("\n\n## Homophily (do ties stay within groups?)\n")
        L.append("E–I index ∈ [−1, +1]: −1 = ties stay within the same group (homophilous), "
                 "+1 = ties cross groups. Requires the attribute survey.\n")
        L.append("\n| Attribute | Within-group ties | Cross-group ties | E–I |\n|---|---|---|---|")
        for h in homo:
            L.append(f"| {h['attribute']} | {h['internal']} | {h['external']} | {h['ei_index']} |")
    else:
        L.append("\n\n*Add `attributes.csv` (see `docs/cohort_survey_template.csv`) to unlock "
                 "homophily-by-major/year/club analysis.*\n")

    L.append("\n\n## How to grow this\n")
    L.append("- Add one folder per participant under the cohort dir + their profile URL in "
             "`participants.json`. Re-run. Each new export multiplies the observable edges.\n")
    out = out_dir / "cohort_report.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out


def run(cohort_dir: str | Path, out_dir: str | Path) -> dict:
    participants = load_cohort(cohort_dir)
    if not participants:
        raise SystemExit(f"No participant exports found under {cohort_dir}")
    cohort = build_cohort_graph(participants)
    metrics = cohort_metrics(cohort)

    out_dir = Path(out_dir)
    report = write_report(cohort, metrics, out_dir)
    # Serialisable graph for Gephi (drop set attrs).
    H = cohort.graph.copy()
    for _, d in H.nodes(data=True):
        d.pop("known_by", None)
    for _, _, d in H.edges(data=True):
        d["sources"] = ";".join(sorted(d.get("sources", [])))
    gexf = out_dir / "cohort.gexf"
    nx.write_gexf(H, gexf)

    web = _write_cohort_web(cohort, metrics, out_dir / "cohort_web.html")
    return {"report": str(report), "gexf": str(gexf), "web": str(web), "metrics": metrics}


def _write_cohort_web(cohort: Cohort, metrics: dict, out: Path) -> Path:
    G = cohort.graph
    nodes, edges = [], []
    for n, d in G.nodes(data=True):
        part = d["is_participant"]
        nodes.append({
            "id": n, "label": d["label"] if part else "",
            "title": f"{d['label']}"
                     + (" · PARTICIPANT" if part else f" · known by {d['n_known_by']}"),
            "color": "#e15759" if part else ("#f6c85f" if d["shared"] else "#5b8def"),
            "value": 30 if part else (6 + 5 * d["n_known_by"]),
            "shape": "dot",
        })
    for u, v, d in G.edges(data=True):
        edges.append({"from": u, "to": v,
                      "color": "#e15759" if d.get("confirmed") else "rgba(150,160,175,.25)",
                      "width": 2 if d.get("confirmed") else 0.5})
    cards = [("Participants", metrics["participants"]),
             ("People", metrics["unique_persons"]),
             ("Real edges", metrics["real_edges"]),
             ("Cohort ties", metrics["confirmed_cohort_ties"]),
             ("Shared (≥2)", f"{metrics['overlap_rate']:.0%}")]
    cards_html = "".join(f'<div class=card><div class=num>{v}</div><div class=lab>{k}</div></div>'
                         for k, v in cards)
    html = (_COHORT_TEMPLATE
            .replace("%%CARDS%%", cards_html)
            .replace("%%NODES%%", json.dumps(nodes))
            .replace("%%EDGES%%", json.dumps(edges)))
    out.write_text(html, encoding="utf-8")
    return out


def main(argv=None):
    import argparse
    repo = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description="Merge multiple LinkedIn exports into a real-edge cohort graph")
    ap.add_argument("--cohort", type=Path, default=repo / "data/raw/cohort",
                    help="Directory of participant export subfolders")
    ap.add_argument("--out", type=Path, default=repo / "reports/cohort")
    ap.add_argument("--demo", action="store_true", help="Generate a synthetic demo cohort first")
    args = ap.parse_args(argv)
    if args.demo:
        make_demo_cohort(args.cohort)
    res = run(args.cohort, args.out)
    m = res["metrics"]
    print(f"Cohort: {m['participants']} participants → {m['unique_persons']} people, "
          f"{m['real_edges']} REAL edges, {m['confirmed_cohort_ties']} confirmed cohort ties.")
    print(f"Reports in {args.out}/ — open cohort_web.html")
    return res


_COHORT_TEMPLATE = """<!DOCTYPE html><html><head><meta charset=utf-8>
<title>Cohort network (real edges)</title>
<script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
<style>
 body{margin:0;background:#0e1116;color:#e6e8eb;font:15px -apple-system,sans-serif}
 header{padding:18px 24px} h1{margin:0;font-size:20px}
 .sub{color:#9aa4b2;margin:4px 0 14px;max-width:760px}
 .cards{display:flex;gap:12px;flex-wrap:wrap} .card{background:#171b22;border:1px solid #232a35;border-radius:12px;padding:10px 16px}
 .num{font-size:22px;font-weight:700} .lab{color:#9aa4b2;font-size:11px;text-transform:uppercase}
 .leg{padding:8px 24px;color:#9aa4b2;font-size:13px;border-top:1px solid #232a35}
 .leg i{display:inline-block;width:11px;height:11px;border-radius:3px;margin:0 4px 0 12px;vertical-align:-1px}
 #net{height:74vh}
</style></head><body>
<header><h1>Cohort network — real edges</h1>
 <div class=sub>Red = participants (people who shared their export). Yellow = real connections shared by
   2+ participants (bridges). Blue = a single participant's connection. Red lines = confirmed ties
   between participants. Every edge is observed, not inferred.</div>
 <div class=cards>%%CARDS%%</div></header>
<div class=leg><i style="background:#e15759"></i>participant<i style="background:#f6c85f"></i>shared connection
 <i style="background:#5b8def"></i>single-list connection
 &nbsp;·&nbsp; <input id=q placeholder="search a person… (Enter)"
   style="background:#171b22;color:#e6e8eb;border:1px solid #2b3340;border-radius:7px;padding:5px 9px;font-size:13px;width:220px">
 <span id=qs style="color:#e15759;font-size:12px"></span>
 <span style="font-size:12px">· click a node to isolate its real ties · click empty space to reset</span></div>
<div id=net></div>
<script>
 const NODES=%%NODES%%, EDGES=%%EDGES%%;
 const nodes=new vis.DataSet(NODES), edges=new vis.DataSet(EDGES);
 const net=new vis.Network(document.getElementById('net'),{nodes,edges},{
  nodes:{font:{color:'#e6e8eb',size:14},borderWidth:2},
  edges:{smooth:false},
  physics:{barnesHut:{gravitationalConstant:-12000,springLength:130,damping:.5},stabilization:{iterations:200}},
  interaction:{hover:true,tooltipDelay:120}});
 const oNode={}; NODES.forEach(n=>oNode[n.id]=n.color);
 const oEdge={}; edges.get().forEach(e=>oEdge[e.id]=e.color);
 const DIMN='rgba(120,130,145,.10)', DIME='rgba(120,130,145,.04)';
 function focus(id){
   const keep=new Set(net.getConnectedNodes(id)); keep.add(id);
   const ke=new Set(net.getConnectedEdges(id));
   nodes.update(NODES.map(n=>({id:n.id,color:keep.has(n.id)?oNode[n.id]:DIMN})));
   edges.update(Object.keys(oEdge).map(eid=>({id:eid,color:ke.has(eid)?oEdge[eid]:DIME})));
 }
 function reset(){
   nodes.update(NODES.map(n=>({id:n.id,color:oNode[n.id]})));
   edges.update(Object.keys(oEdge).map(eid=>({id:eid,color:oEdge[eid]})));
 }
 net.on('click',p=>{ p.nodes.length?focus(p.nodes[0]):reset(); });
 net.on('hoverNode',p=>{ if(!net.getSelectedNodes().length) focus(p.node); });
 net.on('blurNode',()=>{ if(!net.getSelectedNodes().length) reset(); });
 const box=document.getElementById('q'), st=document.getElementById('qs');
 box.addEventListener('keydown',e=>{ if(e.key!=='Enter')return;
   const t=box.value.trim().toLowerCase();
   const hit=t&&NODES.find(n=>((n.label||'')+(n.title||'')).toLowerCase().includes(t));
   if(hit){ net.selectNodes([hit.id]); net.focus(hit.id,{scale:1.3,animation:true}); focus(hit.id); st.textContent=''; }
   else st.textContent='no match'; });
</script></body></html>
"""


if __name__ == "__main__":
    main()
