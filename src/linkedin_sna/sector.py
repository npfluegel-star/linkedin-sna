"""Sector lens — focus the whole "where does my network reach" analysis on one industry.

Reusable: pass any sector (tech, healthcare, government, finance, …) and get a focused
read — your **footholds** (real connections there), **feeders** (firms you reach), the
**forward class** (incoming roles), **warm-intro gaps** (sector firms you follow/target
with nobody), and **role models** 1–2 rungs ahead. Footholds and gaps are real; centrality
caveats from the inferred graph don't apply here (this is membership + your own ties).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd

from . import warmintro
from .trajectory import parse_role

# A sector = a set of enrich-industry labels plus company-name keywords (broad nets).
SECTORS: dict[str, dict] = {
    "tech": {
        "label": "Tech (broad)",
        "industries": ["Tech / Software"],
        "keywords": ["google", "alphabet", "meta", "facebook", "apple", "amazon", "microsoft",
                     "nvidia", "netflix", "salesforce", "adobe", "oracle", "uber", "airbnb",
                     "stripe", "plaid", "databricks", "snowflake", "anthropic", "openai",
                     "scale ai", "ramp", "kalshi", "falconx", "hebbia", "novig",
                     "moov", "pontera", "claros", "brex", "mercury", "figma", "notion",
                     "airtable", "palantir", "coinbase", "robinhood", "software", " labs",
                     " ai ", ".ai", "fintech", "technologies", "saas", " cloud"],
    },
    "healthcare": {
        "label": "Healthcare / Biotech",
        "industries": ["Healthcare / Biotech"],
        "keywords": ["health", "bio", "pharma", "medical", "therapeutics", "hospital",
                     "genentech", "pfizer", "moderna", "clinic"],
    },
    "finance": {
        "label": "Finance & IB",
        "industries": ["Finance"],
        "keywords": ["capital", "securities", "bank", "goldman", "morgan", "citi", "jefferies",
                     "evercore", "lazard", "pjt", "cowen", "guggenheim", "barclays", "ubs"],
    },
    "vc": {
        "label": "Venture / PE",
        "industries": ["Venture / PE"],
        "keywords": ["ventures", "capital", "partners", "equity", "growth fund"],
    },
    "consulting": {
        "label": "Consulting",
        "industries": ["Consulting"],
        "keywords": ["consulting", "advisory", "mckinsey", "bain", "bcg", "deloitte",
                     "accenture", "analysis group", "cornerstone"],
    },
    "government": {
        "label": "Government / Nonprofit",
        "industries": ["Government / Nonprofit"],
        "keywords": ["government", "congress", "senate", "house of representatives",
                     "nonprofit", "foundation", "policy", "department of"],
    },
}

_SENIOR = {"Senior", "Manager", "Director", "VP", "C-Level", "Founder/Owner"}


def in_sector(company: str, industry: str, sector_def: dict) -> bool:
    if industry in sector_def["industries"]:
        return True
    c = f" {str(company).lower()} "
    return any(k in c for k in sector_def["keywords"])


def sector_slice(conn: pd.DataFrame, sector_def: dict) -> pd.DataFrame:
    """The connections that fall in the sector (your footholds)."""
    mask = conn.apply(lambda r: in_sector(r.get("Company", ""), r.get("industry", ""), sector_def), axis=1)
    return conn[mask].copy()


def _rank(df: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(
        _sen=df.get("seniority", "Unknown").map(lambda s: s in _SENIOR),
        _msg=df.get("msgs_total", 0),
    )
    return df.sort_values(["_msg", "_sen"], ascending=False)


def sector_standing(conn: pd.DataFrame) -> list[tuple[str, int]]:
    """How many connections you have in each known sector — your sector strength ranking."""
    out = []
    for name, sdef in SECTORS.items():
        out.append((sdef["label"], len(sector_slice(conn, sdef))))
    return sorted(out, key=lambda x: -x[1])


def analyze(conn: pd.DataFrame, exp, sector: str) -> dict:
    sdef = SECTORS[sector]
    sl = sector_slice(conn, sdef)
    sl = sl.assign(stage=[parse_role(p, s).get("stage")
                          for p, s in zip(sl.get("Position", ""), sl.get("seniority", "Unknown"))])

    feeders = []
    for co, grp in sl.groupby("Company"):
        senior = grp[grp.get("seniority", "").isin(_SENIOR)]
        messaged = grp[grp.get("msgs_total", 0) > 0]
        feeders.append({"company": co, "n": len(grp), "n_senior": len(senior),
                        "n_messaged": len(messaged), "warm": len(senior) > 0 or len(messaged) > 0})
    feeders.sort(key=lambda x: (-x["n"], not x["warm"]))

    incoming = sl[sl["stage"] == "Incoming"]
    role_models = _rank(sl[sl["stage"].isin(["Analyst/Entry", "Associate/Mid"])]).head(10)

    # Gaps: firms you follow/target that are in this sector but you know nobody at.
    gaps = []
    if exp is not None:
        targets = warmintro.derive_targets(exp, conn=conn)
        for t in targets:
            if not in_sector(t, "", sdef):
                continue
            known = sl["Company"].apply(lambda c: warmintro.company_matches(t, c)).any() if len(sl) else False
            if not known:
                gaps.append(t)

    return {
        "label": sdef["label"], "n_foothold": len(sl), "n_network": len(conn),
        "footholds": _rank(sl)[["name", "Company", "Position", "seniority"]]
            .assign(messaged=_rank(sl).get("msgs_total", 0) > 0).head(20).to_dict("records"),
        "feeders": feeders[:12],
        "incoming": [{"name": r["name"], "company": r["Company"], "title": r["Position"]}
                     for _, r in incoming.iterrows()],
        "role_models": [{"name": r["name"], "company": r["Company"], "title": r["Position"],
                         "messaged": bool(r.get("msgs_total", 0))} for _, r in role_models.iterrows()],
        "gaps": gaps,
        "standing": sector_standing(conn),
    }


def run(person: pd.DataFrame, exp, reports_dir, sector: str = "tech") -> dict:
    if sector not in SECTORS:
        raise ValueError(f"Unknown sector '{sector}'. Known: {list(SECTORS)}")
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    conn = person[person["is_connection"]] if "is_connection" in person.columns else person
    a = analyze(conn, exp, sector)

    rank = [i for i, (lab, _) in enumerate(a["standing"], 1) if lab == a["label"]]
    rank_txt = f"#{rank[0]} of {len(a['standing'])} sectors" if rank else ""
    pct = a["n_foothold"] / max(1, a["n_network"])

    L = [f"# {a['label']} — your position in the sector\n",
         "> Footholds and gaps are **real** (actual connections / real absences). This is "
         "membership + your own ties, so the inferred-graph centrality caveats don't apply here.\n",
         f"\n**Footholds:** {a['n_foothold']} connections ({pct:.0%} of your network) — your "
         f"**{rank_txt}** by raw count.\n"]

    L.append("\n**Your sector standing (connections per sector):** "
             + " · ".join(f"{lab} {n}" for lab, n in a["standing"]) + "\n")

    L.append("\n## Your footholds — who you actually know here\n")
    L.append("\n| Name | Company | Title | Seniority | Talked? |\n|---|---|---|---|---|")
    for r in a["footholds"]:
        L.append(f"| {r['name']} | {r['Company']} | {str(r['Position'])[:32]} | "
                 f"{r['seniority']} | {'✓' if r['messaged'] else ''} |")

    if a["feeders"]:
        L.append("\n\n## Feeders — firms in the sector you reach\n")
        L.append("\n| Firm | People | Senior | Messaged | Warm? |\n|---|---|---|---|---|")
        for f in a["feeders"]:
            L.append(f"| {f['company']} | {f['n']} | {f['n_senior']} | {f['n_messaged']} | "
                     f"{'✓' if f['warm'] else ''} |")

    if a["incoming"]:
        L.append("\n\n## The forward class — peers *heading into* the sector\n")
        for x in a["incoming"]:
            L.append(f"- {x['name']} → **{x['company']}** ({x['title']})")

    if a["role_models"]:
        L.append("\n\n## Role models — 1–2 rungs ahead in the sector\n")
        for m in a["role_models"]:
            L.append(f"- {m['name']} — {m['title']} @ **{m['company']}**"
                     + (" · ✓ messaged" if m["messaged"] else ""))

    if a["gaps"]:
        L.append("\n\n## Warm-intro gaps — sector firms you follow/target with nobody\n")
        L.append(", ".join(a["gaps"]) + "\n")

    out = reports_dir / f"{sector}_report.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return {"report": str(out), "sector": sector, "n_foothold": a["n_foothold"],
            "rank": rank_txt, "gaps": a["gaps"]}


def main(argv=None):
    import argparse
    from .li.export import load_export
    from .li.resolve import build_person_table
    repo = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description="Sector lens over your LinkedIn network")
    ap.add_argument("--sector", default="tech", choices=list(SECTORS))
    ap.add_argument("--export", type=Path, default=repo / "data/raw/export")
    ap.add_argument("--out", type=Path, default=repo / "reports/phase2")
    args = ap.parse_args(argv)
    exp = load_export(args.export)
    person = build_person_table(exp)
    res = run(person, exp, args.out, args.sector)
    print(f"{res['sector']}: {res['n_foothold']} footholds ({res['rank']}). "
          f"Gaps: {', '.join(res['gaps'][:8]) or 'none'}")
    print(f"→ {res['report']}")
    return res


if __name__ == "__main__":
    main()
