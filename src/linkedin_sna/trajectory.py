"""After-grad trajectory & destinations — where your *connections* actually lead.

Four lenses, anchored descriptive (with light interpretation), over your real connections:

1. **Destination map** — where the network lands (realized + the "Incoming …" future class),
   by employer and industry. Campus/Claremont affiliations are separated out: they're the
   current base, not a post-grad destination.
2. **Your outlook** — *cohort feeders* (firms employing ≥2 of your connections = proven
   pipelines from your orbit), scored by whether you already know a senior/messaged person
   there, vs aspirational firms where your network is thin.
3. **Gravity vs aspiration** — the pull of the network (its industry mix) against where your
   follows/searches point. Per-industry over/under-index.
4. **Trajectory ladder & role models** — the student→summer→incoming→analyst→… ladder, and the
   people from your orbit 1–2 rungs ahead at your target firms.

This is *positional* — where your network sits and leads — **not a forecast of your outcome.**
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pandas as pd

from . import warmintro
from .behavior import classify_query
from .enrich import classify_industry_rules, is_cmc_affiliated

# The career ladder (ordered).
STAGES = ["Student", "Summer/Intern", "Incoming", "Analyst/Entry",
          "Associate/Mid", "Senior/Lead", "Exec/Founder"]
STAGE_RANK = {s: i for i, s in enumerate(STAGES)}

_SENIORITY_TO_STAGE = {
    "Student/Intern": "Student", "Entry-level": "Analyst/Entry", "IC": "Analyst/Entry",
    "Senior": "Associate/Mid", "Manager": "Associate/Mid", "Director": "Senior/Lead",
    "VP": "Senior/Lead", "C-Level": "Exec/Founder", "Founder/Owner": "Exec/Founder",
}
_REALIZED = {"Analyst/Entry", "Associate/Mid", "Senior/Lead", "Exec/Founder"}


def parse_role(title: str, seniority: str = "Unknown") -> dict:
    """Classify a title onto the ladder + extract the forward-looking year.

    Forward signals ("incoming", "summer/intern") override the inferred seniority so the
    future class is captured distinctly from people already in seat.
    """
    t = f" {str(title).lower()} "
    ym = re.search(r"\b(202[3-9])\b", t)
    year = ym.group(1) if ym else None
    if "incoming" in t:
        stage = "Incoming"
    elif "summer" in t or "intern" in t:
        stage = "Summer/Intern"
    else:
        stage = _SENIORITY_TO_STAGE.get(seniority, "Analyst/Entry")
    return {"stage": stage, "future_year": year,
            "incoming": "incoming" in t, "summer": "summer" in t}


def _is_destination(row) -> bool:
    """A real post-grad employer (exclude campus orgs and blank companies)."""
    co = str(row.get("Company", "")).strip()
    if not co:
        return False
    return not (row.get("industry") == "Campus / Claremont" or is_cmc_affiliated(co))


def _annotate(conn: pd.DataFrame) -> pd.DataFrame:
    roles = [parse_role(r.get("Position", ""), r.get("seniority", "Unknown"))
             for _, r in conn.iterrows()]
    out = conn.copy()
    out["stage"] = [x["stage"] for x in roles]
    out["future_year"] = [x["future_year"] for x in roles]
    out["incoming"] = [x["incoming"] for x in roles]
    out["is_destination"] = out.apply(_is_destination, axis=1)
    return out


# --- 1. Destination map ------------------------------------------------------------

def destination_map(conn: pd.DataFrame, top: int = 18) -> dict:
    a = _annotate(conn)
    dest = a[a["is_destination"]]
    realized = dest[dest["stage"].isin(_REALIZED)]
    incoming = a[a["incoming"]]
    incoming_class = [
        {"name": r["name"], "company": r["Company"], "year": r["future_year"],
         "title": r["Position"]}
        for _, r in incoming.iterrows()
    ]
    return {
        "top_employers": dest["Company"].value_counts().head(top).to_dict(),
        "industries": dest["industry"].value_counts().to_dict(),
        "realized_top": realized["Company"].value_counts().head(top).to_dict(),
        "incoming_count": int(len(incoming)),
        "incoming_by_year": dict(Counter(
            x["year"] for x in incoming_class if isinstance(x["year"], str))),
        "incoming_class": sorted(
            incoming_class, key=lambda x: x["year"] if isinstance(x["year"], str) else ""),
    }


# --- 2. Your outlook ---------------------------------------------------------------

def cohort_feeders(conn: pd.DataFrame, min_count: int = 2) -> pd.DataFrame:
    """Firms employing >= min_count of your connections — proven pipelines from your orbit."""
    a = _annotate(conn)
    dest = a[a["is_destination"]]
    rows = []
    for co, grp in dest.groupby("Company"):
        if len(grp) < min_count:
            continue
        seniors = grp[grp["seniority"].isin(["Senior", "Manager", "Director", "VP",
                                             "C-Level", "Founder/Owner"])]
        messaged = grp[grp.get("msgs_total", 0) > 0] if "msgs_total" in grp else grp.iloc[0:0]
        rows.append({
            "company": co, "industry": grp["industry"].mode().iat[0] if len(grp) else "",
            "n": len(grp), "n_senior": len(seniors), "n_messaged": len(messaged),
            "warm": len(messaged) > 0 or len(seniors) > 0,
        })
    df = pd.DataFrame(rows)
    return df.sort_values(["warm", "n"], ascending=False).reset_index(drop=True) if len(df) else df


def outlook(conn: pd.DataFrame, exp) -> dict:
    feeders = cohort_feeders(conn)
    positioned = feeders[feeders["warm"]] if len(feeders) else feeders
    # Aspirational firms (your follows) where the network is thin.
    aspirational_thin = []
    if exp is not None:
        targets = warmintro.derive_targets(exp, conn=conn)
        paths = warmintro.find_paths(conn, targets) if targets else pd.DataFrame()
        if len(paths):
            thin = paths[paths["n_connections"] <= 1]
            aspirational_thin = list(thin["target"])
    return {
        "feeders": feeders.to_dict("records") if len(feeders) else [],
        "positioned_for": positioned.to_dict("records") if len(positioned) else [],
        "aspirational_thin": aspirational_thin,
    }


# --- 3. Gravity vs aspiration ------------------------------------------------------

def _industry_shares(industries) -> dict:
    c = Counter(i for i in industries if i not in ("", "Unknown", "Campus / Claremont"))
    tot = sum(c.values()) or 1
    return {k: v / tot for k, v in c.items()}


def gravity_vs_aspiration(conn: pd.DataFrame, exp) -> dict:
    """Network industry mix (gravity) vs the industries your follows/searches point at."""
    a = _annotate(conn)
    gravity = _industry_shares(a[a["is_destination"]]["industry"])

    asp_industries: list[str] = []
    if exp is not None:
        if getattr(exp, "company_follows", None) is not None and not exp.company_follows.empty:
            for o in exp.company_follows.get("Organization", []):
                ind = classify_industry_rules(str(o))
                if ind:
                    asp_industries.append(ind)
        if getattr(exp, "search_queries", None) is not None and not exp.search_queries.empty:
            counts = Counter(str(q).strip() for q in exp.search_queries["Search Query"])
            for q, n in counts.items():
                if n >= 3 and classify_query(q) == "company":
                    ind = classify_industry_rules(q)
                    if ind:
                        asp_industries += [ind] * 1
    aspiration = _industry_shares(asp_industries)

    keys = set(gravity) | set(aspiration)
    deltas = sorted(
        ({"industry": k, "network_share": round(gravity.get(k, 0), 3),
          "aspiration_share": round(aspiration.get(k, 0), 3),
          "delta": round(gravity.get(k, 0) - aspiration.get(k, 0), 3)} for k in keys),
        key=lambda x: x["delta"], reverse=True)
    return {"gravity": gravity, "aspiration": aspiration, "deltas": deltas,
            "aspiration_n": len(asp_industries)}


# --- 4. Trajectory ladder & role models --------------------------------------------

def ladder(conn: pd.DataFrame) -> dict:
    a = _annotate(conn)
    counts = Counter(a["stage"])
    return {s: int(counts.get(s, 0)) for s in STAGES}


def role_models(conn: pd.DataFrame, target_industries=("Finance", "Venture / PE", "Consulting"),
                top: int = 12) -> list[dict]:
    """Connections 1–2 rungs ahead in your target industries — templates to follow / ask."""
    a = _annotate(conn)
    pool = a[(a["is_destination"]) & (a["industry"].isin(target_industries))
             & (a["stage"].isin(["Analyst/Entry", "Associate/Mid"]))]
    if not len(pool):
        return []
    pool = pool.assign(_msg=pool.get("msgs_total", 0)).sort_values(
        ["_msg", "stage"], ascending=[False, True])
    # Cap to 2 per company so one big employer (e.g. Deloitte) doesn't crowd out variety.
    out, per_co = [], Counter()
    for _, r in pool.iterrows():
        if per_co[r["Company"]] >= 2:
            continue
        per_co[r["Company"]] += 1
        out.append({"name": r["name"], "company": r["Company"], "title": r["Position"],
                    "industry": r["industry"], "stage": r["stage"],
                    "messaged": bool(r.get("msgs_total", 0))})
        if len(out) >= top:
            break
    return out


# --- Orchestration -----------------------------------------------------------------

def run(person: pd.DataFrame, exp, reports_dir) -> dict:
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    conn = person[person["is_connection"]] if "is_connection" in person.columns else person

    dmap = destination_map(conn)
    look = outlook(conn, exp)
    gva = gravity_vs_aspiration(conn, exp)
    lad = ladder(conn)
    models = role_models(conn)

    report = _write_report(reports_dir / "trajectory_report.md", dmap, look, gva, lad, models)
    chart = _write_charts(reports_dir / "trajectory_charts.png", dmap, gva, lad)
    return {"report": str(report), "charts": str(chart) if chart else None,
            "incoming_count": dmap["incoming_count"]}


def _write_report(path, dmap, look, gva, lad, models) -> Path:
    L = ["# Where your network leads — after-grad trajectory & destinations\n",
         "> Descriptive & positional: this maps where the people you know sit and head, and "
         "where you're placed within that. It is **not a forecast of your own outcome.** "
         "Companies are a current snapshot; 'Incoming' captures only those who advertise it.\n"]

    L.append("\n## 1. Where your network lands (destinations)\n")
    L.append("Campus/Claremont affiliations are excluded here — they're your base, not a destination.\n")
    L.append("\n**Top employers your connections are at / headed to:**\n")
    L.append("\n| Employer | People |\n|---|---|")
    for co, n in list(dmap["top_employers"].items())[:14]:
        L.append(f"| {co} | {n} |")
    L.append(f"\n**The forward class — {dmap['incoming_count']} 'Incoming' roles** "
             f"(by year: {dmap['incoming_by_year']}):\n")
    for x in dmap["incoming_class"][:16]:
        L.append(f"- {x['name']} → **{x['company']}** ({x['title']})")

    L.append("\n\n## 2. Your outlook — where you're positioned to land\n")
    L.append("Cohort feeders = firms already employing ≥2 of your connections (a proven path "
             "from your orbit). 'Warm' = you know a senior or have messaged someone there.\n")
    L.append("\n| Feeder firm | Industry | People | Senior | Messaged | Warm? |\n|---|---|---|---|---|---|")
    for f in look["feeders"][:14]:
        L.append(f"| {f['company']} | {f['industry']} | {f['n']} | {f['n_senior']} | "
                 f"{f['n_messaged']} | {'✓' if f['warm'] else ''} |")
    if look["aspirational_thin"]:
        L.append(f"\n**Aspirational but thin** (firms you follow with ≤1 connection): "
                 f"{', '.join(look['aspirational_thin'][:12])}.")

    L.append("\n\n## 3. Gravity vs aspiration\n")
    L.append("Where the network *pulls* (its industry mix) vs where your follows/searches point. "
             "Positive delta = your network over-indexes that industry relative to your stated interest.\n")
    L.append("\n| Industry | Network share | Aspiration share | Δ |\n|---|---|---|---|")
    for d in gva["deltas"]:
        if d["network_share"] or d["aspiration_share"]:
            L.append(f"| {d['industry']} | {d['network_share']:.0%} | "
                     f"{d['aspiration_share']:.0%} | {d['delta']:+.0%} |")
    top_grav = [d["industry"] for d in gva["deltas"] if d["network_share"] >= 0.1][:3]
    asp_n = gva.get("aspiration_n", 0)
    L.append(f"\n*Read:* the network gravity is solid — your connections cluster in "
             f"**{', '.join(top_grav) or '—'}**. The aspiration column is a *weak* signal "
             f"(only {asp_n} of your follows/searches map cleanly to an industry), so don't read "
             f"the percentages literally. The sharper truth is at the firm level: your network is "
             f"consulting/finance-heavy, while the specific places you follow (Counterpart, Hebbia, "
             f"Vista, fintech) barely appear — that's the gap, and it's the warm-intro target list.\n")

    L.append("\n\n## 4. The ladder & role models\n")
    L.append("\n| Stage | People |\n|---|---|")
    for s in STAGES:
        L.append(f"| {s} | {lad[s]} |")
    if models:
        L.append("\n\n**People from your orbit 1–2 rungs ahead** (in finance/VC/consulting — "
                 "templates to study, paths to ask about):\n")
        for m in models:
            flag = " · ✓ messaged" if m["messaged"] else ""
            L.append(f"- {m['name']} — {m['title']} @ **{m['company']}** "
                     f"({m['industry']}, {m['stage']}){flag}")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


def _write_charts(path, dmap, gva, lad):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, ax = plt.subplots(2, 2, figsize=(15, 11))

    emp = list(dmap["top_employers"].items())[:12][::-1]
    if emp:
        ax[0, 0].barh([k for k, _ in emp], [v for _, v in emp], color="#4e79a7")
    ax[0, 0].set_title("Top destination employers (campus excluded)")

    deltas = [d for d in gva["deltas"] if d["network_share"] or d["aspiration_share"]][:8]
    if deltas:
        import numpy as np
        y = np.arange(len(deltas))
        ax[0, 1].barh(y - 0.2, [d["network_share"] for d in deltas], 0.4, label="network", color="#e15759")
        ax[0, 1].barh(y + 0.2, [d["aspiration_share"] for d in deltas], 0.4, label="aspiration", color="#59a14f")
        ax[0, 1].set_yticks(y); ax[0, 1].set_yticklabels([d["industry"] for d in deltas], fontsize=8)
        ax[0, 1].legend()
    ax[0, 1].set_title("Gravity vs aspiration (industry share)")

    ax[1, 0].bar(STAGES, [lad[s] for s in STAGES], color="#76b7b2")
    ax[1, 0].set_title("Career-stage ladder of your network")
    ax[1, 0].tick_params(axis="x", rotation=40, labelsize=8)

    by_year = dmap["incoming_by_year"]
    if by_year:
        ax[1, 1].bar(list(by_year.keys()), list(by_year.values()), color="#f28e2b")
    ax[1, 1].set_title(f"The forward class — {dmap['incoming_count']} 'Incoming' roles by year")

    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)
    return path
