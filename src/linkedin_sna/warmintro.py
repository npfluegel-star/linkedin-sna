"""Warm-intro / target-gap engine — the actually-useful, all-real-data tool.

Cross your real first-degree connections against the firms you're targeting (pulled from
your follows + company-like searches, plus any you name) and answer, per target:
  - WHO you already know there (your warm path in), ranked by how usable the intro is
    (have you actually messaged them? are they senior enough to help?), and
  - where you know NOBODY (a gap to close), with same-industry "adjacent" contacts who
    might bridge you in.

No inferred edges here — every row is a real connection at a real company.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pandas as pd

from .enrich import classify_industry_rules

# Tokens stripped when normalizing company names for matching.
_STOP = {"inc", "inc.", "llc", "ltd", "corp", "corporation", "co", "co.", "company",
         "group", "partners", "lp", "llp", "the", "&", "and", "holdings", "global"}

# How "usable" a contact is as an intro, by inferred seniority.
_SENIORITY_RANK = {
    "C-Level": 5, "Founder/Owner": 5, "VP": 4, "Director": 4, "Partner": 4,
    "Manager": 3, "Senior": 3, "IC": 2, "Entry-level": 1, "Student/Intern": 1,
    "Unknown": 1,
}


def norm_company(name: str) -> str:
    """Lowercase, strip punctuation and corporate suffixes for fuzzy matching."""
    s = re.sub(r"[^a-z0-9 ]", " ", str(name).lower())
    toks = [t for t in s.split() if t not in _STOP]
    return " ".join(toks).strip()


def company_matches(target: str, company: str) -> bool:
    """True if a connection's company plausibly equals the target firm."""
    t, c = norm_company(target), norm_company(company)
    if not t or not c:
        return False
    if t == c:
        return True
    # Substring either way, but guard against tiny tokens causing false hits.
    shorter = t if len(t) <= len(c) else c
    longer = c if shorter is t else t
    return len(shorter) >= 4 and shorter in longer


def _looks_like_person(query: str, conn_names: set[str]) -> bool:
    """True if a search query contains one of your connections' full names — i.e. you
    were searching a *person* (often "Firstname Lastname firm"), not a target company."""
    nq = norm_company(query)
    for nm in conn_names:
        if len(nm.split()) >= 2 and nm in nq:
            return True
    return False


def derive_targets(exp, conn: pd.DataFrame | None = None,
                   extra: list[str] | None = None, min_search_count: int = 3,
                   include_searches: bool = False) -> list[str]:
    """Target firms = companies you follow + any you name (your curated list).

    Targets should be *intentional*. Raw searches are too noisy to auto-scrape (they're
    full of person lookups and typos), so search-derivation is OFF by default; enable it
    with ``include_searches=True`` and it keeps only queries that map to a known industry,
    appear >= ``min_search_count`` times, and don't contain a connection's full name.
    Your search *intent* is analysed separately in the behavior module.
    """
    targets: list[str] = []
    if exp is not None and getattr(exp, "company_follows", None) is not None \
            and not exp.company_follows.empty and "Organization" in exp.company_follows:
        targets += [str(o) for o in exp.company_follows["Organization"] if str(o).strip()]

    if include_searches and exp is not None and getattr(exp, "search_queries", None) is not None \
            and not exp.search_queries.empty and "Search Query" in exp.search_queries:
        conn_names = {norm_company(n) for n in conn["name"]} if conn is not None and "name" in conn else set()
        counts = Counter(str(q).strip() for q in exp.search_queries["Search Query"] if str(q).strip())
        for q, n in counts.items():
            if (n >= min_search_count and classify_industry_rules(q) is not None
                    and len(q.split()) <= 3 and not _looks_like_person(q, conn_names)):
                targets.append(q)

    targets += list(extra or [])
    # Dedup by normalized form, keep first surface form.
    seen, out = set(), []
    for t in targets:
        k = norm_company(t)
        if k and k not in seen:
            seen.add(k)
            out.append(t)
    return out


def _best_contact_sort_key(row: pd.Series) -> tuple:
    messaged = 1 if row.get("msgs_total", 0) and row["msgs_total"] > 0 else 0
    sen = _SENIORITY_RANK.get(row.get("seniority", "Unknown"), 1)
    return (messaged, sen, int(row.get("msgs_total", 0) or 0))


def find_paths(conn: pd.DataFrame, targets: list[str]) -> pd.DataFrame:
    """For each target: count of connections there + the single best intro contact."""
    rows = []
    for t in targets:
        mask = conn["Company"].fillna("").apply(lambda c: company_matches(t, c))
        hits = conn[mask]
        if len(hits):
            ranked = hits.loc[
                sorted(hits.index, key=lambda i: _best_contact_sort_key(hits.loc[i]), reverse=True)
            ]
            best = ranked.iloc[0]
            rows.append({
                "target": t,
                "n_connections": len(hits),
                "best_contact": best["name"],
                "best_title": best.get("Position", ""),
                "talked": bool(best.get("msgs_total", 0) and best["msgs_total"] > 0),
                "all_contacts": list(ranked["name"]),
                "industry": classify_industry_rules(t) or "",
            })
        else:
            rows.append({"target": t, "n_connections": 0, "best_contact": "",
                         "best_title": "", "talked": False, "all_contacts": [],
                         "industry": classify_industry_rules(t) or ""})
    df = pd.DataFrame(rows)
    return df.sort_values(["n_connections", "talked"], ascending=False).reset_index(drop=True)


def adjacent_bridges(conn: pd.DataFrame, industry: str, k: int = 3) -> list[str]:
    """Senior, already-messaged contacts in the same industry — possible indirect intros."""
    if not industry:
        return []
    pool = conn[conn["industry"] == industry].copy()
    if pool.empty:
        return []
    pool["_score"] = pool.apply(_best_contact_sort_key, axis=1)
    pool = pool.sort_values("_score", ascending=False)
    return list(pool["name"].head(k))


def run(person: pd.DataFrame, exp, reports_dir, extra_targets: list[str] | None = None) -> dict:
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    conn = person[person["is_connection"]] if "is_connection" in person.columns else person

    targets = derive_targets(exp, conn=conn, extra=extra_targets)
    paths = find_paths(conn, targets)
    warm = paths[paths["n_connections"] > 0]
    gaps = paths[paths["n_connections"] == 0]

    L = ["# Warm-intro / target-gap report\n",
         "> All real data — every contact below is an actual first-degree connection at "
         "that company. No inferred ties.\n",
         f"\n**Targets analysed:** {len(targets)} (from your follows + searched firms"
         + (" + your list" if extra_targets else "") + ")  ·  "
         f"**Warm:** {len(warm)}  ·  **Gaps:** {len(gaps)}\n"]

    L.append("\n## ✅ Warm paths — firms where you already know someone\n")
    L.append("\n| Target | You know | Best intro | Talked? |\n|---|---|---|---|")
    for _, r in warm.iterrows():
        flag = "✓ messaged" if r["talked"] else "not yet"
        L.append(f"| {r['target']} | {r['n_connections']} | {r['best_contact']} "
                 f"({str(r['best_title'])[:34]}) | {flag} |")

    L.append("\n\n## ⚠️ Gaps — firms you're chasing but know nobody at\n")
    for _, r in gaps.iterrows():
        bridges = adjacent_bridges(conn, r["industry"])
        hint = (f" — adjacent ({r['industry']}): {', '.join(bridges)}" if bridges
                else " — no same-industry contact either")
        L.append(f"- **{r['target']}**{hint}")

    out = reports_dir / "warm_intro_report.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    # Flat CSV of every contact at every warm target, for working the list.
    csv_rows = []
    for _, r in warm.iterrows():
        for nm in r["all_contacts"]:
            csv_rows.append({"target": r["target"], "contact": nm})
    pd.DataFrame(csv_rows).to_csv(reports_dir / "warm_paths.csv", index=False)

    return {"report": str(out), "csv": str(reports_dir / "warm_paths.csv"),
            "n_targets": len(targets), "n_warm": len(warm), "n_gaps": len(gaps)}
