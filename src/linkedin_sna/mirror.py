"""Algorithmic self + interest-gap analysis.

Two pure helpers (unit-testable on synthetic data):

- :func:`parse_ad_targeting` — turn the wide, single-row ad_targeting frame
  into a tidy ``{category: [values]}`` map, correctly handling the
  pandas-mangled duplicate column names that LinkedIn's Ad_Targeting.csv
  produces (e.g. ``"Company Names"``, ``"Company Names.1"``, …).

- :func:`interest_fingerprint` — build the owner's attention/aspiration
  fingerprint from export activity data (company follows, saved jobs,
  learning, events) and optionally cross it against the network person table
  to surface aspirational gaps (followed but NOT in network).

Thin orchestrator:

- :func:`run` — writes a markdown "what the machine thinks of you" report and
  a simple interest-vs-network chart into *reports_dir*.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive — safe in headless / test environments
import matplotlib.pyplot as plt
import pandas as pd

from .li.export import Export


# ---------------------------------------------------------------------------
# parse_ad_targeting
# ---------------------------------------------------------------------------


def parse_ad_targeting(df: pd.DataFrame) -> dict[str, list[str]]:
    """Turn the wide, single-row ``ad_targeting`` frame into ``{category: [values]}``.

    LinkedIn's ``Ad_Targeting.csv`` contains DUPLICATED column headers (e.g.
    multiple ``"Company Names"`` columns for each inferred company).  When
    *pandas* reads such a file it mangles the names to
    ``"Company Names"``, ``"Company Names.1"``, ``"Company Names.2"``, … so
    that all columns are kept internally.

    This function:

    1. Strips the ``.N`` numeric suffix from every column name to recover the
       base category name.
    2. Groups all non-empty values under that base name.

    Parameters
    ----------
    df:
        Wide, single-row DataFrame produced by reading ``Ad_Targeting.csv``
        (as stored in :attr:`Export.ad_targeting`).

    Returns
    -------
    ``dict[str, list[str]]`` mapping each inferred-profile category to the
    list of values LinkedIn placed in that category.  Empty / NaN cells are
    excluded.
    """
    if df.empty:
        return {}

    result: dict[str, list[str]] = {}
    row = df.iloc[0]
    for col, val in row.items():
        # Strip pandas duplicate suffix: "Name.1", "Name.42", etc.
        base = re.sub(r"\.\d+$", "", str(col)).strip()
        val_str = str(val).strip()
        # Exclude blank / NaN cells produced by keep_default_na=False reads.
        if val_str and val_str.lower() not in ("nan", "none"):
            result.setdefault(base, []).append(val_str)
    return result


# ---------------------------------------------------------------------------
# interest_fingerprint
# ---------------------------------------------------------------------------


def interest_fingerprint(
    exp: Export,
    person: pd.DataFrame | None = None,
) -> dict:
    """Build the owner's attention/aspiration fingerprint from export signals.

    Reads :attr:`Export.company_follows`, :attr:`Export.saved_jobs`,
    :attr:`Export.learning`, and :attr:`Export.events` to capture what the
    owner follows and learns.  When *person* is supplied the fingerprint is
    crossed against the network: which followed companies already have a
    foothold in the connections graph ("in network"), and which do not
    ("aspirational gaps")?

    Parameters
    ----------
    exp:
        Populated :class:`~linkedin_sna.li.export.Export` dataclass.
    person:
        Optional person table (e.g. from
        :func:`~linkedin_sna.li.resolve.build_person_table`) with at least a
        ``"Company"`` column.  When absent, ``in_network`` is empty and all
        followed companies become ``aspirational_gaps``.

    Returns
    -------
    dict with keys:

    - ``followed_companies`` — list[str] of company names the owner follows.
    - ``saved_job_companies`` — list[str] extracted from saved-jobs (if the
      frame carries a recognisable company column).
    - ``learning_titles`` — list[str] of content titles from learning history.
    - ``event_names`` — list[str] of event names saved / attended.
    - ``in_network`` — followed companies that appear as a connection's employer.
    - ``aspirational_gaps`` — followed companies NOT represented in the network.
    """
    # ---- followed companies ------------------------------------------------
    followed: list[str] = []
    if not exp.company_follows.empty and "Organization" in exp.company_follows.columns:
        followed = [
            str(c).strip()
            for c in exp.company_follows["Organization"]
            if str(c).strip()
        ]

    # ---- saved-job companies -----------------------------------------------
    saved_job_companies: list[str] = []
    if not exp.saved_jobs.empty:
        for col in ("Company Name", "Company", "Employer", "company name"):
            if col in exp.saved_jobs.columns:
                saved_job_companies = [
                    str(c).strip()
                    for c in exp.saved_jobs[col]
                    if str(c).strip()
                ]
                break

    # ---- learning content --------------------------------------------------
    learning_titles: list[str] = []
    if not exp.learning.empty and "Content Title" in exp.learning.columns:
        learning_titles = [
            str(t).strip()
            for t in exp.learning["Content Title"]
            if str(t).strip()
        ]

    # ---- events ------------------------------------------------------------
    event_names: list[str] = []
    if not exp.events.empty and "Event Name" in exp.events.columns:
        event_names = [
            str(e).strip()
            for e in exp.events["Event Name"]
            if str(e).strip()
        ]

    # ---- cross with network ------------------------------------------------
    network_companies: set[str] = set()
    if person is not None and not person.empty and "Company" in person.columns:
        network_companies = {
            str(c).strip().lower()
            for c in person["Company"]
            if str(c).strip()
        }

    # Preserve original casing by building a lowercase → original map.
    followed_lower: dict[str, str] = {c.lower(): c for c in followed}
    in_network = [
        followed_lower[k] for k in followed_lower if k in network_companies
    ]
    aspirational_gaps = [
        followed_lower[k] for k in followed_lower if k not in network_companies
    ]

    return {
        "followed_companies": followed,
        "saved_job_companies": saved_job_companies,
        "learning_titles": learning_titles,
        "event_names": event_names,
        "in_network": in_network,
        "aspirational_gaps": aspirational_gaps,
    }


# ---------------------------------------------------------------------------
# run — thin orchestrator
# ---------------------------------------------------------------------------


def run(
    person: pd.DataFrame,
    exp: Export,
    reports_dir: str | Path,
) -> Path:
    """Write a markdown "what the machine thinks of you" report and a chart.

    Parameters
    ----------
    person:
        Person table (output of
        :func:`~linkedin_sna.li.resolve.build_person_table`).
    exp:
        Full :class:`~linkedin_sna.li.export.Export` dataclass.
    reports_dir:
        Directory to write report and chart into (created if absent).

    Returns
    -------
    :class:`pathlib.Path` to the written markdown file.
    """
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    targeting = parse_ad_targeting(exp.ad_targeting)
    fp = interest_fingerprint(exp, person=person)

    # ---- markdown ----------------------------------------------------------
    lines: list[str] = [
        "# What the Machine Thinks of You",
        "",
        f"**Owner:** {exp.owner_name or 'Unknown'}",
        "",
    ]

    # Ad targeting section.
    lines.append("## LinkedIn Ad Targeting Profile")
    lines.append("")
    if targeting:
        lines += [
            "| Category | Values |",
            "|---|---|",
        ]
        for cat, vals in sorted(targeting.items()):
            lines.append(f"| {cat} | {', '.join(vals)} |")
        lines.append("")
    else:
        lines += ["_No ad targeting data found._", ""]

    # Interest fingerprint section.
    lines += [
        "## Interest & Aspiration Fingerprint",
        "",
        f"- **Followed companies:** {len(fp['followed_companies'])}",
        f"- **In your network:** {len(fp['in_network'])}",
        f"- **Aspirational gaps (followed but not in network):** {len(fp['aspirational_gaps'])}",
        "",
    ]

    if fp["followed_companies"]:
        lines += ["### Followed Companies", ""]
        in_net_set = set(fp["in_network"])
        for c in fp["followed_companies"]:
            tag = "✓ in network" if c in in_net_set else "gap"
            lines.append(f"- **{c}** — _{tag}_")
        lines.append("")

    if fp["aspirational_gaps"]:
        lines += [
            "### Aspirational Gaps",
            "",
            "_These companies appear in your follows/targets but have no "
            "representative among your first-degree connections:_",
            "",
        ]
        for c in fp["aspirational_gaps"]:
            lines.append(f"- {c}")
        lines.append("")

    if fp["learning_titles"]:
        lines += ["### Learning History (recent)", ""]
        for t in fp["learning_titles"][:10]:
            lines.append(f"- {t}")
        if len(fp["learning_titles"]) > 10:
            lines.append(f"_… and {len(fp['learning_titles']) - 10} more_")
        lines.append("")

    if fp["event_names"]:
        lines += ["### Events", ""]
        for e in fp["event_names"][:10]:
            lines.append(f"- {e}")
        lines.append("")

    if fp["saved_job_companies"]:
        lines += ["### Saved Job Companies", ""]
        for c in fp["saved_job_companies"][:10]:
            lines.append(f"- {c}")
        lines.append("")

    md_path = reports_dir / "mirror_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    # ---- chart -------------------------------------------------------------
    _write_interest_chart(fp, reports_dir)

    return md_path


def _write_interest_chart(fp: dict, reports_dir: Path) -> Path | None:
    """Horizontal bar chart: followed companies coloured by in-network / gap status.

    Returns the path written, or ``None`` if there is nothing to plot.
    """
    followed = fp["followed_companies"]
    if not followed:
        return None

    in_net_set = set(fp["in_network"])
    labels = [c[:30] + "…" if len(c) > 30 else c for c in followed]
    colors = ["steelblue" if c in in_net_set else "tomato" for c in followed]

    n = len(labels)
    fig, ax = plt.subplots(figsize=(8, max(3, 0.45 * n)))
    y_pos = list(range(n))
    ax.barh(y_pos, [1] * n, color=colors, height=0.6, edgecolor="white")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.xaxis.set_visible(False)
    ax.set_xlim(0, 1.6)
    ax.set_title(
        "Followed Companies  ·  blue = in network  ·  red = aspirational gap",
        fontsize=10,
        pad=10,
    )
    ax.invert_yaxis()  # top → first item

    plt.tight_layout()
    chart_path = reports_dir / "mirror_interest_chart.png"
    fig.savefig(chart_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return chart_path
