"""Behavioral & intent analysis from a LinkedIn Complete Export.

Public API
----------
``classify_query(q) -> str``
    Label a single search query as "role/title", "company", "person",
    "school", or "other".

``search_top_terms(exp, n=25) -> pd.DataFrame``
    Top-n query terms with counts; includes monthly search-volume series as
    ``_monthly`` attribute on the returned DataFrame.

``engagement_footprint(exp) -> dict``
    Counts of follows / reactions / comments / votes / saves, plus lists of
    followed names, comment texts, and reaction-type breakdown.

``inferences_summary(exp) -> list[str]``
    Tidy list of LinkedIn's inferences about you; job-seeking-type entries
    are highlighted.

``login_behavior(exp) -> dict``
    Hour-of-day distribution, device classes (iPhone / desktop / other),
    and distinct IP count. Robust to the unusual date format.

``run(exp, reports_dir) -> dict``
    Write ``behavior_report.md`` (narrative) + ``behavior_charts.png``.
    Graceful when any or all sections are empty.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless backend — must precede pyplot import
import matplotlib.pyplot as plt
import pandas as pd

# ---------------------------------------------------------------------------
# classify_query
# ---------------------------------------------------------------------------

_ROLE_WORDS: frozenset[str] = frozenset(
    [
        "intern", "internship",
        "analyst", "associate",
        "manager", "management",
        "consultant", "consulting",
        "banking", "investment",
        "founder", "founding",
        "principal",
        "partner",
        "recruiter", "recruiting",
        "vp", "vice president",
        "director",
        "broker", "brokerage",
        "engineer", "engineering",
        "developer", "developer",
        "designer",
        "executive",
        "officer",
        "president",
        "lead", "leader",
        "head of",
        "specialist",
        "coordinator",
        "representative",
        "advisor",
        "strategist",
        "scientist",
        "researcher",
        "data",
        "product",
        "sales",
        "marketing",
        "finance",
        "accounting",
        "attorney",
        "lawyer",
        "doctor",
        "physician",
        "nurse",
        "teacher",
        "professor",
        "position",
        "role",
        "job",
        "career",
        "hire",
        "hiring",
        "talent",
        "staff",
    ]
)

_SCHOOL_WORDS: frozenset[str] = frozenset(
    ["college", "university", "school", "institute", "academy", "polytechnic"]
)


def classify_query(q: str) -> str:
    """Label a search query as one of five categories.

    Categories
    ----------
    "role/title"
        Query contains a recognisable job-function word.
    "school"
        Query contains an education-institution keyword.
    "person"
        Two (or more) capitalised tokens, no role word.
    "company"
        Single-word all-caps or a multi-word query that doesn't fit above.
    "other"
        Fallthrough.

    Parameters
    ----------
    q:
        Raw query string (may be empty).

    Returns
    -------
    One of: "role/title", "school", "person", "company", "other".
    """
    if not q or not q.strip():
        return "other"

    lower = q.lower()

    # Role / title check — any role word present → role/title.
    for word in _ROLE_WORDS:
        if re.search(r"\b" + re.escape(word) + r"\b", lower):
            return "role/title"

    # School check.
    for word in _SCHOOL_WORDS:
        if re.search(r"\b" + re.escape(word) + r"\b", lower):
            return "school"

    # Person heuristic: two or more tokens where each starts with a capital letter.
    tokens = q.split()
    cap_tokens = [t for t in tokens if t and t[0].isupper() and t[0].isalpha()]
    if len(tokens) >= 2 and len(cap_tokens) >= 2:
        return "person"

    return "other"


# ---------------------------------------------------------------------------
# search_top_terms
# ---------------------------------------------------------------------------

def search_top_terms(exp, n: int = 25) -> tuple[pd.DataFrame, pd.Series]:
    """Return the top-n search queries by frequency.

    Parameters
    ----------
    exp:
        Duck-typed export object exposing ``exp.search_queries`` DataFrame
        with columns ``Time`` (datetime) and ``Search Query`` (str).
    n:
        Maximum number of rows to return.

    Returns
    -------
    Tuple of:
        - DataFrame with columns ``Search Query`` and ``count`` (sorted descending).
        - Monthly search-volume Series indexed by period (for trend charts).
    """
    sq = exp.search_queries
    if sq is None or sq.empty or "Search Query" not in sq.columns:
        return pd.DataFrame(columns=["Search Query", "count"]), pd.Series(dtype=int)

    counts = (
        sq["Search Query"]
        .value_counts()
        .reset_index()
    )
    counts.columns = ["Search Query", "count"]
    top = counts.head(n).reset_index(drop=True)

    # Monthly volume series.
    if "Time" in sq.columns and not sq["Time"].isna().all():
        try:
            times = pd.to_datetime(sq["Time"], utc=True, errors="coerce")
            # Drop tz before converting to period to avoid pandas warning.
            monthly = times.dt.tz_localize(None).dt.to_period("M").value_counts().sort_index()
        except Exception:
            monthly = pd.Series(dtype=int)
    else:
        monthly = pd.Series(dtype=int)

    return top, monthly


# ---------------------------------------------------------------------------
# engagement_footprint
# ---------------------------------------------------------------------------

def engagement_footprint(exp) -> dict:
    """Summarise engagement actions from the export.

    Returns
    -------
    dict with keys:
        follows (int), reactions (int), comments (int), votes (int),
        saves (int), followed_names (list[str]), comment_texts (list[str]),
        reaction_types (dict[str, int]).
    """
    def _safe_len(df) -> int:
        try:
            return len(df) if df is not None and not df.empty else 0
        except Exception:
            return 0

    def _safe_col(df, col: str) -> list:
        try:
            if df is None or df.empty or col not in df.columns:
                return []
            return df[col].dropna().tolist()
        except Exception:
            return []

    follows = _safe_len(exp.member_follows)
    reactions = _safe_len(exp.reactions)
    comments = _safe_len(exp.comments)
    votes = _safe_len(exp.votes)
    saves = _safe_len(exp.saved_items)

    followed_names = _safe_col(exp.member_follows, "FullName")

    comment_texts = _safe_col(exp.comments, "Message")

    # Reaction-type breakdown.
    reaction_types: dict[str, int] = {}
    try:
        r = exp.reactions
        if r is not None and not r.empty and "Type" in r.columns:
            reaction_types = r["Type"].value_counts().to_dict()
    except Exception:
        pass

    return {
        "follows": follows,
        "reactions": reactions,
        "comments": comments,
        "votes": votes,
        "saves": saves,
        "followed_names": followed_names,
        "comment_texts": comment_texts,
        "reaction_types": reaction_types,
    }


# ---------------------------------------------------------------------------
# inferences_summary
# ---------------------------------------------------------------------------

_JOB_SEEK_KEYWORDS: frozenset[str] = frozenset(
    ["job", "seeker", "seeking", "career", "employ", "hiring", "recruit", "looking"]
)


def inferences_summary(exp) -> list[str]:
    """Tidy LinkedIn's inferences into a readable list.

    Job-seeking-type inferences are marked with a ``[!]`` prefix.

    Parameters
    ----------
    exp:
        Duck-typed export object exposing ``exp.inferences`` DataFrame.

    Returns
    -------
    List of formatted strings, one per inference row.
    """
    try:
        inf = exp.inferences
        if inf is None or inf.empty:
            return []
    except Exception:
        return []

    lines: list[str] = []
    for _, row in inf.iterrows():
        category = str(row.get("Category", "")).strip()
        type_of = str(row.get("Type of inference", "")).strip()
        desc = str(row.get("Description", "")).strip()
        value = str(row.get("Inference", "")).strip()

        label = f"{category} / {type_of}" if category else type_of
        entry = f"{label}: {value}"
        if desc:
            entry += f" ({desc})"

        # Highlight job-seeking inferences.
        combined_lower = (label + " " + desc + " " + value).lower()
        if any(kw in combined_lower for kw in _JOB_SEEK_KEYWORDS):
            entry = f"[!] {entry}"

        lines.append(entry)

    return lines


# ---------------------------------------------------------------------------
# login_behavior
# ---------------------------------------------------------------------------

_LOGIN_DATE_FORMATS: list[str] = [
    "%a %b %d %H:%M:%S UTC %Y",   # "Thu Sep 05 22:22:07 UTC 2024"
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%SZ",
]


def _parse_login_dates(series: pd.Series) -> pd.Series:
    """Parse the unusual LinkedIn login-date strings into UTC datetimes."""
    for fmt in _LOGIN_DATE_FORMATS:
        try:
            parsed = pd.to_datetime(series, format=fmt, utc=True, errors="coerce")
            if parsed.notna().sum() > 0:
                return parsed
        except Exception:
            continue
    # Last resort — let pandas infer.
    return pd.to_datetime(series, utc=True, errors="coerce")


def _device_class(ua: str) -> str:
    """Classify a User Agent string as 'iPhone', 'Android', 'desktop', or 'other'."""
    if not ua or pd.isna(ua):
        return "other"
    ua_lower = str(ua).lower()
    if "iphone" in ua_lower or "ipad" in ua_lower:
        return "iPhone"
    if "android" in ua_lower:
        return "Android"
    if any(kw in ua_lower for kw in ("windows", "macintosh", "linux", "x11")):
        return "desktop"
    return "other"


def login_behavior(exp) -> dict:
    """Analyse login patterns from the export.

    Returns
    -------
    dict with keys:
        hour_distribution (dict[int, int] — counts by hour of day 0–23),
        device_classes (dict[str, int]),
        distinct_ip_count (int).
    """
    try:
        logins = exp.logins
        if logins is None or logins.empty:
            return {"hour_distribution": {}, "device_classes": {}, "distinct_ip_count": 0}
    except Exception:
        return {"hour_distribution": {}, "device_classes": {}, "distinct_ip_count": 0}

    # Parse dates.
    if "Login Date" in logins.columns:
        dates = _parse_login_dates(logins["Login Date"])
    else:
        dates = pd.Series(pd.NaT, index=logins.index)

    # Hour distribution.
    hours = dates.dt.hour.dropna().astype(int)
    hour_distribution: dict[int, int] = {}
    for h, cnt in hours.value_counts().items():
        hour_distribution[int(h)] = int(cnt)

    # Device classes.
    if "User Agent" in logins.columns:
        device_classes: dict[str, int] = {}
        for ua in logins["User Agent"].fillna(""):
            cls = _device_class(ua)
            device_classes[cls] = device_classes.get(cls, 0) + 1
    else:
        device_classes = {}

    # Distinct IPs.
    distinct_ip_count = 0
    if "IP Address" in logins.columns:
        distinct_ip_count = int(logins["IP Address"].dropna().nunique())

    return {
        "hour_distribution": hour_distribution,
        "device_classes": device_classes,
        "distinct_ip_count": distinct_ip_count,
    }


# ---------------------------------------------------------------------------
# run()
# ---------------------------------------------------------------------------

def run(exp, reports_dir) -> dict:
    """Analyse all behavioral data and write artifacts to *reports_dir*.

    Writes
    ------
    behavior_report.md
        Narrative report covering: what you search for, engagement voice,
        LinkedIn's inferences, and usage patterns.
    behavior_charts.png
        Multi-panel chart: search-volume trend, top-query bar, login-hour
        histogram, device-class pie.

    Parameters
    ----------
    exp:
        Duck-typed export object (see module docstring for attributes).
    reports_dir:
        Output directory (created if absent).

    Returns
    -------
    dict with keys ``report_md`` and ``charts_png``.
    """
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Gather data.
    top_terms, monthly = search_top_terms(exp)
    footprint = engagement_footprint(exp)
    inf_list = inferences_summary(exp)
    login_info = login_behavior(exp)

    # Classify role/title percentage.
    sq = getattr(exp, "search_queries", None)
    role_pct: float | None = None
    if sq is not None and not sq.empty and "Search Query" in sq.columns:
        labels = sq["Search Query"].apply(classify_query)
        n_total = len(labels)
        n_role = int((labels == "role/title").sum())
        role_pct = 100.0 * n_role / n_total if n_total > 0 else 0.0

    has_any_data = (
        (sq is not None and not sq.empty and "Search Query" in sq.columns)
        or footprint["follows"] > 0
        or footprint["reactions"] > 0
        or footprint["comments"] > 0
        or footprint["votes"] > 0
        or footprint["saves"] > 0
        or len(inf_list) > 0
        or login_info["distinct_ip_count"] > 0
    )

    md_path = reports_dir / "behavior_report.md"
    charts_path = reports_dir / "behavior_charts.png"

    _write_report(
        md_path, top_terms, monthly, footprint, inf_list, login_info,
        role_pct, has_any_data,
    )
    _write_charts(charts_path, top_terms, monthly, login_info)

    return {"report_md": md_path, "charts_png": charts_path}


# ---------------------------------------------------------------------------
# Chart rendering
# ---------------------------------------------------------------------------

def _write_charts(
    path: Path,
    top_terms: pd.DataFrame,
    monthly: pd.Series,
    login_info: dict,
) -> Path:
    """Render a multi-panel PNG and save to *path*."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # Panel (0,0): Search volume over time (monthly).
    ax = axes[0, 0]
    if monthly is not None and not monthly.empty:
        labels = [str(p) for p in monthly.index]
        ax.bar(range(len(labels)), monthly.values, color="#4e79a7")
        step = max(1, len(labels) // 8)
        ax.set_xticks(range(0, len(labels), step))
        ax.set_xticklabels(labels[::step], rotation=45, ha="right", fontsize=7)
        ax.set_title("Monthly search volume")
        ax.set_ylabel("Searches")
    else:
        ax.text(0.5, 0.5, "No search data", ha="center", va="center",
                transform=ax.transAxes, color="grey")
        ax.set_title("Monthly search volume")

    # Panel (0,1): Top-query bar chart.
    ax = axes[0, 1]
    if not top_terms.empty:
        n_bars = min(15, len(top_terms))
        sub = top_terms.head(n_bars)
        ax.barh(range(n_bars), sub["count"].values, color="#e15759")
        ax.set_yticks(range(n_bars))
        ax.set_yticklabels(sub["Search Query"].tolist(), fontsize=7)
        ax.invert_yaxis()
        ax.set_title("Top search queries")
        ax.set_xlabel("Count")
    else:
        ax.text(0.5, 0.5, "No search data", ha="center", va="center",
                transform=ax.transAxes, color="grey")
        ax.set_title("Top search queries")

    # Panel (1,0): Login hour histogram.
    ax = axes[1, 0]
    hd = login_info.get("hour_distribution", {})
    if hd:
        hours = list(hd.keys())
        counts = list(hd.values())
        ax.bar(hours, counts, color="#76b7b2")
        ax.set_xticks(range(0, 24, 2))
        ax.set_xlabel("Hour of day (UTC)")
        ax.set_ylabel("Logins")
        ax.set_title("Login hour distribution")
    else:
        ax.text(0.5, 0.5, "No login data", ha="center", va="center",
                transform=ax.transAxes, color="grey")
        ax.set_title("Login hour distribution")

    # Panel (1,1): Device class breakdown.
    ax = axes[1, 1]
    dc = login_info.get("device_classes", {})
    if dc:
        ax.pie(
            list(dc.values()),
            labels=list(dc.keys()),
            autopct="%1.0f%%",
            startangle=90,
        )
        ax.set_title("Device types")
    else:
        ax.text(0.5, 0.5, "No login data", ha="center", va="center",
                transform=ax.transAxes, color="grey")
        ax.set_title("Device types")

    fig.suptitle("LinkedIn behavioral & intent signals", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------

def _write_report(
    path: Path,
    top_terms: pd.DataFrame,
    monthly: pd.Series,
    footprint: dict,
    inf_list: list[str],
    login_info: dict,
    role_pct: float | None,
    has_any_data: bool,
) -> Path:
    """Write a markdown narrative report to *path* and return it."""
    L: list[str] = []
    L.append("# LinkedIn behavior & intent\n")
    L.append("> Auto-generated from your LinkedIn Complete Export.\n")

    if not has_any_data:
        L.append(
            "\n**No behavioral data found.** This export appears to be a Basic "
            "export (no search history, logins, or engagement data). "
            "Request a Complete export from LinkedIn Settings to unlock this analysis.\n"
        )
        path.write_text("\n".join(L) + "\n", encoding="utf-8")
        return path

    # --- What you hunt for ---------------------------------------------------
    L.append("\n## What you search for\n")
    if not top_terms.empty:
        if role_pct is not None:
            L.append(
                f"**{role_pct:.1f}%** of your searches are for roles or job titles — "
                "a strong job-search signal.\n"
            )
        L.append("\n| Query | Count |\n|---|---|")
        for _, row in top_terms.head(20).iterrows():
            L.append(f"| {row['Search Query']} | {row['count']} |")
    else:
        L.append("_No search history in this export._\n")

    # --- Engagement voice ----------------------------------------------------
    L.append("\n## Engagement footprint\n")
    L.append(
        f"- **Follows:** {footprint['follows']}\n"
        f"- **Reactions:** {footprint['reactions']}\n"
        f"- **Comments:** {footprint['comments']}\n"
        f"- **Poll votes:** {footprint['votes']}\n"
        f"- **Saved items:** {footprint['saves']}\n"
    )

    rt = footprint.get("reaction_types", {})
    if rt:
        L.append("\n**Reaction breakdown:**\n")
        L.append("\n| Type | Count |\n|---|---|")
        for rtype, cnt in sorted(rt.items(), key=lambda x: -x[1]):
            L.append(f"| {rtype} | {cnt} |")

    followed = footprint.get("followed_names", [])
    if followed:
        sample = followed[:10]
        L.append(f"\n**Recent follows (sample):** {', '.join(str(n) for n in sample)}\n")

    comment_texts = footprint.get("comment_texts", [])
    if comment_texts:
        sample = comment_texts[:5]
        L.append("\n**Recent comments (sample):**\n")
        for txt in sample:
            L.append(f"> {str(txt)[:120]}\n")

    # --- What LinkedIn infers ------------------------------------------------
    L.append("\n## What LinkedIn infers about you\n")
    if inf_list:
        job_entries = [e for e in inf_list if e.startswith("[!]")]
        other_entries = [e for e in inf_list if not e.startswith("[!]")]
        if job_entries:
            L.append("**Job-seeking signals LinkedIn has detected:**\n")
            for e in job_entries:
                L.append(f"- {e}\n")
        if other_entries:
            L.append("\n**Other inferences:**\n")
            for e in other_entries[:20]:
                L.append(f"- {e}\n")
    else:
        L.append("_No inference data in this export._\n")

    # --- How you use LinkedIn ------------------------------------------------
    L.append("\n## How you use LinkedIn\n")
    hd = login_info.get("hour_distribution", {})
    dc = login_info.get("device_classes", {})
    ip_count = login_info.get("distinct_ip_count", 0)

    if hd or dc or ip_count:
        if hd:
            peak_hour = max(hd, key=hd.__getitem__)
            L.append(f"- **Peak login hour (UTC):** {peak_hour}:00\n")
        if dc:
            top_device = max(dc, key=dc.__getitem__)
            L.append(f"- **Primary device:** {top_device}\n")
            breakdown = ", ".join(f"{k}: {v}" for k, v in sorted(dc.items(), key=lambda x: -x[1]))
            L.append(f"- **Device breakdown:** {breakdown}\n")
        if ip_count:
            L.append(f"- **Distinct IPs seen:** {ip_count}\n")
    else:
        L.append("_No login data in this export._\n")

    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path
