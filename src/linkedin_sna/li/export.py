"""Load every relevant file from a full LinkedIn export directory.

LinkedIn's export is a folder of CSVs with assorted quirks (the ``Connections.csv``
preamble; ``Ad_Targeting.csv``'s duplicated header names). Each loader is defensive:
a missing or empty file yields an empty frame rather than an error, so partial exports
still work.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..load import load_connections


def _safe_read(path: Path, **kw) -> pd.DataFrame:
    """Read a CSV, returning an empty frame if it's missing or header-only."""
    if not path.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, **kw)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    except pd.errors.ParserError:
        # Some exports (e.g. SearchQueries) contain unquoted commas in a field.
        # Fall back to the tolerant Python engine, skipping malformed rows.
        try:
            df = pd.read_csv(path, dtype=str, keep_default_na=False,
                             on_bad_lines="skip", engine="python", **kw)
        except Exception:
            return pd.DataFrame()
    df.columns = [c.strip() for c in df.columns]
    return df


def _safe_read_glob(root: Path, pattern: str, **kw) -> pd.DataFrame:
    """Read the first CSV matching a glob (engagement files carry a member-id suffix)."""
    matches = sorted(root.glob(pattern))
    return _safe_read(matches[0], **kw) if matches else pd.DataFrame()


@dataclass
class Export:
    """All loaded frames from one export, plus the resolved owner identity."""

    root: Path
    connections: pd.DataFrame
    messages: pd.DataFrame
    invitations: pd.DataFrame
    learning: pd.DataFrame
    positions: pd.DataFrame
    education: pd.DataFrame
    skills: pd.DataFrame
    company_follows: pd.DataFrame
    events: pd.DataFrame
    saved_jobs: pd.DataFrame
    job_prefs: pd.DataFrame
    ad_targeting: pd.DataFrame
    profile: pd.DataFrame
    # Behavioral / engagement files (present only in the "Complete" export).
    search_queries: pd.DataFrame = field(default_factory=pd.DataFrame)
    ads_clicked: pd.DataFrame = field(default_factory=pd.DataFrame)
    inferences: pd.DataFrame = field(default_factory=pd.DataFrame)
    member_follows: pd.DataFrame = field(default_factory=pd.DataFrame)
    reactions: pd.DataFrame = field(default_factory=pd.DataFrame)
    comments: pd.DataFrame = field(default_factory=pd.DataFrame)
    votes: pd.DataFrame = field(default_factory=pd.DataFrame)
    saved_items: pd.DataFrame = field(default_factory=pd.DataFrame)
    logins: pd.DataFrame = field(default_factory=pd.DataFrame)
    owner_name: str = ""
    owner_url: str = ""
    extras: dict = field(default_factory=dict)


def normalize_url(url: str) -> str:
    """Canonicalise a LinkedIn profile URL for joining (lowercase, no trailing slash)."""
    u = (url or "").strip().lower()
    u = u.split("?")[0].rstrip("/")
    return u


def load_export(root: str | Path) -> Export:
    root = Path(root)

    connections = load_connections(root / "Connections.csv") if (root / "Connections.csv").exists() else pd.DataFrame()

    messages = _safe_read(root / "messages.csv")
    if not messages.empty and "DATE" in messages.columns:
        messages["DATE"] = pd.to_datetime(messages["DATE"], errors="coerce", utc=True)

    invitations = _safe_read(root / "Invitations.csv")
    if not invitations.empty and "Sent At" in invitations.columns:
        invitations["Sent At"] = pd.to_datetime(invitations["Sent At"], errors="coerce", utc=True)

    learning = _safe_read(root / "Learning.csv")
    positions = _safe_read(root / "Positions.csv")
    education = _safe_read(root / "Education.csv")
    skills = _safe_read(root / "Skills.csv")
    company_follows = _safe_read(root / "Company Follows.csv")
    events = _safe_read(root / "Events.csv")
    saved_jobs = _safe_read(root / "Jobs" / "Saved Jobs.csv")
    job_prefs = _safe_read(root / "Jobs" / "Job Seeker Preferences.csv")
    # Ad_Targeting has duplicated column names; mangle them so pandas keeps all.
    ad_targeting = _safe_read(root / "Ad_Targeting.csv")
    profile = _safe_read(root / "Profile.csv")

    # Behavioral / engagement files (Complete export only; member-id suffixes globbed).
    search_queries = _safe_read(root / "SearchQueries.csv")
    if not search_queries.empty and "Time" in search_queries.columns:
        search_queries["Time"] = pd.to_datetime(search_queries["Time"], errors="coerce", utc=True)
    ads_clicked = _safe_read(root / "Ads Clicked.csv")
    inferences = _safe_read(root / "Inferences_about_you.csv")
    member_follows = _safe_read_glob(root, "Member_Follows*.csv")
    reactions = _safe_read_glob(root, "Reactions*.csv")
    comments = _safe_read_glob(root, "Comments*.csv")
    votes = _safe_read_glob(root, "Votes*.csv")
    saved_items = _safe_read_glob(root, "Saved_Items*.csv")
    logins = _safe_read(root / "Logins.csv")

    owner_name, owner_url = "", ""
    if not profile.empty:
        row = profile.iloc[0]
        owner_name = f"{row.get('First Name', '')} {row.get('Last Name', '')}".strip()

    return Export(
        root=root,
        connections=connections,
        messages=messages,
        invitations=invitations,
        learning=learning,
        positions=positions,
        education=education,
        skills=skills,
        company_follows=company_follows,
        events=events,
        saved_jobs=saved_jobs,
        job_prefs=job_prefs,
        ad_targeting=ad_targeting,
        profile=profile,
        search_queries=search_queries,
        ads_clicked=ads_clicked,
        inferences=inferences,
        member_follows=member_follows,
        reactions=reactions,
        comments=comments,
        votes=votes,
        saved_items=saved_items,
        logins=logins,
        owner_name=owner_name,
        owner_url=owner_url,
    )


def summary(exp: Export) -> dict:
    """A compact, PII-light inventory of what the export contains."""
    return {
        "owner": exp.owner_name,
        "connections": len(exp.connections),
        "messages": len(exp.messages),
        "conversations": exp.messages["CONVERSATION ID"].nunique() if "CONVERSATION ID" in exp.messages else 0,
        "invitations": len(exp.invitations),
        "learning_items": len(exp.learning),
        "positions": len(exp.positions),
        "skills": len(exp.skills),
        "company_follows": len(exp.company_follows),
        "has_ad_targeting": not exp.ad_targeting.empty,
        "search_queries": len(exp.search_queries),
        "ads_clicked": len(exp.ads_clicked),
        "member_follows": len(exp.member_follows),
        "reactions": len(exp.reactions),
        "comments": len(exp.comments),
        "logins": len(exp.logins),
    }
