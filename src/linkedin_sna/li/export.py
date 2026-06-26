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
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()
    df.columns = [c.strip() for c in df.columns]
    return df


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
    }
