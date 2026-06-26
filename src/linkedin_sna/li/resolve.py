"""Entity resolution: join messages + invitations onto connections → one person table.

The owner ("you") appears in every 1:1 message; the *other* party is the correspondent.
We match correspondents to connections by normalized profile URL (falling back to name),
then attach observed interaction signals (message counts, direction, recency, response
latency) and the inferred attributes from :mod:`linkedin_sna.enrich`.

The resulting table is the single input every Phase-2 analysis module consumes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..enrich import enrich as enrich_attrs
from .export import Export, normalize_url


def _person_key(url: str, name: str) -> str:
    u = normalize_url(url)
    return u if u else f"name::{name.strip().lower()}"


def _message_directionality(exp: Export) -> pd.DataFrame:
    """Per-correspondent message aggregates: sent/received, recency, reply latency."""
    m = exp.messages
    if m.empty:
        return pd.DataFrame()

    owner = exp.owner_name.strip().lower()
    rows = []
    for _, r in m.iterrows():
        frm = str(r.get("FROM", "")).strip()
        outgoing = frm.lower() == owner
        if outgoing:
            corr_name = str(r.get("TO", "")).strip()
            corr_url = str(r.get("RECIPIENT PROFILE URLS", "")).strip()
        else:
            corr_name = frm
            corr_url = str(r.get("SENDER PROFILE URL", "")).strip()
        # Skip group rows (multiple recipient URLs) — out of scope for 1:1 ties.
        if len(corr_url.split()) > 1:
            continue
        rows.append({
            "conv": r.get("CONVERSATION ID", ""),
            "key": _person_key(corr_url, corr_name),
            "name": corr_name,
            "url": corr_url,
            "date": r.get("DATE", pd.NaT),
            "outgoing": outgoing,
            "len": len(str(r.get("CONTENT", "") or "")),
        })
    md = pd.DataFrame(rows)
    if md.empty:
        return md

    # Per-correspondent counts + recency + my message-length.
    agg = md.groupby("key").agg(
        corr_name=("name", lambda s: s.dropna().replace("", np.nan).dropna().iloc[0] if s.replace("", np.nan).notna().any() else ""),
        corr_url=("url", lambda s: s.replace("", np.nan).dropna().iloc[0] if s.replace("", np.nan).notna().any() else ""),
        msgs_sent=("outgoing", "sum"),
        msgs_total=("outgoing", "size"),
        first_msg=("date", "min"),
        last_msg=("date", "max"),
        my_avg_len=("len", lambda s: s[md.loc[s.index, "outgoing"]].mean()),
        their_avg_len=("len", lambda s: s[~md.loc[s.index, "outgoing"]].mean()),
    ).reset_index()
    agg["msgs_received"] = agg["msgs_total"] - agg["msgs_sent"]

    # Who started each conversation, and my median reply latency (their msg → my next msg).
    starters, my_latencies = {}, {}
    for (key, conv), g in md.sort_values("date").groupby(["key", "conv"]):
        g = g.dropna(subset=["date"]).sort_values("date")
        if g.empty:
            continue
        starters.setdefault(key, []).append(bool(g.iloc[0]["outgoing"]))
        prev = None
        for _, row in g.iterrows():
            if prev is not None and (not prev["outgoing"]) and row["outgoing"]:
                my_latencies.setdefault(key, []).append((row["date"] - prev["date"]).total_seconds() / 3600.0)
            prev = row
    agg["i_initiated_frac"] = agg["key"].map(lambda k: float(np.mean(starters.get(k, [np.nan]))))
    agg["my_median_reply_hrs"] = agg["key"].map(
        lambda k: float(np.median(my_latencies[k])) if my_latencies.get(k) else np.nan
    )
    return agg


def _invitation_direction(exp: Export) -> pd.DataFrame:
    inv = exp.invitations
    if inv.empty:
        return pd.DataFrame()
    owner = exp.owner_name.strip().lower()
    rows = []
    for _, r in inv.iterrows():
        direction = str(r.get("Direction", "")).strip().upper()
        if direction == "OUTGOING":
            corr_url, corr_name = r.get("inviteeProfileUrl", ""), r.get("To", "")
        else:
            corr_url, corr_name = r.get("inviterProfileUrl", ""), r.get("From", "")
        rows.append({"key": _person_key(str(corr_url), str(corr_name)),
                     "invite_direction": direction,
                     "invite_at": r.get("Sent At", pd.NaT)})
    return pd.DataFrame(rows).drop_duplicates("key")


def build_person_table(exp: Export) -> pd.DataFrame:
    """Unified person table: connections enriched + observed interaction signals."""
    conn = exp.connections.copy()
    if conn.empty:
        return pd.DataFrame()

    conn = enrich_attrs(conn)
    conn["key"] = [
        _person_key(str(u), str(n))
        for u, n in zip(conn.get("URL", ""), conn.get("name", ""))
    ]
    conn["is_connection"] = True

    md = _message_directionality(exp)
    inv = _invitation_direction(exp)

    person = conn
    if not md.empty:
        person = person.merge(
            md.drop(columns=["corr_name", "corr_url"]), on="key", how="left"
        )
    if not inv.empty:
        person = person.merge(inv, on="key", how="left")

    # Correspondents we messaged/invited who aren't in the connections file (rare).
    known = set(person["key"])
    extra_frames = []
    for src in (md, inv):
        if not src.empty:
            extra = src[~src["key"].isin(known)].copy()
            if not extra.empty:
                extra_frames.append(extra)
    if extra_frames:
        extra = pd.concat(extra_frames, ignore_index=True)
        extra["is_connection"] = False
        extra["name"] = extra.get("corr_name", extra.get("name", ""))
        person = pd.concat([person, extra], ignore_index=True)

    # Every person needs a stable, non-null string node_id (the extras added above
    # arrive without one). Connections keep their c<N> id; message/invite-only contacts
    # get an x<N> id.
    if "node_id" not in person.columns:
        person["node_id"] = pd.NA
    missing = person["node_id"].isna() | (person["node_id"].astype(str).str.strip() == "")
    person.loc[missing, "node_id"] = [f"x{i}" for i in range(int(missing.sum()))]
    person["node_id"] = person["node_id"].astype(str)
    person["is_connection"] = person.get("is_connection", False).fillna(False).astype(bool)

    # Tidy numeric columns.
    for col in ["msgs_sent", "msgs_received", "msgs_total"]:
        if col in person:
            person[col] = person[col].fillna(0).astype(int)
    person["has_messaged"] = person.get("msgs_total", 0) > 0
    return person
