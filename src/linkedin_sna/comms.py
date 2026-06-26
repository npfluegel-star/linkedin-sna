"""Communication analysis from LinkedIn message metadata.

Two pure helpers (unit-testable on synthetic data):

  flag_automated(person) -> DataFrame
      Adds an ``is_automated`` bool column. Detects contacts that sent many
      messages to the owner with near-zero replies and instant (or no) response
      from the owner — a strong signal of recruiter-bots, spam, or automated
      campaigns.

  reciprocity(person) -> DataFrame
      Adds a ``reciprocity_ratio`` column (msgs_sent / msgs_total). 0.5 is
      balanced; lower means the other party drives the conversation volume.

One orchestrating entry-point:

  run(person, exp, reports_dir, ollama_model=None) -> dict
      Writes:
        comms_intensity.csv  — relationship-intensity table (all messaged contacts)
        comms_charts.png     — four-panel chart PNG
        comms_report.md      — markdown narrative
      If *ollama_model* is given, also classifies conversations via local Ollama
      and writes comms_topics.csv. Content classification is NEVER attempted when
      *ollama_model* is None — no network calls are made.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Thresholds for automated-sender detection
# ---------------------------------------------------------------------------
_AUTO_MIN_RECEIVED: int = 20          # must have sent us at least this many messages
_AUTO_MAX_SENT_FRAC: float = 0.05     # our reply fraction must be near zero
_AUTO_REPLY_HRS_FAST: float = 0.5     # my_median_reply_hrs below this = suspicious
_AUTO_MIN_RATIO: float = 40.0         # received / sent ratio above this = suspicious


def flag_automated(person: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of *person* with an ``is_automated`` bool column.

    A contact is flagged as LIKELY AUTOMATED when **all** of the following hold:

    1. ``has_messaged`` is True.
    2. ``msgs_received`` >= ``_AUTO_MIN_RECEIVED`` (they sent us many messages).
    3. Our reply fraction (msgs_sent / msgs_received) < ``_AUTO_MAX_SENT_FRAC``
       (we barely replied).
    4. At least one of:
       - ``my_median_reply_hrs`` < ``_AUTO_REPLY_HRS_FAST`` (near-instant replies), OR
       - received:sent ratio > ``_AUTO_MIN_RATIO`` (enormous imbalance).

    Parameters
    ----------
    person:
        Person table. Expected columns: ``has_messaged``, ``msgs_sent``,
        ``msgs_received``, ``my_median_reply_hrs``. Missing columns are treated
        as zero / NaN.

    Returns
    -------
    A copy of *person* with ``is_automated`` appended.
    """
    p = person.copy()
    idx = p.index

    rcv = _col(p, "msgs_received", 0.0, idx).astype(float)
    sent = _col(p, "msgs_sent", 0.0, idx).astype(float)
    reply_hrs = _col(p, "my_median_reply_hrs", np.nan, idx).astype(float)
    has_msg = _col(p, "has_messaged", False, idx).fillna(False).astype(bool)

    # Guard against division by zero.
    sent_frac = sent / np.where(rcv > 0, rcv, np.inf)
    ratio = rcv / np.where(sent > 0, sent, np.inf)

    instant = reply_hrs < _AUTO_REPLY_HRS_FAST          # NaN → False (correct)
    huge_ratio = ratio > _AUTO_MIN_RATIO

    p["is_automated"] = (
        has_msg
        & (rcv >= _AUTO_MIN_RECEIVED)
        & (sent_frac < _AUTO_MAX_SENT_FRAC)
        & (instant | huge_ratio)
    ).astype(bool)

    return p


def reciprocity(person: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of *person* with a ``reciprocity_ratio`` column.

    ``reciprocity_ratio`` = ``msgs_sent`` / ``msgs_total``.
    - 0.5 means perfectly balanced.
    - < 0.5 means the contact sends more than you.
    - NaN when ``msgs_total`` == 0.

    Parameters
    ----------
    person:
        Person table with at least ``msgs_sent`` and ``msgs_total``.

    Returns
    -------
    A copy of *person* with ``reciprocity_ratio`` appended.
    """
    p = person.copy()
    idx = p.index
    sent = _col(p, "msgs_sent", 0.0, idx).astype(float)
    total = _col(p, "msgs_total", 0.0, idx).astype(float)

    p["reciprocity_ratio"] = np.where(total > 0, sent / total, np.nan)
    return p


# ---------------------------------------------------------------------------
# Content classification (optional — requires ollama_model)
# ---------------------------------------------------------------------------

_TOPIC_PROMPT = (
    "Classify this LinkedIn conversation into ONE topic: "
    "recruiting / intro / scheduling / social / other\n\n"
    "Then rate the overall sentiment: positive / neutral / negative\n\n"
    "Conversation:\n{text}\n\n"
    "Reply with exactly two words: TOPIC SENTIMENT"
)


_TOPICS = ("recruiting", "intro", "scheduling", "social", "other")
_SENTIMENTS = ("positive", "negative", "neutral")


def _classify_one(text: str, ollama_model: str) -> tuple[str, str]:
    """Classify a single conversation blob via local Ollama.

    Returns (topic, sentiment), snapping the model's free-text reply onto the fixed
    taxonomies so stray formatting ("Topic: recruiting", "**sentiment:** positive")
    never leaks into the labels. Falls back to ('unknown', 'unknown') on any error.
    Only ever called when *ollama_model* is truthy.
    """
    try:
        import ollama  # noqa: PLC0415 — lazy import; optional dependency

        prompt = _TOPIC_PROMPT.format(text=text[:2000])
        resp = ollama.generate(
            model=ollama_model, prompt=prompt, options={"temperature": 0}
        )
        out = (resp.get("response") or "").lower()
        topic = next((t for t in _TOPICS if t in out), "other")
        sentiment = next((s for s in _SENTIMENTS if s in out), "neutral")
        return topic, sentiment
    except Exception:  # noqa: BLE001
        return "unknown", "unknown"


def _classify_conversations(exp, ollama_model: str) -> pd.DataFrame:
    """Classify every conversation in *exp.messages* via local Ollama.

    Called ONLY when *ollama_model* is truthy — never from the None-model path.
    """
    m = exp.messages
    if m.empty or "CONVERSATION ID" not in m.columns:
        return pd.DataFrame(columns=["CONVERSATION ID", "topic", "sentiment"])

    rows = []
    for conv_id, grp in m.groupby("CONVERSATION ID"):
        content_col = "CONTENT" if "CONTENT" in grp.columns else grp.columns[0]
        text = " | ".join(
            str(c) for c in grp[content_col].dropna() if str(c).strip()
        )
        topic, sentiment = _classify_one(text, ollama_model)
        rows.append(
            {"CONVERSATION ID": conv_id, "topic": topic, "sentiment": sentiment}
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run(
    person: pd.DataFrame,
    exp,
    reports_dir: Path,
    ollama_model: str | None = None,
) -> dict:
    """Analyse message metadata and write outputs to *reports_dir*.

    Parameters
    ----------
    person:
        Person table (from :func:`linkedin_sna.li.resolve.build_person_table`).
    exp:
        Loaded export (e.g. :class:`linkedin_sna.li.export.Export`). Must expose
        ``exp.owner_name`` and ``exp.messages``.
    reports_dir:
        Directory for all output files (created if necessary).
    ollama_model:
        Local Ollama model name for content classification. When *None* (the
        default) no network calls are made and classification is skipped entirely.

    Returns
    -------
    dict with keys: ``intensity_csv``, ``charts_png``, ``report_md``.
    """
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Work only on contacts that have exchanged at least one message.
    has_msg = _col(person, "has_messaged", False, person.index).fillna(False).astype(bool)
    active = person[has_msg].copy()

    # Compute per-contact metrics.
    active = reciprocity(active)
    active = flag_automated(active)

    # Relationship-intensity table — ordered by total message volume.
    _intensity_cols = [
        "node_id", "name", "Company",
        "msgs_sent", "msgs_received", "msgs_total",
        "my_avg_len", "their_avg_len",
        "i_initiated_frac", "my_median_reply_hrs",
        "reciprocity_ratio", "is_automated",
    ]
    intensity_cols = [c for c in _intensity_cols if c in active.columns]
    intensity = (
        active[intensity_cols]
        .sort_values("msgs_total", ascending=False)
        .reset_index(drop=True)
    )

    csv_path = reports_dir / "comms_intensity.csv"
    intensity.to_csv(csv_path, index=False)

    # Charts.
    charts_path = _write_charts(active, reports_dir / "comms_charts.png")

    # Optional content classification — ONLY when ollama_model is truthy.
    conv_topics: pd.DataFrame | None = None
    if ollama_model:
        conv_topics = _classify_conversations(exp, ollama_model)
        if not conv_topics.empty:
            conv_topics.to_csv(reports_dir / "comms_topics.csv", index=False)

    # Markdown narrative.
    md_path = _write_report(
        active, intensity, conv_topics, reports_dir / "comms_report.md"
    )

    return {
        "intensity_csv": csv_path,
        "charts_png": charts_path,
        "report_md": md_path,
    }


# ---------------------------------------------------------------------------
# Chart rendering
# ---------------------------------------------------------------------------

def _write_charts(active: pd.DataFrame, path: Path) -> Path:
    """Render a four-panel PNG summarising communication patterns."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return path  # skip quietly if matplotlib isn't installed

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # Panel (0,0): Sent vs received scatter — highlight automated contacts.
    ax = axes[0, 0]
    if not active.empty:
        is_auto = _col(active, "is_automated", False, active.index).fillna(False).astype(bool)
        normal = active[~is_auto]
        bots = active[is_auto]
        ax.scatter(
            _col(normal, "msgs_received", 0, normal.index),
            _col(normal, "msgs_sent", 0, normal.index),
            alpha=0.5, s=20, label="normal",
        )
        if not bots.empty:
            ax.scatter(
                _col(bots, "msgs_received", 0, bots.index),
                _col(bots, "msgs_sent", 0, bots.index),
                alpha=0.9, s=50, color="red", label="likely automated",
            )
        ax.legend(fontsize=8)
    ax.set_xlabel("Messages received")
    ax.set_ylabel("Messages sent")
    ax.set_title("Sent vs received")

    # Panel (0,1): Reciprocity ratio histogram.
    ax = axes[0, 1]
    rr = (
        _col(active, "reciprocity_ratio", np.nan, active.index)
        .astype(float)
        .dropna()
    )
    if not rr.empty:
        ax.hist(rr, bins=20, edgecolor="white")
    ax.set_xlabel("Reciprocity ratio (my sent / total)")
    ax.set_title("Reciprocity distribution")

    # Panel (1,0): My reply latency histogram.
    ax = axes[1, 0]
    lat = (
        _col(active, "my_median_reply_hrs", np.nan, active.index)
        .astype(float)
        .dropna()
    )
    if not lat.empty:
        cap = lat.quantile(0.95) if len(lat) > 4 else float(lat.max())
        ax.hist(lat.clip(upper=cap), bins=20, edgecolor="white")
    ax.set_xlabel("My median reply latency (hrs)")
    ax.set_title("Reply latency (clipped at 95th pct)")

    # Panel (1,1): Message-length asymmetry bar (their_avg_len − my_avg_len).
    ax = axes[1, 1]
    if "my_avg_len" in active.columns and "their_avg_len" in active.columns:
        diff = (
            active["their_avg_len"].fillna(0).astype(float)
            - active["my_avg_len"].fillna(0).astype(float)
        )
        top_idx = diff.abs().nlargest(15).index
        sub = diff[top_idx].sort_values()
        colors = ["#e15759" if v > 0 else "#4e79a7" for v in sub]
        labels = (
            active.loc[sub.index, "name"].values
            if "name" in active.columns
            else sub.index.astype(str)
        )
        ax.barh(range(len(sub)), sub.values, color=colors)
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels(labels, fontsize=7)
        ax.axvline(0, color="black", linewidth=0.5)
        ax.set_xlabel("their_avg_len - my_avg_len (chars)")
        ax.set_title("Message-length asymmetry (top 15)")

    fig.suptitle("Communication patterns", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------

def _write_report(
    active: pd.DataFrame,
    intensity: pd.DataFrame,
    conv_topics: pd.DataFrame | None,
    path: Path,
) -> Path:
    """Write a markdown narrative to *path* and return it."""
    L: list[str] = []

    L.append("# Communication analysis\n")
    L.append(
        "> Metadata-only analysis of message patterns. "
        "Message *content* is not read unless an `ollama_model` was supplied.\n"
    )

    n_active = len(active)
    is_auto_col = _col(active, "is_automated", False, active.index).fillna(False).astype(bool)
    n_auto = int(is_auto_col.sum())

    L.append(
        f"\n**Contacts with messages:** {n_active}  "
        f"·  **Likely automated:** {n_auto}\n"
    )

    # Relationship intensity table — top 20.
    L.append("\n## Relationship intensity (top 20 by message volume)\n")
    top = intensity.head(20)
    if not top.empty:
        cols = [
            c for c in [
                "name", "msgs_total", "msgs_sent", "msgs_received",
                "reciprocity_ratio", "my_median_reply_hrs", "is_automated",
            ]
            if c in top.columns
        ]
        L.append("\n| " + " | ".join(cols) + " |")
        L.append("|" + "|".join(["---"] * len(cols)) + "|")
        for _, row in top[cols].iterrows():
            L.append("| " + " | ".join(_fmt(row[c]) for c in cols) + " |")

    # Likely-automated senders section.
    if n_auto > 0:
        L.append("\n## Likely-automated senders\n")
        auto_rows = active[is_auto_col]
        auto_cols = [
            c for c in ["name", "msgs_received", "msgs_sent", "my_median_reply_hrs"]
            if c in auto_rows.columns
        ]
        L.append("\n| " + " | ".join(auto_cols) + " |")
        L.append("|" + "|".join(["---"] * len(auto_cols)) + "|")
        for _, row in auto_rows[auto_cols].iterrows():
            L.append("| " + " | ".join(_fmt(row[c]) for c in auto_cols) + " |")

    # Conversation topics (only when Ollama was used).
    if conv_topics is not None and not conv_topics.empty:
        L.append("\n## Conversation topics (LLM-classified)\n")
        topic_counts = conv_topics["topic"].value_counts()
        L.append("\n| Topic | Count |\n|---|---|")
        for topic, count in topic_counts.items():
            L.append(f"| {topic} | {count} |")

    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _col(df: pd.DataFrame, col: str, default, index) -> pd.Series:
    """Return column *col* from *df*, or a Series filled with *default* if absent."""
    if col in df.columns:
        return df[col]
    return pd.Series(default, index=index, dtype=type(default) if not isinstance(default, float) else float)


def _fmt(v) -> str:
    """Format a scalar value for a markdown table cell."""
    if isinstance(v, float):
        if np.isnan(v):
            return "—"
        return f"{v:.2f}"
    if isinstance(v, (bool, np.bool_)):
        return str(v)
    return str(v)
