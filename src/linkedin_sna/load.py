"""Parse a LinkedIn ``Connections.csv`` export into a clean DataFrame.

The export has two quirks this module handles:

1. A 2–3 line *"Notes:"* preamble sits **above** the real header row. We locate the
   header by finding the first line that starts with ``First Name``.
2. ``Connected On`` is formatted like ``"21 Mar 2023"``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

EXPECTED_COLUMNS = [
    "First Name",
    "Last Name",
    "URL",
    "Email Address",
    "Company",
    "Position",
    "Connected On",
]


def _find_header_row(path: Path) -> int:
    """Return the 0-based index of the real header row (the ``First Name`` line)."""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh):
            if line.lstrip().lstrip('"').startswith("First Name"):
                return i
    # No preamble found — assume the file starts at the header.
    return 0


def load_connections(path: str | Path, today: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """Load and clean a LinkedIn connections export.

    Parameters
    ----------
    path:
        Path to ``Connections.csv``.
    today:
        Reference date for the tenure-on-platform proxy. Defaults to the current date;
        pass a fixed value for reproducible tests.

    Returns
    -------
    DataFrame with the original columns plus ``name``, ``node_id``, ``connected_on``
    (datetime) and ``tenure_days`` (int, days since the connection was made).
    """
    path = Path(path)
    skip = _find_header_row(path)
    df = pd.read_csv(path, skiprows=skip, dtype=str, keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]

    # Normalise whitespace in every string cell.
    for col in df.columns:
        df[col] = df[col].fillna("").astype(str).str.strip()

    # Drop rows that carry no affiliation signal at all.
    company = df["Company"] if "Company" in df.columns else ""
    position = df["Position"] if "Position" in df.columns else ""
    mask = (company != "") | (position != "")
    df = df[mask].copy()

    # Parse the connection date; "%d %b %Y" matches "21 Mar 2023".
    df["connected_on"] = pd.to_datetime(
        df["Connected On"], format="%d %b %Y", errors="coerce"
    )
    ref = pd.Timestamp(today) if today is not None else pd.Timestamp.today().normalize()
    df["tenure_days"] = (ref - df["connected_on"]).dt.days

    # Stable identifiers.
    df["name"] = (df["First Name"] + " " + df["Last Name"]).str.strip()
    df = df.reset_index(drop=True)
    df["node_id"] = [f"c{i}" for i in range(len(df))]

    return df
