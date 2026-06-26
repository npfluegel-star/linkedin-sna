"""Entity-resolution tests on a synthetic mini-export (URL join, msg tallies, invites)."""

from pathlib import Path

import pandas as pd

from linkedin_sna.li.export import load_export, normalize_url
from linkedin_sna.li.resolve import build_person_table


def _make_export(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    (root / "Profile.csv").write_text(
        "First Name,Last Name\nTest,Owner\n", encoding="utf-8"
    )
    # Connections.csv with the LinkedIn preamble.
    (root / "Connections.csv").write_text(
        "Notes:\n"
        '"preamble line"\n'
        "\n"
        "First Name,Last Name,URL,Email Address,Company,Position,Connected On\n"
        "Aaron,Alpha,https://www.linkedin.com/in/aaron,,Goldman Sachs,Analyst,01 Mar 2025\n"
        "Beth,Beta,https://www.linkedin.com/in/beth,,Claremont McKenna College,Student,02 Apr 2025\n",
        encoding="utf-8",
    )
    # messages.csv: owner⇄Aaron — owner sends 1, receives 2.
    (root / "messages.csv").write_text(
        "CONVERSATION ID,CONVERSATION TITLE,FROM,SENDER PROFILE URL,TO,RECIPIENT PROFILE URLS,DATE,SUBJECT,CONTENT,FOLDER,ATTACHMENTS\n"
        "c1,,Aaron Alpha,https://www.linkedin.com/in/aaron,Test Owner,https://www.linkedin.com/in/owner,2025-05-01 10:00:00 UTC,,Hi there,INBOX,\n"
        "c1,,Test Owner,https://www.linkedin.com/in/owner,Aaron Alpha,https://www.linkedin.com/in/aaron,2025-05-01 12:00:00 UTC,,Reply back,INBOX,\n"
        "c1,,Aaron Alpha,https://www.linkedin.com/in/aaron,Test Owner,https://www.linkedin.com/in/owner,2025-05-02 09:00:00 UTC,,Follow up,INBOX,\n",
        encoding="utf-8",
    )
    # Invitations.csv: one incoming (Aaron→owner), one outgoing (owner→Beth).
    (root / "Invitations.csv").write_text(
        "From,To,Sent At,Message,Direction,inviterProfileUrl,inviteeProfileUrl\n"
        "Aaron Alpha,Test Owner,2025-02-01 00:00:00 UTC,,INCOMING,https://www.linkedin.com/in/aaron,https://www.linkedin.com/in/owner\n"
        "Test Owner,Beth Beta,2025-03-15 00:00:00 UTC,,OUTGOING,https://www.linkedin.com/in/owner,https://www.linkedin.com/in/beth\n",
        encoding="utf-8",
    )


def test_normalize_url():
    assert normalize_url("https://www.linkedin.com/in/Aaron/") == "https://www.linkedin.com/in/aaron"
    assert normalize_url("https://www.linkedin.com/in/x?foo=1") == "https://www.linkedin.com/in/x"


def test_person_table_resolution(tmp_path):
    _make_export(tmp_path / "export")
    exp = load_export(tmp_path / "export")
    assert exp.owner_name == "Test Owner"

    pt = build_person_table(exp)
    by_name = pt.set_index("name")

    # Aaron: owner received 2, sent 1.
    aaron = by_name.loc["Aaron Alpha"]
    assert int(aaron["msgs_received"]) == 2
    assert int(aaron["msgs_sent"]) == 1
    assert int(aaron["msgs_total"]) == 3
    assert aaron["invite_direction"] == "INCOMING"
    # My reply latency to Aaron = 2 hours (10:00 → 12:00).
    assert abs(float(aaron["my_median_reply_hrs"]) - 2.0) < 1e-6

    # Beth: no messages, outgoing invite, CMC enrichment.
    beth = by_name.loc["Beth Beta"]
    assert int(beth["msgs_total"]) == 0
    assert beth["invite_direction"] == "OUTGOING"
    assert beth["industry"] == "Campus / Claremont"


def test_enrichment_attached(tmp_path):
    _make_export(tmp_path / "export")
    exp = load_export(tmp_path / "export")
    pt = build_person_table(exp)
    # Every connection row carries the inferred attributes.
    for col in ("industry", "function", "seniority"):
        assert col in pt.columns
    assert pt[pt["name"] == "Aaron Alpha"].iloc[0]["function"] == "Finance/IB"
