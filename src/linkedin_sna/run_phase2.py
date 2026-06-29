"""Phase-2 pipeline: full export → person table → all modules → synthesis.

Run with:
    uv run python -m linkedin_sna.run_phase2 --export data/raw/export
    uv run python -m linkedin_sna.run_phase2 --export data/raw/export --ollama-model llama3.1:8b

Every artefact lands in ``reports/phase2/`` (gitignored — it's derived from your real
personal data). Only code and the synthetic CMC deliverables are ever committed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from . import behavior, comms, dashboard, econ, maps, mirror, sector, trajectory, warmintro
from .li.export import load_export, summary
from .li.resolve import build_person_table

REPO_ROOT = Path(__file__).resolve().parents[2]


def run(export_dir: Path, reports_dir: Path, ollama_model: str | None) -> dict:
    reports_dir.mkdir(parents=True, exist_ok=True)
    exp = load_export(export_dir)
    person = build_person_table(exp)

    results: dict[str, dict] = {}
    results["maps"] = maps.run(person, exp, reports_dir)
    results["econ"] = econ.run(person, exp, reports_dir)
    results["comms"] = comms.run(person, exp, reports_dir, ollama_model=ollama_model)
    results["mirror"] = mirror.run(person, exp, reports_dir)
    results["behavior"] = behavior.run(exp, reports_dir)
    # Warm-intro engine: targets from your follows + an optional curated targets.txt.
    targets_file = REPO_ROOT / "data/raw/targets.txt"
    extra = None
    if targets_file.exists():
        extra = [ln.strip() for ln in targets_file.read_text().splitlines()
                 if ln.strip() and not ln.strip().startswith("#")]
    results["warmintro"] = warmintro.run(person, exp, reports_dir, extra_targets=extra)
    results["trajectory"] = trajectory.run(person, exp, reports_dir)
    results["sector_tech"] = sector.run(person, exp, reports_dir, sector="tech")
    # Interactive dashboard last — it folds in the other modules' results + charts.
    results["dashboard"] = dashboard.run(person, exp, reports_dir, results)

    _write_synthesis(reports_dir / "findings.md", summary(exp), person, results)
    _write_index(reports_dir)
    return {"summary": summary(exp), "reports": reports_dir, "modules": list(results)}


def _write_index(reports_dir: Path) -> None:
    """A plain catalog of every report (mirrors the dashboard's front-door links)."""
    L = ["# Your LinkedIn analysis — index\n",
         "Open **`dashboard.html`** for the interactive front door, or jump straight to a report:\n"]
    for fn, label, desc in dashboard.REPORTS:
        mark = "" if (reports_dir / fn).exists() else "  _(not generated)_"
        L.append(f"- **[{label}]({fn})** — {desc}{mark}")
    L.append("\nCharts (PNG): " + ", ".join(
        f"`{fn}`" for fn in ("trajectory_charts.png", "behavior_charts.png", "comms_charts.png",
                             "network_static.png") if (reports_dir / fn).exists()))
    L.append("\n*All files here are derived from your real export and stay local (gitignored).*")
    (reports_dir / "INDEX.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def _write_synthesis(path: Path, inv: dict, person, results: dict) -> None:
    """A short narrative tying the modules together (lives in gitignored reports/)."""
    import pandas as pd  # local import keeps module import light

    conn = person[person["is_connection"]] if "is_connection" in person else person
    L: list[str] = []
    L.append("# Your LinkedIn, decoded\n")
    L.append("> Edges are *inferred* from shared affiliations (not observed ties); message "
             "tie-strength and direction ARE observed; reach is modeled; the algorithmic "
             "mirror is LinkedIn's guess, not truth. Read accordingly.\n")
    L.append(f"\n**Owner:** {inv.get('owner','')}  ·  **Connections:** {inv.get('connections',0)}  ·  "
             f"**Messages:** {inv.get('messages',0)}  ·  **Invitations:** {inv.get('invitations',0)}\n")
    L.append("\n👉 **Start here:** open `dashboard.html` in a browser — the interactive "
             "network web + stats + charts in one place.\n")

    wi = results.get("warmintro", {}) if results else {}
    if wi:
        L.append(f"\n## ⭐ Most useful: warm intros (all real data)\n")
        L.append(f"- Of {wi.get('n_targets',0)} target firms, you have a warm path into "
                 f"**{wi.get('n_warm',0)}** and a gap at **{wi.get('n_gaps',0)}**. "
                 f"Who to ask + where the holes are: `warm_intro_report.md` / `warm_paths.csv`.")

    m = results.get("maps", {})
    ego = m.get("ego_constraint", {})
    L.append("\n## 1. Where you sit (structure)\n")
    L.append(f"- Inferred graph: {m.get('n_nodes','?')} nodes, {m.get('n_edges','?')} edges, "
             f"modularity {m.get('modularity','?')}.")
    L.append(f"- Your Burt constraint = **{ego.get('constraint')}** (effective size "
             f"{ego.get('effective_size')}) — low constraint means you bridge many "
             f"otherwise-disconnected worlds.")
    big = {k: v for k, v in (m.get("community_labels") or {}).items()}
    L.append(f"- Detail in `brokerage_readout.md` and the maps (`network.gexf` → Gephi).")

    L.append("\n## 2. What drives your network (econometrics)\n")
    e = results.get("econ", {})
    _ho, _hp = e.get("homophily_observed"), e.get("homophily_pvalue")
    _ho = round(_ho, 3) if isinstance(_ho, (int, float)) else _ho
    _hp = round(_hp, 4) if isinstance(_hp, (int, float)) else _hp
    L.append(f"- Seniority homophily (non-circular): assortativity **{_ho}**, "
             f"permutation p = {_hp}.")
    L.append(f"- Engagement model: who you actually message — see `econ_report.md` "
             f"(odds ratios) and the temporal/invitation charts.")

    L.append("\n## 3. How you communicate\n")
    c = results.get("comms", {})
    L.append(f"- Reciprocity, response latency, initiation and likely-automated senders "
             f"in `comms_report.md` / `comms_intensity.csv`.")

    L.append("\n## 4. What the machine thinks of you\n")
    L.append("- LinkedIn's ad-targeting profile + your interest-vs-network gaps in "
             "`mirror_report.md`.")

    L.append("\n## 5. What you're hunting for (behavior & intent)\n")
    L.append(f"- Search intent, engagement footprint, LinkedIn's explicit inferences, and "
             f"login behavior in `behavior_report.md` "
             f"({inv.get('search_queries',0)} searches, {inv.get('member_follows',0)} follows).")

    tj = results.get("trajectory", {}) if results else {}
    if tj:
        L.append("\n## 6. Where your network leads (after grad)\n")
        L.append(f"- Destination map, your cohort feeders, gravity-vs-aspiration, and the "
                 f"career ladder + role models in `trajectory_report.md` "
                 f"({tj.get('incoming_count', 0)} 'Incoming' future roles parsed).")

    L.append("\n## 7. Scaling to CMC\n")
    L.append("- See `docs/cmc_scaleup_memo.md` and `docs/cmc_deck.md` (synthetic cohort demo).\n")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description="LinkedIn SNA — Phase 2 (full export)")
    p.add_argument("--export", type=Path, default=REPO_ROOT / "data/raw/export",
                   help="Path to the unzipped LinkedIn export directory")
    p.add_argument("--reports", type=Path, default=REPO_ROOT / "reports/phase2")
    p.add_argument("--ollama-model", default=None,
                   help="Local Ollama model for message content analysis (e.g. llama3.1:8b)")
    args = p.parse_args(argv)

    if not args.export.exists():
        raise SystemExit(f"Export dir not found: {args.export}")
    out = run(args.export, args.reports, args.ollama_model)
    print(f"Phase 2 complete for {out['summary'].get('owner','')}.")
    print(f"Reports in {args.reports}/ — start with findings.md")
    return out


if __name__ == "__main__":
    main()
