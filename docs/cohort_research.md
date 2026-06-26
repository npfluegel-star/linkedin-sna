# Reconstructing a Real Professional Network from Consented LinkedIn Exports

*A research design / senior-thesis prospectus for the multi-person merge engine
(`src/linkedin_sna/merge.py`).*

## The problem this solves

Social Network Analysis needs **edges** — who is tied to whom. But individual data is
ego-centric: a single LinkedIn export lists your first-degree connections and **none of
the ties between them**. Researchers either (a) infer edges from shared attributes (cheap,
but the edges aren't real — see this repo's single-person modules), (b) scrape (against
ToS, ethically fraught), or (c) run expensive sociometric surveys.

This project proposes a fourth path: **federated reconstruction from consented exports.**
Each participant contributes their own first-degree list. Where lists overlap, real edges
become observable — no inference, no scraping.

## What becomes observable (and why it's real)

With a set of participants P, each contributing their connection list L(p):

1. **Confirmed cohort ties.** If participant *b* ∈ L(*a*), then *a*–*b* is a real LinkedIn
   connection. Across P this reconstructs the **true participant subgraph** — actual
   who-knows-whom within the cohort.
2. **Shared connections (real bridges).** A non-participant *c* in both L(*a*) and L(*b*)
   is a confirmed connection of both — a real two-path *a*–*c*–*b*. The most-shared alters
   are the people the cohort collectively relies on (brokers, connectors, "hubs").
3. **Partial second degree.** Each participant's alters are, for every *other* participant,
   reachable second-degree contacts — observable introduction paths.

Edges (1) and (2) are **observed**, not modeled. That is the entire value proposition.

## Method: entity resolution

The join key is the **LinkedIn profile URL** (`linkedin.com/in/<slug>`), present in every
export and stable across name spellings, nicknames, and job changes. Matching on URL is
effectively exact. A name+company fallback handles the rare URL-less row but is flagged as
lower-confidence and reported separately, never silently mixed in.

The engine assigns each unique person a canonical id, records **provenance** on every edge
(which export(s) it came from), and reports the resolution breakdown (matched-by-URL vs
matched-by-name). See `merge.canon_key`, `merge.build_cohort_graph`.

## Research questions (IO / org-psych + econometric)

Once the real graph exists, the questions that were impossible on one person's data open up:

- **Social capital & equity.** How is brokerage (betweenness, Burt's constraint) distributed
  across the cohort? Who is *structurally isolated* — a belonging / retention risk? (Gini of
  centrality as an inequality measure.)
- **Homophily.** Do ties cluster by major, class year, club, athletic team, identity group?
  (Requires a light attribute survey alongside consent.)
- **Brokerage roles.** Who bridges otherwise-disconnected campus communities (Gould–Fernandez)?
- **Network effects on outcomes.** Does network *range* / diversity predict internship and
  full-time placement, controlling for GPA/major? (Dyadic and node-level regressions; be
  rigorous about endogeneity — network position is not randomly assigned.)
- **Formation dynamics.** Using connection dates, when and how do ties form across a class's
  four years? Do recruiting cycles drive bursts (visible even in one person's data here)?

## Consent, privacy, ethics (do this first — it's a human-subjects project)

- **Opt-in only**, with informed consent describing exactly what is collected (the
  connection list: names, companies, titles, profile URLs) and what is *not* (messages,
  searches, ad data — all excluded from the cohort engine).
- **IRB review.** This is human-subjects research; route through CMC's IRB before collecting.
- **Non-participants appear as nodes.** A participant's contacts who never consented still
  show up. Mitigate: report only aggregates and de-identified structure publicly; never
  publish individual non-participant identities; consider hashing alter URLs for analysis.
- **Local-first.** Merge runs on one machine; no upload. Store raw exports encrypted; delete
  after deriving the de-identified graph.
- **Right to withdraw.** Removing a participant's folder and re-running fully removes them.

## Roadmap — you do NOT need 100 people

- **n = 2–5 (this summer).** Proof of concept. Even a handful yields real confirmed ties and
  shared-connection bridges — enough to validate the pipeline and the consent flow. The
  synthetic demo (`merge.make_demo_cohort`) already shows the mechanics end-to-end.
- **n = 20–40 (a club / a class section).** Real structural findings: brokers, isolates,
  community structure. Publishable as a methods + descriptive study.
- **n = 100+ (a full class / the Athenaeum network).** The equity, homophily, and
  placement-outcome questions become statistically serious — thesis territory.

## Running it

```bash
# prove the mechanics on synthetic data:
uv run python -m linkedin_sna.merge --demo --cohort data/raw/cohort --out reports/cohort

# real cohort: one folder per participant (their export), profile URLs in participants.json:
#   data/raw/cohort/<id>/Connections.csv   +   data/raw/cohort/participants.json
uv run python -m linkedin_sna.merge --cohort data/raw/cohort --out reports/cohort
# → cohort_report.md, cohort.gexf (Gephi), cohort_web.html (real-edge interactive map)
```

Real participant data goes under `data/raw/` (gitignored). Only code, this doc, and the
synthetic demo are ever committed.
