# linkedin-sna

Turn your LinkedIn connections export into a proper **IO-psychology Social Network
Analysis**: quantify how wide your network spreads, find where you sit as a broker,
and produce a real map you can explore in Gephi.

## The honest premise

LinkedIn's official export gives you a **node list** (your 1st-degree connections),
never an **edge list** (who among them knows whom). Raw, that's a trivial *star graph*.
This tool **infers** the missing edges from shared affiliations (company → industry →
job function), then runs the SNA stack on the inferred graph. Inferred clusters reflect
*shared employers/industries*, not observed friendships — every report says so up front.

## Get your data

LinkedIn → **Settings → Data Privacy → Get a copy of your data** → select *Connections*
→ download → drop `Connections.csv` into `data/raw/`.

## Run it

```bash
uv sync                      # create the env
uv run linkedin-sna          # runs the full pipeline on data/raw/Connections.csv
# or try the bundled synthetic sample first:
uv run linkedin-sna --input data/raw/Connections.sample.csv
```

Outputs land in `reports/`:
- `network.gexf` — open in [Gephi](https://gephi.org), run ForceAtlas2, color by
  `community`, size by `betweenness` → the showcase map.
- `network_map.html` — interactive pyvis map (no Gephi needed).
- `network_static.png` — a static snapshot.
- `summary.md` — the IO-psych readout, with limitations stated.

## What it measures

| IO-psych construct | SNA measure |
|---|---|
| Network range / "spread" | Blau's index & IQV over industry, function, seniority |
| Homophily | attribute assortativity (genuine signal on seniority) |
| Brokerage / social capital | Burt's constraint & effective size |
| Structural holes spanned | communities you uniquely bridge (Louvain) |
| Brokerage roles | Gould–Fernandez roles (undirected adaptation) |
| Position | degree, betweenness, closeness, eigenvector centrality |
| Reach | **modeled** 2nd/3rd-degree estimate + sensitivity table |

## Enrichment

Seniority and function are parsed from job titles with rules. Industry is mapped from
company names with a rules table, falling back to a local **Ollama** model if you have
one running (`--ollama-model`); otherwise unmatched companies are left `Unknown`.
Nothing is scraped and no request is ever made to LinkedIn.

## Limitations

Edges are inferred, not observed. Reach is modeled, not counted. Geography and school
aren't in the export, so those homophily dimensions are out of scope. It's a single
snapshot, and who you connect with on LinkedIn ≠ who you actually work with.
