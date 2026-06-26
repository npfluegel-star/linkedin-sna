"""Derive attributes from each connection locally — no scraping, no LinkedIn calls.

- ``seniority`` and ``function`` are parsed from the job *title* with keyword rules.
- ``industry`` is mapped from the *company* name with a small rules table, falling back
  to a local Ollama model if one is available, else ``Unknown``.

Everything is deterministic given the same inputs (the Ollama fallback aside), and
results are cached so a re-run is cheap.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

# --- Seniority ladder (checked high → low; first match wins) -----------------------

SENIORITY_RULES: list[tuple[str, list[str]]] = [
    ("Student/Intern", ["student", "intern", "incoming", "summer analyst", "fellow",
                        "candidate", "mba ", "undergraduate", "freshman", "sophomore",
                        "junior analyst", "trainee", "apprentice"]),
    ("Founder/Owner", ["founder", "co-founder", "cofounder", "owner", "proprietor"]),
    ("C-Level", ["chief", "ceo", "cto", "cfo", "coo", "cmo", "cio", "cpo", "cro", "president",
                 "managing director", "managing partner", "general partner"]),
    ("VP", ["vp", "vice president", "svp", "evp", "principal"]),
    ("Director", ["director", "head of", "partner", "lead "]),
    ("Manager", ["manager", "supervisor", "team lead", "engagement manager"]),
    ("Senior", ["senior", "sr.", "sr ", "staff", "vice president"]),
    ("Entry-level", ["junior", "jr.", "associate", "assistant", "analyst", "coordinator",
                     "consultant", "specialist"]),
]


def classify_seniority(title: str) -> str:
    t = f" {title.lower()} "
    for level, keys in SENIORITY_RULES:
        for k in keys:
            if k in t:
                return level
    # A non-empty title that matched nothing is treated as an individual contributor.
    return "IC" if title.strip() else "Unknown"


# --- Job function -----------------------------------------------------------------

FUNCTION_RULES: list[tuple[str, list[str]]] = [
    ("Finance/IB", ["investment bank", "ib ", " ib", "banking", "analyst", "trader", "trading",
                    "equity research", "private equity", "venture", "hedge fund", "portfolio",
                    "investor", "investment", "banker", "wealth", "asset management", "capital markets",
                    "m&a", "buy-side", "sell-side", "quant"]),
    ("Consulting", ["consultant", "consulting", "advisory", "strategy&", "engagement manager"]),
    ("Engineering", ["engineer", "developer", "swe", "devops", "sre", "architect", "programmer"]),
    ("Data/ML", ["data scien", "machine learning", " ml ", "data engineer", "data analyst",
                 "analytics", "research scientist"]),
    ("Research/Academic", ["research assistant", "research intern", "researcher", "teaching assistant",
                           "professor", "lecturer", "fellow", "postdoc", "lab "]),
    ("Product", ["product manager", "product owner", " pm ", "product lead", "head of product"]),
    ("Design", ["designer", "ux", "ui", "creative", "brand"]),
    ("Sales", ["sales", "account executive", "business development", "bd ", "account manager"]),
    ("Marketing", ["marketing", "growth", "demand gen", "content", "communications"]),
    ("Accounting", ["accountant", "accounting", "audit", "tax", "controller", "cpa"]),
    ("Operations", ["operations", " ops", "logistics", "supply chain", "program manager"]),
    ("People/HR", ["recruit", "talent", "human resources", " hr ", "people ops", "people operations"]),
    ("Legal/Policy", ["legal", "counsel", "attorney", "lawyer", "compliance", "policy", "government",
                      "congress", "representative", "senate"]),
    ("Executive", ["ceo", "cto", "cfo", "coo", "founder", "co-founder", "president", "chief"]),
    ("Student/General", ["student", "intern", "member", "volunteer", "ambassador"]),
]


def classify_function(title: str) -> str:
    t = f" {title.lower()} "
    for func, keys in FUNCTION_RULES:
        for k in keys:
            if k in t:
                return func
    return "Other" if title.strip() else "Unknown"


# --- Industry from company name ---------------------------------------------------

# A deliberately small, transparent rules table. Keys are matched as case-insensitive
# substrings of the company name. Extend freely for your own network.
# CMC / Claremont Consortium terms — this network's gravitational center. Matched first.
CMC_TERMS = [
    "claremont", "cmc", "mudd", "scripps", "pitzer", "pomona", "lowe institute",
    "keck", "kravis", "roberts environmental", "financial economics institute",
    "student investment fund", "cms athletics", "claremont-mudd-scripps", "5c", "5-c",
    "mgrublian", "gould center", "athenaeum", "stats lab", "marian miner cook",
    "rose institute", "salvatori", "berger institute",
]


def is_cmc_affiliated(company: str) -> bool:
    c = (company or "").lower()
    return any(t in c for t in CMC_TERMS)


INDUSTRY_RULES: dict[str, str] = {
    # Campus / Claremont (the CMC core) — keep these ahead of generic education.
    "claremont": "Campus / Claremont", "cmc": "Campus / Claremont", "mudd": "Campus / Claremont",
    "scripps": "Campus / Claremont", "pitzer": "Campus / Claremont", "pomona": "Campus / Claremont",
    "lowe institute": "Campus / Claremont", "keck": "Campus / Claremont", "kravis": "Campus / Claremont",
    "roberts environmental": "Campus / Claremont", "financial economics institute": "Campus / Claremont",
    "student investment fund": "Campus / Claremont", "women in business": "Campus / Claremont",
    "mgrublian": "Campus / Claremont", "gould center": "Campus / Claremont",
    "athenaeum": "Campus / Claremont", "stats lab": "Campus / Claremont",
    "rose institute": "Campus / Claremont", "berger institute": "Campus / Claremont",
    # A few shared non-campus unknowns worth pinning.
    "piper sandler": "Finance", "house of representatives": "Government / Nonprofit",
    "samba tv": "Media / Entertainment", "human rights": "Government / Nonprofit",
    # Finance / IB / PE (heavy in this network).
    "citi": "Finance", "j.p. morgan": "Finance", "jpmorgan": "Finance", "jp morgan": "Finance",
    "pjt": "Finance", "kkr": "Finance", "cowen": "Finance", "jefferies": "Finance",
    "evercore": "Finance", "lazard": "Finance", "moelis": "Finance", "blackstone": "Finance",
    "carlyle": "Finance", "apollo": "Finance", "morgan stanley": "Finance", "barclays": "Finance",
    "ubs": "Finance", "credit suisse": "Finance", "wells fargo": "Finance", "houlihan": "Finance",
    "analysis group": "Consulting", "aprio": "Consulting", "monitor": "Consulting",
    "google": "Tech / Software", "alphabet": "Tech / Software", "meta": "Tech / Software",
    "facebook": "Tech / Software", "amazon": "Tech / Software", "microsoft": "Tech / Software",
    "apple": "Tech / Software", "netflix": "Tech / Software", "openai": "Tech / Software",
    "anthropic": "Tech / Software", "nvidia": "Tech / Software", "salesforce": "Tech / Software",
    "oracle": "Tech / Software", "adobe": "Tech / Software", "uber": "Tech / Software",
    "airbnb": "Tech / Software", "stripe": "Tech / Software", "databricks": "Tech / Software",
    "goldman": "Finance", "morgan": "Finance", "jpmorgan": "Finance", "blackrock": "Finance",
    "citadel": "Finance", "sequoia": "Venture / PE", "andreessen": "Venture / PE",
    "a16z": "Venture / PE", "accel": "Venture / PE", "ventures": "Venture / PE",
    "capital": "Venture / PE", "mckinsey": "Consulting", "bcg": "Consulting",
    "bain": "Consulting", "deloitte": "Consulting", "accenture": "Consulting",
    "pfizer": "Healthcare / Biotech", "moderna": "Healthcare / Biotech",
    "genentech": "Healthcare / Biotech", "health": "Healthcare / Biotech",
    "hospital": "Healthcare / Biotech", "university": "Education",
    "college": "Education", "school": "Education", "nasa": "Government / Nonprofit",
    "gov": "Government / Nonprofit", "foundation": "Government / Nonprofit",
    "nike": "Consumer / Retail", "starbucks": "Consumer / Retail",
    "walmart": "Consumer / Retail", "tesla": "Manufacturing / Industrial",
    "boeing": "Manufacturing / Industrial", "ford": "Manufacturing / Industrial",
}


def classify_industry_rules(company: str) -> str | None:
    c = company.lower()
    for key, industry in INDUSTRY_RULES.items():
        if key in c:
            return industry
    return None


# Fixed taxonomy for the LLM fallback — broad enough for a varied early-career network.
INDUSTRY_TAXONOMY = [
    "Campus / Claremont", "Finance", "Venture / PE", "Consulting", "Tech / Software",
    "Healthcare / Biotech", "Media / Entertainment", "Real Estate", "Legal Services",
    "Government / Nonprofit", "Education", "Consumer / Retail", "Energy / Utilities",
    "Manufacturing / Industrial", "Other",
]


def _ollama_industry(company: str, model: str) -> str:
    """Classify a company into an industry with a local Ollama model. Best-effort."""
    import ollama  # imported lazily so the dependency stays optional

    prompt = (
        "You classify a company into exactly one industry from this fixed list:\n"
        + ", ".join(INDUSTRY_TAXONOMY)
        + f'\n\nCompany: "{company}"\n'
        "Answer with ONLY the exact industry name from the list, nothing else."
    )
    resp = ollama.generate(model=model, prompt=prompt, options={"temperature": 0})
    answer = resp.get("response", "").strip()
    # Snap the free-text answer back onto the taxonomy (longest match first).
    for industry in sorted(INDUSTRY_TAXONOMY, key=len, reverse=True):
        if industry.lower() in answer.lower():
            return industry
    return "Other"


def enrich(
    df: pd.DataFrame,
    ollama_model: str | None = None,
    cache_path: str | Path | None = None,
) -> pd.DataFrame:
    """Add ``seniority``, ``function`` and ``industry`` columns.

    Parameters
    ----------
    df:
        Output of :func:`linkedin_sna.load.load_connections`.
    ollama_model:
        If set (e.g. ``"llama3.2"``), companies unmatched by the rules table are sent
        to that local Ollama model. If unset, unmatched companies become ``Unknown``.
    cache_path:
        Optional parquet path. If it exists, the cached industry map is reused; after
        enriching, the company→industry map is written back.
    """
    df = df.copy()
    df["seniority"] = df["Position"].map(classify_seniority)
    df["function"] = df["Position"].map(classify_function)

    cache: dict[str, str] = {}
    if cache_path is not None and Path(cache_path).exists():
        cached = pd.read_parquet(cache_path)
        cache = dict(zip(cached["company"], cached["industry"]))

    def resolve_industry(company: str) -> str:
        if not company:
            return "Unknown"
        if company in cache:
            return cache[company]
        industry = classify_industry_rules(company)
        if industry is None and ollama_model:
            try:
                industry = _ollama_industry(company, ollama_model)
            except Exception:
                industry = None
        industry = industry or "Unknown"
        cache[company] = industry
        return industry

    df["industry"] = df["Company"].map(resolve_industry)

    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {"company": list(cache.keys()), "industry": list(cache.values())}
        ).to_parquet(cache_path, index=False)

    return df
