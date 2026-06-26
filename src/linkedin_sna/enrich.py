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
    ("Founder/Owner", ["founder", "co-founder", "cofounder", "owner", "proprietor"]),
    ("C-Level", ["chief", "ceo", "cto", "cfo", "coo", "cmo", "cio", "cpo", "cro", "president"]),
    ("VP", ["vp", "vice president", "svp", "evp"]),
    ("Director", ["director", "head of", "principal", "partner"]),
    ("Manager", ["manager", "lead ", " lead", "supervisor", "team lead"]),
    ("Senior", ["senior", "sr.", "sr ", "staff"]),
    ("Entry-level", ["intern", "junior", "jr.", "associate", "assistant", "analyst", "coordinator"]),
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
    ("Engineering", ["engineer", "developer", "swe", "devops", "sre", "architect", "programmer"]),
    ("Data/ML", ["data scien", "machine learning", " ml ", "data engineer", "analytics", "researcher", "research scientist"]),
    ("Product", ["product manager", "product owner", " pm ", "product lead", "head of product"]),
    ("Design", ["designer", "ux", "ui", "creative", "brand"]),
    ("Sales", ["sales", "account executive", "business development", "bd ", "account manager"]),
    ("Marketing", ["marketing", "growth", "demand gen", "content", "communications", "pr "]),
    ("Finance", ["finance", "accountant", "controller", "investor", "venture", "private equity", "banker"]),
    ("Operations", ["operations", " ops", "logistics", "supply chain", "program manager"]),
    ("People/HR", ["recruit", "talent", "human resources", " hr ", "people ops", "people operations"]),
    ("Legal", ["legal", "counsel", "attorney", "lawyer", "compliance"]),
    ("Executive", ["ceo", "cto", "cfo", "coo", "founder", "president", "chief"]),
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
INDUSTRY_RULES: dict[str, str] = {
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


def _ollama_industry(company: str, model: str) -> str:
    """Classify a company into an industry with a local Ollama model. Best-effort."""
    import ollama  # imported lazily so the dependency stays optional

    taxonomy = sorted(set(INDUSTRY_RULES.values()) | {"Other"})
    prompt = (
        "Classify the following company into exactly one of these industries:\n"
        + ", ".join(taxonomy)
        + f'\n\nCompany: "{company}"\n'
        "Reply with only the industry name, nothing else."
    )
    resp = ollama.generate(model=model, prompt=prompt)
    answer = resp.get("response", "").strip()
    # Snap the free-text answer back onto the taxonomy.
    for industry in taxonomy:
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
