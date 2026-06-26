"""CMC Scale-Up Simulation — M5 deliverable.

ALL DATA IN THIS MODULE IS SIMULATED / SYNTHETIC.
No real student records, LinkedIn exports, or personal data are read or stored here.
Results are illustrative only and should be labelled as such in any output.

Big idea: if CMC collected CONSENTED LinkedIn data exports across many students and
alumni, the resulting multi-ego graph would make alter-alter edges directly observable —
enabling institution-level IO-psych and econometric analyses impossible from a single
ego network.  This module *simulates* such a cohort to demonstrate the methodology.

Public API
----------
simulate_cohort(n, seed, priors) -> (students_df, graph)
gini(values) -> float
run(out_dir, seed) -> dict
"""

from __future__ import annotations

import json
import os
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — must be before pyplot import
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf

from linkedin_sna.metrics import blau_index, centralities, communities, structural_holes

# ---------------------------------------------------------------------------
# Realistic CMC priors (based on public institutional knowledge, not personal data)
# ---------------------------------------------------------------------------

_DEFAULT_MAJORS: dict[str, float] = {
    "Economics": 0.28,
    "Economics-Accounting": 0.12,
    "Government": 0.14,
    "International Relations": 0.10,
    "Psychology": 0.08,
    "CS": 0.07,
    "Data Science": 0.05,
    "Philosophy-PPE": 0.06,
    "History": 0.04,
    "Literature": 0.03,
    "Other": 0.03,
}

_DEFAULT_INDUSTRIES: dict[str, float] = {
    "Finance/IB": 0.28,
    "Consulting": 0.22,
    "VC/PE": 0.10,
    "Tech": 0.14,
    "Government/Nonprofit": 0.12,
    "Campus/Other": 0.08,
    "Healthcare": 0.03,
    "Media/Entertainment": 0.03,
}

_CLUBS: list[str] = [
    "CMC Student Investment Fund",
    "CMS Athletics",
    "Athenaeum Fellows",
    "ASCMC",
    "Consulting Group",
    "CODA (Dance)",
    "Claremont Colleges Model UN",
    "Asian Pacific Islander Coalition",
    "Black Student Union",
    "Latino Student Forum",
    "First Generation Students",
    "Women in Business",
    "Claremont Forum",
    "Mock Trial",
    "Debate Team",
    "Pi Sigma Alpha",
    "Economics Society",
    "Outdoor Education",
]

# Edge probability inside a group / across groups
_P_SAME_MAJOR_SAME_YEAR = 0.18
_P_SAME_MAJOR_DIFF_YEAR = 0.06
_P_DIFF_MAJOR_SAME_YEAR = 0.05
_P_DIFF_MAJOR_DIFF_YEAR = 0.01
_P_SHARED_CLUB_BONUS = 0.15   # additive bonus per shared club (capped at 0.55)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def gini(values: list[float] | np.ndarray) -> float:
    """Gini coefficient of inequality for a list of non-negative values.

    Returns 0 for perfect equality, approaching 1 for maximal concentration.
    Uses the standard mean-absolute-difference formula which is O(n log n).
    """
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0
    arr = np.sort(arr)
    n = arr.size
    # Gini = (2 * sum(i * x_i)) / (n * sum(x_i)) - (n+1)/n
    # Equivalent closed form that handles zeros cleanly:
    cumsum = np.cumsum(arr)
    total = cumsum[-1]
    if total == 0:
        return 0.0
    # rank-weighted sum
    rank_sum = np.sum((2 * np.arange(1, n + 1) - n - 1) * arr)
    return float(rank_sum / (n * total))


# ---------------------------------------------------------------------------
# Cohort simulation
# ---------------------------------------------------------------------------


def _normalise(d: dict[str, float]) -> dict[str, float]:
    """Normalise a weight dict so values sum to 1."""
    total = sum(d.values())
    return {k: v / total for k, v in d.items()}


def _sample_from(rng: np.random.Generator, dist: dict[str, float], n: int) -> list[str]:
    keys = list(dist.keys())
    probs = [dist[k] for k in keys]
    indices = rng.choice(len(keys), size=n, p=probs)
    return [keys[i] for i in indices]


def simulate_cohort(
    n: int = 550,
    seed: int = 42,
    priors: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, nx.Graph]:
    """Synthesise a plausible CMC student cohort and their social graph.

    *** ALL OUTPUT IS SIMULATED / SYNTHETIC — not derived from any real person's data. ***

    Parameters
    ----------
    n:
        Number of students to simulate (default 550 ≈ 40% of CMC undergrads).
    seed:
        Random seed for reproducibility.
    priors:
        Optional dict to override default distributions.  Supported keys:
        ``"major"``, ``"industry"``, ``"clubs"``.  Each value should be a
        ``{label: weight}`` mapping (need not sum to 1; will be normalised).

    Returns
    -------
    students_df:
        DataFrame with columns: student_id, class_year, major, target_industry,
        affiliations (list of club names), plus synthetic GPA proxy and
        placement_score (used in the illustrative econometric demo).
    graph:
        NetworkX Graph where nodes are student_ids and edges represent inferred
        co-membership / peer-tie probability from the stochastic block model
        (same-major × same-year × shared-clubs).
    """
    priors = priors or {}
    rng = np.random.default_rng(seed)

    # --- attribute distributions ------------------------------------------------
    major_dist = _normalise(priors.get("major", _DEFAULT_MAJORS))
    industry_dist = _normalise(priors.get("industry", _DEFAULT_INDUSTRIES))
    clubs_pool = priors.get("clubs", _CLUBS)

    # --- student attributes -----------------------------------------------------
    class_years = rng.choice([2025, 2026, 2027, 2028], size=n, p=[0.25, 0.25, 0.25, 0.25])
    majors = _sample_from(rng, major_dist, n)
    industries = _sample_from(rng, industry_dist, n)

    # Each student joins 0–4 clubs (Poisson-ish)
    club_counts = rng.poisson(lam=2.0, size=n).clip(0, 5)
    affiliations: list[list[str]] = []
    for k in club_counts:
        chosen = list(rng.choice(clubs_pool, size=int(k), replace=False)) if k > 0 else []
        affiliations.append(chosen)

    # Synthetic GPA proxy (2.8–4.0, correlated slightly with major)
    gpa_base = rng.normal(3.45, 0.25, size=n).clip(2.8, 4.0)

    # Synthetic placement_score (0–100): used only in illustrative regression
    # True data-generating process (known to us as simulators):
    # placement = 40 + 8*network_diversity + 0.5*gpa + noise
    # This is the ground truth we can later recover via regression — illustrative only.
    gpa_z = (gpa_base - 3.45) / 0.25  # standardise
    noise = rng.normal(0, 10, size=n)
    placement_score_raw = 50.0 + 5.0 * gpa_z + noise
    placement_score = placement_score_raw.clip(0, 100)

    students_df = pd.DataFrame(
        {
            "student_id": [f"S{i:04d}" for i in range(n)],
            "class_year": class_years,
            "major": majors,
            "target_industry": industries,
            "affiliations": affiliations,
            "gpa_proxy": gpa_base.round(2),
            "placement_score": placement_score.round(1),
        }
    )

    # --- social graph -----------------------------------------------------------
    G = nx.Graph()
    for _, row in students_df.iterrows():
        G.add_node(
            row["student_id"],
            major=row["major"],
            class_year=int(row["class_year"]),
            target_industry=row["target_industry"],
            affiliations=row["affiliations"],
            gpa_proxy=float(row["gpa_proxy"]),
            name=row["student_id"],
        )

    # Build edges via stochastic block model with affiliation overlap bonus
    ids = students_df["student_id"].tolist()
    for i in range(n):
        for j in range(i + 1, n):
            si = students_df.iloc[i]
            sj = students_df.iloc[j]

            same_major = si["major"] == sj["major"]
            same_year = si["class_year"] == sj["class_year"]

            if same_major and same_year:
                p_base = _P_SAME_MAJOR_SAME_YEAR
            elif same_major:
                p_base = _P_SAME_MAJOR_DIFF_YEAR
            elif same_year:
                p_base = _P_DIFF_MAJOR_SAME_YEAR
            else:
                p_base = _P_DIFF_MAJOR_DIFF_YEAR

            # Club overlap bonus
            shared = len(set(si["affiliations"]) & set(sj["affiliations"]))
            p_club = min(shared * _P_SHARED_CLUB_BONUS, 0.45)

            p_edge = min(p_base + p_club, 0.95)

            if rng.random() < p_edge:
                G.add_edge(ids[i], ids[j], weight=1 + shared)

    return students_df, G


# ---------------------------------------------------------------------------
# Scaled SNA
# ---------------------------------------------------------------------------


def _compute_network_diversity(students_df: pd.DataFrame, G: nx.Graph) -> pd.Series:
    """Per-student Blau index of their neighbours' target industries (illustrative)."""
    sid_to_industry = dict(zip(students_df["student_id"], students_df["target_industry"]))
    scores = {}
    for node in G.nodes:
        neighbour_industries = [sid_to_industry[nb] for nb in G.neighbors(node)]
        scores[node] = blau_index(neighbour_industries) if neighbour_industries else 0.0
    return pd.Series(scores, name="network_diversity")


def _equity_stats(cent_df: pd.DataFrame, G: nx.Graph) -> dict:
    """Degree/betweenness inequality and isolation count (belonging-risk signal)."""
    degrees = cent_df["degree"].tolist()
    betweenness_vals = cent_df["betweenness"].tolist()

    # Isolated = bottom 10% by degree (< 2 connections) — belonging/retention risk
    low_thresh = 2
    n_isolated = int((cent_df["degree"] < low_thresh).sum())
    pct_isolated = round(100 * n_isolated / len(cent_df), 1)

    return {
        "gini_degree": round(gini(degrees), 4),
        "gini_betweenness": round(gini(betweenness_vals), 4),
        "n_isolated_or_low_connection": n_isolated,
        "pct_isolated_or_low_connection": pct_isolated,
        "low_connection_threshold": low_thresh,
    }


def _econometric_demo(students_df: pd.DataFrame, G: nx.Graph) -> dict:
    """ILLUSTRATIVE / SIMULATED regression: placement_score ~ network_diversity + controls.

    This demonstrates the KIND of peer/network-effect analysis the real consented
    dataset would enable.  ALL values are synthetic.  Do not interpret as causal.
    """
    net_div = _compute_network_diversity(students_df, G)
    df = students_df.copy()
    df["network_diversity"] = df["student_id"].map(net_div)
    df["degree"] = df["student_id"].map(dict(G.degree()))
    df["class_year_c"] = df["class_year"] - 2026  # centre
    df["is_finance"] = (df["target_industry"] == "Finance/IB").astype(int)

    formula = "placement_score ~ network_diversity + degree + class_year_c + gpa_proxy + is_finance"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = smf.ols(formula, data=df).fit()

    return {
        "note": (
            "SIMULATED / ILLUSTRATIVE — all values synthetic; do not interpret as causal. "
            "Demonstrates the kind of analysis real consented data would enable."
        ),
        "formula": formula,
        "n_obs": int(model.nobs),
        "r_squared": round(float(model.rsquared), 4),
        "adj_r_squared": round(float(model.rsquared_adj), 4),
        "coefs": {
            k: round(float(v), 4)
            for k, v in model.params.items()
        },
        "pvalues": {
            k: round(float(v), 4)
            for k, v in model.pvalues.items()
        },
    }


# ---------------------------------------------------------------------------
# Chart generation
# ---------------------------------------------------------------------------

_PALETTE = "muted"
sns.set_theme(style="whitegrid", palette=_PALETTE)


def _fig_degree_distribution(cent_df: pd.DataFrame, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(cent_df["degree"], bins=30, color="#3A7CA5", edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Degree (number of connections)", fontsize=11)
    ax.set_ylabel("Number of students", fontsize=11)
    ax.set_title(
        "SIMULATED CMC Cohort — Degree Distribution\n"
        "(Synthetic data, illustrative only)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _fig_betweenness_top(cent_df: pd.DataFrame, out_path: str, top_n: int = 20) -> None:
    top = cent_df.nlargest(top_n, "betweenness")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(range(top_n), top["betweenness"].values, color="#E07A5F")
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top["node_id"].tolist(), fontsize=8)
    ax.set_xlabel("Betweenness Centrality (normalised)", fontsize=11)
    ax.set_title(
        f"SIMULATED — Top {top_n} Super-Connectors by Betweenness\n"
        "(Synthetic student IDs, illustrative only)",
        fontsize=12,
    )
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _fig_industry_shares(students_df: pd.DataFrame, out_path: str) -> None:
    counts = students_df["target_industry"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 4))
    counts.plot(kind="barh", ax=ax, color="#81B29A")
    ax.set_xlabel("Number of Students (SIMULATED)", fontsize=11)
    ax.set_title(
        "SIMULATED CMC Cohort — Target Industry Distribution\n"
        "(Synthetic data, illustrative only)",
        fontsize=12,
    )
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _fig_gini_bars(equity: dict, out_path: str) -> None:
    labels = ["Degree Gini", "Betweenness Gini"]
    values = [equity["gini_degree"], equity["gini_betweenness"]]
    fig, ax = plt.subplots(figsize=(5, 3))
    bars = ax.bar(labels, values, color=["#3D405B", "#E07A5F"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Gini Coefficient", fontsize=11)
    ax.set_title(
        "SIMULATED — Network Inequality\n(Gini = 0: equal; 1: maximally concentrated)",
        fontsize=11,
    )
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _fig_major_betweenness(students_df: pd.DataFrame, cent_df: pd.DataFrame, out_path: str) -> None:
    df = students_df[["student_id", "major"]].merge(
        cent_df[["node_id", "betweenness"]].rename(columns={"node_id": "student_id"}),
        on="student_id",
    )
    order = df.groupby("major")["betweenness"].median().sort_values(ascending=False).index.tolist()
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.boxplot(data=df, x="major", y="betweenness", order=order, ax=ax,
                palette="Set2", fliersize=2)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Betweenness Centrality", fontsize=10)
    ax.set_title(
        "SIMULATED — Brokerage by Major (Betweenness Distribution)\n"
        "(Illustrative only)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _fig_community_sizes(community_membership: dict, out_path: str) -> None:
    from collections import Counter
    sizes = sorted(Counter(community_membership.values()).values(), reverse=True)
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(range(len(sizes)), sizes, color="#F2CC8F")
    ax.set_xlabel("Community Index (ranked by size)", fontsize=10)
    ax.set_ylabel("Number of Students", fontsize=10)
    ax.set_title(
        "SIMULATED — Louvain Community Sizes\n(Illustrative community structure)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _fig_regression_coefs(econ: dict, out_path: str) -> None:
    coefs = {k: v for k, v in econ["coefs"].items() if k != "Intercept"}
    pvals = {k: econ["pvalues"].get(k, 1.0) for k in coefs}
    colors = ["#E07A5F" if pvals[k] < 0.05 else "#AAAAAA" for k in coefs]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.barh(list(coefs.keys()), list(coefs.values()), color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("OLS Coefficient (SIMULATED)", fontsize=10)
    ax.set_title(
        "SIMULATED / ILLUSTRATIVE Regression:\nplacement_score ~ network_diversity + controls\n"
        "(Red = p<0.05 in simulated data; synthetic only)",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main run() entry point
# ---------------------------------------------------------------------------


def run(out_dir: str = "docs/cmc", seed: int = 42) -> dict:
    """Generate the full CMC scale-up analysis.

    *** ALL DATA IS SIMULATED / SYNTHETIC — not derived from any real person's data. ***

    Parameters
    ----------
    out_dir:
        Directory to write charts (PNG) and results JSON.
    seed:
        Random seed (passed to simulate_cohort).

    Returns
    -------
    dict with keys: graph_stats, equity, econometric_demo, paths.
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    print("[cmc_sim] Generating SIMULATED CMC cohort (n=550)…")
    students_df, G = simulate_cohort(n=550, seed=seed)

    # --- Graph-level stats ------------------------------------------------------
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    density = round(nx.density(G), 5)
    largest_cc = max(nx.connected_components(G), key=len)
    pct_in_gcc = round(100 * len(largest_cc) / n_nodes, 1)

    print(f"[cmc_sim]   nodes={n_nodes}, edges={n_edges}, density={density}, GCC={pct_in_gcc}%")

    # --- Centralities (use k-approx for speed on 550 nodes) ---------------------
    print("[cmc_sim] Computing centralities…")
    cent_df = centralities(G, betweenness_k=80)
    cent_df = cent_df.rename(columns={"node_id": "node_id"})  # ensure name present

    # --- Communities ------------------------------------------------------------
    print("[cmc_sim] Detecting communities…")
    comm_membership, modularity = communities(G, seed=seed)
    n_communities = len(set(comm_membership.values()))

    # --- Equity lens ------------------------------------------------------------
    equity = _equity_stats(cent_df, G)

    # --- Network diversity per student ------------------------------------------
    net_div = _compute_network_diversity(students_df, G)
    students_df["network_diversity"] = students_df["student_id"].map(net_div)

    # --- Econometric demo -------------------------------------------------------
    print("[cmc_sim] Running ILLUSTRATIVE econometric demo…")
    econ = _econometric_demo(students_df, G)

    # --- Structural holes (sample — full is slow on 550 nodes) ------------------
    print("[cmc_sim] Structural holes (sampled subgraph)…")
    lcc_sub = G.subgraph(largest_cc).copy()
    # Sample 100 nodes for hole analysis speed
    sample_nodes = list(largest_cc)[:100]
    G_sample = G.subgraph(sample_nodes).copy()
    holes_df = structural_holes(G_sample)
    top_brokers = (
        holes_df.sort_values("constraint").head(5)[["node_id", "constraint", "effective_size"]]
        .to_dict(orient="records")
    )

    # --- Charts -----------------------------------------------------------------
    print("[cmc_sim] Writing charts…")
    chart_paths: dict[str, str] = {}

    p = os.path.join(out_dir, "degree_distribution.png")
    _fig_degree_distribution(cent_df, p)
    chart_paths["degree_distribution"] = p

    p = os.path.join(out_dir, "top_betweenness.png")
    _fig_betweenness_top(cent_df, p)
    chart_paths["top_betweenness"] = p

    p = os.path.join(out_dir, "industry_shares.png")
    _fig_industry_shares(students_df, p)
    chart_paths["industry_shares"] = p

    p = os.path.join(out_dir, "gini_bars.png")
    _fig_gini_bars(equity, p)
    chart_paths["gini_bars"] = p

    p = os.path.join(out_dir, "major_betweenness.png")
    _fig_major_betweenness(students_df, cent_df, p)
    chart_paths["major_betweenness"] = p

    p = os.path.join(out_dir, "community_sizes.png")
    _fig_community_sizes(comm_membership, p)
    chart_paths["community_sizes"] = p

    p = os.path.join(out_dir, "regression_coefs.png")
    _fig_regression_coefs(econ, p)
    chart_paths["regression_coefs"] = p

    # --- Results JSON -----------------------------------------------------------
    results = {
        "note": (
            "SIMULATED / SYNTHETIC — all data generated stochastically. "
            "No real student data was used. For illustrative purposes only."
        ),
        "seed": seed,
        "graph_stats": {
            "n_students_simulated": n_nodes,
            "n_edges": n_edges,
            "density": density,
            "pct_in_largest_connected_component": pct_in_gcc,
            "n_louvain_communities": n_communities,
            "modularity": modularity,
        },
        "equity": equity,
        "top_brokers_by_low_constraint": top_brokers,
        "econometric_demo": econ,
        "chart_paths": chart_paths,
    }

    json_path = os.path.join(out_dir, "results.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[cmc_sim] Results written to {json_path}")

    return results
