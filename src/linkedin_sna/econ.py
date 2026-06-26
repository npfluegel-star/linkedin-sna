"""Econometric-style analysis of the person table.

Three analysis streams:

1. **Temporal** — connection-accumulation curve overall and by industry; month-over-month
   growth rate; simple burst detection (z-score) over ``connected_on``.
2. **Invitation dynamics** — incoming vs outgoing counts and ratio over time from
   ``person.invite_direction`` and ``exp.invitations``.
3. **Dyadic homophily logit** — the centerpiece: a case-control dyad sample (ties =
   pairs sharing a company or industry; controls = random non-affiliated pairs), a
   ``statsmodels`` Logit with odds ratios and CIs, and a QAP-style label-permutation
   p-value.

**Important design notes**:

- All findings are *associations* in an observed network sample. No causal claims are
  supported by these methods.
- Dyads are non-independent (they share nodes), so standard errors and p-values from
  the Logit are anti-conservative. The permutation p-value should be interpreted with
  this in mind.
- The case-control sample is not a random sample of all possible dyads; tie-oversampling
  inflates the intercept.

Public API
----------
``dyad_features(person, pairs) -> DataFrame``
    Pure helper; unit-testable on synthetic data.

``fit_homophily_logit(dyads) -> dict``
    Pure helper; unit-testable on synthetic data.

``run(person, exp, reports_dir) -> dict``
    Writes charts (PNG) and a markdown report with a **LIMITATIONS** section.
"""

from __future__ import annotations

import itertools
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # headless backend — must precede pyplot import
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm

from .enrich import is_cmc_affiliated
from .metrics import blau_index, iqv

# Feature columns the logit knows about.
FEATURE_COLS: list[str] = [
    "same_industry", "same_function", "same_seniority", "same_company", "both_cmc"
]

_PALETTE = sns.color_palette("muted")


# ---------------------------------------------------------------------------
# 1. Temporal: accumulation curve + burst detection
# ---------------------------------------------------------------------------

def accumulation_curve(person: pd.DataFrame) -> pd.DataFrame:
    """Monthly cumulative connection count overall and decomposed by industry.

    Returns a tidy DataFrame with columns:
    ``month``, ``new_connections``, ``cumulative``, ``industry``, ``month_ts``.
    ``industry == "All"`` is the overall curve.
    """
    df = person.dropna(subset=["connected_on"]).copy()
    if df.empty:
        return pd.DataFrame(
            columns=["month", "new_connections", "cumulative", "industry", "month_ts"]
        )
    df["month"] = df["connected_on"].dt.to_period("M")

    def _cumulate(sub: pd.DataFrame, label: str) -> pd.DataFrame:
        grp = (
            sub.groupby("month")
            .size()
            .rename("new_connections")
            .reset_index()
            .sort_values("month")
        )
        grp["cumulative"] = grp["new_connections"].cumsum()
        grp["industry"] = label
        grp["month_ts"] = grp["month"].dt.to_timestamp()
        return grp

    parts = [_cumulate(df, "All")]
    if "industry" in df.columns:
        for ind, g in df.groupby("industry"):
            parts.append(_cumulate(g, str(ind)))

    return pd.concat(parts, ignore_index=True)


def growth_rate(person: pd.DataFrame) -> pd.DataFrame:
    """Month-over-month growth rate of new connections.

    Returns a DataFrame with ``month``, ``count``, ``growth_rate``, ``month_ts``.
    """
    df = person.dropna(subset=["connected_on"]).copy()
    if df.empty:
        return pd.DataFrame(columns=["month", "count", "growth_rate", "month_ts"])
    df["month"] = df["connected_on"].dt.to_period("M")
    monthly = (
        df.groupby("month").size().rename("count").reset_index().sort_values("month")
    )
    monthly["prev"] = monthly["count"].shift(1)
    monthly["growth_rate"] = (
        (monthly["count"] - monthly["prev"]) / monthly["prev"].replace(0, np.nan)
    )
    monthly["month_ts"] = monthly["month"].dt.to_timestamp()
    return monthly


def detect_bursts(
    person: pd.DataFrame, z_threshold: float = 2.0
) -> pd.DataFrame:
    """Identify months with unusually high connection counts (z-score ≥ threshold).

    Returns a DataFrame with ``month``, ``count``, ``z_score``, ``is_burst``,
    ``month_ts``.
    """
    df = person.dropna(subset=["connected_on"]).copy()
    if df.empty:
        return pd.DataFrame(columns=["month", "count", "z_score", "is_burst", "month_ts"])
    df["month"] = df["connected_on"].dt.to_period("M")
    monthly = (
        df.groupby("month").size().rename("count").reset_index().sort_values("month")
    )
    mu = monthly["count"].mean()
    sd = monthly["count"].std(ddof=1)
    if pd.isna(sd) or sd == 0:
        monthly["z_score"] = 0.0
    else:
        monthly["z_score"] = (monthly["count"] - mu) / sd
    monthly["is_burst"] = monthly["z_score"] >= z_threshold
    monthly["month_ts"] = monthly["month"].dt.to_timestamp()
    return monthly


# ---------------------------------------------------------------------------
# 2. Invitation dynamics
# ---------------------------------------------------------------------------

def invitation_dynamics(
    person: pd.DataFrame, invitations: pd.DataFrame
) -> dict[str, Any]:
    """Incoming vs outgoing invitation counts and ratio over time.

    Parameters
    ----------
    person:
        Person table; uses ``invite_direction`` column.
    invitations:
        ``exp.invitations`` frame with ``Sent At`` and ``Direction`` columns.

    Returns
    -------
    dict with keys ``incoming``, ``outgoing``, ``total``,
    ``outgoing_to_incoming_ratio``, ``monthly`` (DataFrame or empty).
    """
    dir_counts: dict[str, int] = {}
    if "invite_direction" in person.columns:
        dir_counts = person["invite_direction"].value_counts().to_dict()

    incoming = int(dir_counts.get("INCOMING", 0))
    outgoing = int(dir_counts.get("OUTGOING", 0))
    total = incoming + outgoing
    ratio: float = outgoing / incoming if incoming > 0 else float("nan")

    monthly_inv = pd.DataFrame()
    if (
        not invitations.empty
        and "Sent At" in invitations.columns
        and "Direction" in invitations.columns
    ):
        inv = invitations.copy()
        inv["month"] = pd.to_datetime(
            inv["Sent At"], errors="coerce", utc=True
        ).dt.to_period("M")
        inv = inv.dropna(subset=["month"])
        if not inv.empty:
            monthly_inv = (
                inv.groupby(["month", "Direction"])
                .size()
                .unstack(fill_value=0)
                .reset_index()
            )
            monthly_inv["month_ts"] = monthly_inv["month"].dt.to_timestamp()

    return {
        "incoming": incoming,
        "outgoing": outgoing,
        "total": total,
        "outgoing_to_incoming_ratio": ratio,
        "monthly": monthly_inv,
    }


# ---------------------------------------------------------------------------
# 3. Dyadic homophily — features + case-control sample + logit
# ---------------------------------------------------------------------------

def dyad_features(person: pd.DataFrame, pairs: list[tuple]) -> pd.DataFrame:
    """Compute dyad-level features for a list of (node_id_i, node_id_j) pairs.

    Parameters
    ----------
    person:
        Person table with a ``node_id`` column and attribute columns
        (``industry``, ``function``, ``seniority``, ``Company``).
    pairs:
        List of ``(node_id_i, node_id_j)`` tuples.

    Returns
    -------
    DataFrame with columns:
    ``node_i``, ``node_j``, ``same_industry``, ``same_function``,
    ``same_seniority``, ``same_company``, ``both_cmc``.

    Missing or "Unknown" attribute values are treated as non-matching.
    """
    if not pairs:
        return pd.DataFrame(
            columns=["node_i", "node_j"] + FEATURE_COLS
        )

    lookup = person.set_index("node_id") if "node_id" in person.columns else person
    rows: list[dict] = []

    for ni, nj in pairs:
        if ni not in lookup.index or nj not in lookup.index:
            continue
        ri = lookup.loc[ni]
        rj = lookup.loc[nj]

        # If lookup returns a DataFrame (duplicate index), take the first row.
        if isinstance(ri, pd.DataFrame):
            ri = ri.iloc[0]
        if isinstance(rj, pd.DataFrame):
            rj = rj.iloc[0]

        def _get(r: pd.Series, col: str) -> str:
            v = r.get(col, "")
            return "" if pd.isna(v) else str(v).strip()

        ind_i, ind_j = _get(ri, "industry"), _get(rj, "industry")
        fun_i, fun_j = _get(ri, "function"), _get(rj, "function")
        sen_i, sen_j = _get(ri, "seniority"), _get(rj, "seniority")
        com_i, com_j = _get(ri, "Company"), _get(rj, "Company")

        _bad = {"", "Unknown"}

        rows.append({
            "node_i": ni,
            "node_j": nj,
            "same_industry": int(ind_i == ind_j and ind_i not in _bad),
            "same_function": int(fun_i == fun_j and fun_i not in _bad),
            "same_seniority": int(sen_i == sen_j and sen_i not in _bad),
            "same_company": int(com_i == com_j and com_i not in _bad),
            "both_cmc": int(is_cmc_affiliated(com_i) and is_cmc_affiliated(com_j)),
        })

    return pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=["node_i", "node_j"] + FEATURE_COLS
    )


def _build_dyad_sample(
    person: pd.DataFrame,
    controls_per_tie: int = 3,
    max_ties: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Build a case-control dyad sample from the person table.

    **Ties** = pairs sharing the same non-empty Company OR the same non-empty industry.
    **Controls** = random non-affiliated pairs, sampled without replacement.
    Up to ``max_ties`` tie pairs are kept (random subsample if there are more).

    Parameters
    ----------
    person:
        Person table with ``node_id``, ``Company``, and ``industry`` columns.
    controls_per_tie:
        Number of controls sampled per tie.
    max_ties:
        Cap on the number of tie pairs (to keep runtime tractable).
    seed:
        Random seed.

    Returns
    -------
    DataFrame with all ``FEATURE_COLS`` plus ``y`` (1 = tie, 0 = control).
    """
    rng = np.random.default_rng(seed)
    nodes = person["node_id"].tolist()
    if len(nodes) < 2:
        return pd.DataFrame()

    lookup = person.set_index("node_id")

    _bad = {"", "Unknown"}

    def _same_co_or_ind(ni: str, nj: str) -> bool:
        ri, rj = lookup.loc[ni], lookup.loc[nj]
        if isinstance(ri, pd.DataFrame):
            ri = ri.iloc[0]
        if isinstance(rj, pd.DataFrame):
            rj = rj.iloc[0]
        com_i = str(ri.get("Company", "") or "").strip()
        com_j = str(rj.get("Company", "") or "").strip()
        ind_i = str(ri.get("industry", "") or "").strip()
        ind_j = str(rj.get("industry", "") or "").strip()
        same_co = com_i == com_j and com_i not in _bad
        same_ind = ind_i == ind_j and ind_i not in _bad
        return same_co or same_ind

    all_pairs = list(itertools.combinations(nodes, 2))
    tie_pairs = [p for p in all_pairs if _same_co_or_ind(*p)]
    ctrl_pairs = [p for p in all_pairs if p not in set(tie_pairs) and (p[1], p[0]) not in set(tie_pairs)]

    if not tie_pairs:
        return pd.DataFrame()

    # Cap tie sample
    if len(tie_pairs) > max_ties:
        idx = rng.choice(len(tie_pairs), size=max_ties, replace=False)
        tie_pairs = [tie_pairs[i] for i in idx]

    n_controls = min(len(tie_pairs) * controls_per_tie, len(ctrl_pairs))
    if n_controls > 0 and ctrl_pairs:
        ctrl_idx = rng.choice(len(ctrl_pairs), size=n_controls, replace=False)
        sampled_controls = [ctrl_pairs[i] for i in ctrl_idx]
    else:
        sampled_controls = []

    tie_feats = dyad_features(person, tie_pairs)
    ctrl_feats = dyad_features(person, sampled_controls)

    tie_feats = tie_feats.copy()
    ctrl_feats = ctrl_feats.copy()
    tie_feats["y"] = 1
    ctrl_feats["y"] = 0

    return pd.concat([tie_feats, ctrl_feats], ignore_index=True)


def fit_homophily_logit(
    dyads: pd.DataFrame,
    n_perm: int = 199,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit a Logit on a dyad sample and compute a QAP-style permutation p-value.

    The permutation test shuffles the outcome label ``y`` across dyads (equivalent
    to a random relabelling of the tie/control assignment) and refits the model.
    The permutation p-value is the fraction of permuted log-likelihood ratio (LLR)
    statistics that are at or above the observed LLR. Because dyads are
    non-independent (they share nodes), this p-value is a heuristic and should be
    interpreted cautiously alongside the LIMITATIONS discussion in the report.

    Parameters
    ----------
    dyads:
        DataFrame with ``y`` (0/1) and the feature columns listed in
        ``FEATURE_COLS`` (a subset is acceptable; missing columns are skipped).
    n_perm:
        Number of label permutations. Default 199.
    seed:
        Random seed for reproducibility.

    Returns
    -------
    dict with keys:

    - ``coefs`` — ``pd.Series`` of estimated log-odds coefficients.
    - ``odds_ratios`` — ``pd.Series`` of ``exp(coef)``.
    - ``conf_int`` — ``pd.DataFrame`` with ``ci_lower`` / ``ci_upper`` (95 %).
    - ``pvalues`` — ``pd.Series`` of asymptotic p-values (note: non-independent dyads
      make these anti-conservative).
    - ``perm_pvalue`` — ``float``, QAP-style permutation p-value.
    - ``n_ties`` — number of tie rows (``y == 1``).
    - ``n_controls`` — number of control rows (``y == 0``).
    - ``result`` — the fitted ``statsmodels.LogitResults`` object (or ``None``).
    """
    feats = [c for c in FEATURE_COLS if c in dyads.columns]
    y = dyads["y"].astype(float).values
    X = dyads[feats].astype(float)
    X_const = sm.add_constant(X, has_constant="add")

    _empty: dict[str, Any] = {
        "coefs": pd.Series(dtype=float),
        "odds_ratios": pd.Series(dtype=float),
        "conf_int": pd.DataFrame(),
        "pvalues": pd.Series(dtype=float),
        "perm_pvalue": float("nan"),
        "n_ties": int((dyads["y"] == 1).sum()),
        "n_controls": int((dyads["y"] == 0).sum()),
        "result": None,
    }

    # --- Fit observed model -------------------------------------------------
    # The case-control design can create near-perfect separation (ties are
    # defined by same_company OR same_industry, which together perfectly
    # predict tie status).  We attempt unregularized first; if the matrix is
    # singular we fall back to L1-regularised fit.
    result = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = sm.Logit(y, X_const)
            result = model.fit(disp=False, maxiter=200)
            # Detect diverged coefficients (sign of perfect separation)
            if np.any(np.abs(result.params) > 50):
                result = None
        except Exception:
            result = None

    if result is None:
        # Regularised fallback — L1 penalty keeps coefficients finite
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = sm.Logit(y, X_const)
                result = model.fit_regularized(
                    method="l1", alpha=0.1, disp=False, maxiter=500
                )
            except Exception:
                return _empty

    if result is None:
        return _empty

    # Log-likelihood ratio statistic (use llnull if llr not available)
    try:
        observed_llr = float(result.llr)
    except AttributeError:
        try:
            observed_llr = float(-2 * (result.llnull - result.llf))
        except Exception:
            observed_llr = 0.0

    # --- Permutation test (QAP-style) ---------------------------------------
    rng = np.random.default_rng(seed)
    perm_llr: list[float] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(n_perm):
            y_perm = rng.permutation(y)
            try:
                res_perm = sm.Logit(y_perm, X_const).fit(disp=False, maxiter=100)
                if np.any(np.abs(res_perm.params) > 50):
                    raise ValueError("diverged")
                perm_llr.append(float(res_perm.llr))
            except Exception:
                # If unregularised fails/diverges, use regularised
                try:
                    res_perm = sm.Logit(y_perm, X_const).fit_regularized(
                        method="l1", alpha=0.1, disp=False, maxiter=200
                    )
                    llr_perm = float(-2 * (res_perm.llnull - res_perm.llf))
                    perm_llr.append(llr_perm)
                except Exception:
                    perm_llr.append(0.0)

    perm_pvalue = float(
        (np.sum(np.array(perm_llr) >= observed_llr) + 1) / (n_perm + 1)
    )

    # --- Confidence intervals -----------------------------------------------
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ci = result.conf_int()
        ci.columns = ["ci_lower", "ci_upper"]
    except Exception:
        ci = pd.DataFrame()

    return {
        "coefs": result.params,
        "odds_ratios": np.exp(result.params),
        "conf_int": ci,
        "pvalues": result.pvalues,
        "perm_pvalue": perm_pvalue,
        "n_ties": int((dyads["y"] == 1).sum()),
        "n_controls": int((dyads["y"] == 0).sum()),
        "result": result,
    }


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------

def _close(fig: plt.Figure) -> None:
    plt.close(fig)


def _plot_accumulation(accu: pd.DataFrame, path: Path) -> None:
    """Line chart: cumulative connections over time, overall + top industries."""
    if accu.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    overall = accu[accu["industry"] == "All"]
    others = accu[accu["industry"] != "All"]
    if not overall.empty:
        ax.plot(
            overall["month_ts"], overall["cumulative"],
            linewidth=2.5, color="#2c7bb6", label="All",
        )
    if not others.empty:
        top_inds = (
            others.groupby("industry")["cumulative"].max()
            .nlargest(5).index.tolist()
        )
        palette = sns.color_palette("Set2", len(top_inds))
        for i, ind in enumerate(top_inds):
            sub = others[others["industry"] == ind]
            ax.plot(
                sub["month_ts"], sub["cumulative"],
                linewidth=1.2, linestyle="--", color=palette[i], label=ind,
            )
    ax.set_title("Cumulative connections over time")
    ax.set_xlabel("Month")
    ax.set_ylabel("Cumulative connections")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    _close(fig)


def _plot_growth_rate(
    growth: pd.DataFrame, bursts: pd.DataFrame, path: Path
) -> None:
    """Bar chart of monthly new connections with burst months highlighted."""
    if growth.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 4))
    is_burst = bursts.set_index("month")["is_burst"] if not bursts.empty else pd.Series(dtype=bool)
    colors = [
        "#d7191c" if is_burst.get(m, False) else "#abd9e9"
        for m in growth["month"]
    ]
    ax.bar(growth["month_ts"], growth["count"], color=colors, width=25)
    ax.set_title("Monthly new connections (red = burst month, z ≥ 2)")
    ax.set_xlabel("Month")
    ax.set_ylabel("New connections")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    _close(fig)


def _plot_invitations(inv_dyn: dict, path: Path) -> None:
    """Bar chart of invitation direction totals and optional monthly breakdown."""
    incoming = inv_dyn.get("incoming", 0)
    outgoing = inv_dyn.get("outgoing", 0)
    if incoming + outgoing == 0:
        return
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["Incoming", "Outgoing"], [incoming, outgoing],
           color=["#4575b4", "#d73027"])
    ax.set_title("Invitation direction totals")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    _close(fig)


def _plot_homophily_odds(logit_result: dict, path: Path) -> None:
    """Horizontal forest-plot of odds ratios with 95 % CIs."""
    if not logit_result or logit_result.get("result") is None:
        return
    or_series: pd.Series = logit_result["odds_ratios"]
    ci: pd.DataFrame = logit_result["conf_int"]

    # Drop intercept
    mask = or_series.index != "const"
    or_plot = or_series[mask]
    if or_plot.empty:
        return

    fig, ax = plt.subplots(figsize=(7, max(3, len(or_plot) * 0.6 + 1)))
    y_pos = range(len(or_plot))
    ax.barh(list(y_pos), or_plot.values, color="#4575b4", alpha=0.75, height=0.5)

    if not ci.empty:
        ci_plot = ci[mask]
        for i, feat in enumerate(or_plot.index):
            if feat in ci_plot.index:
                lo = np.exp(ci_plot.loc[feat, "ci_lower"])
                hi = np.exp(ci_plot.loc[feat, "ci_upper"])
                ax.plot([lo, hi], [i, i], color="#d73027", linewidth=2, zorder=5)

    ax.axvline(1.0, color="black", linewidth=0.8, linestyle="--", label="OR = 1")
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(or_plot.index.tolist())
    ax.set_xlabel("Odds ratio (log scale)")
    ax.set_xscale("log")
    ax.set_title("Homophily logit: odds ratios with 95 % CI")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    _close(fig)


# ---------------------------------------------------------------------------
# Report writer
# ---------------------------------------------------------------------------

def _write_report(
    path: Path,
    person: pd.DataFrame,
    accu_all: pd.DataFrame,
    growth_df: pd.DataFrame,
    bursts_df: pd.DataFrame,
    inv_dyn: dict,
    logit_result: dict | None,
    artifact_paths: dict[str, Path],
) -> None:
    """Write the econometric analysis report as markdown.

    Language contract: all findings are stated as associations. No causal claims.
    """
    L: list[str] = []
    n = len(person)

    L.append("# Econometric analysis of the LinkedIn network\n")
    L.append(
        "> **Observational note.** All findings here are *statistical associations* "
        "in a cross-sectional, self-selected network export. They do not establish "
        "any direction of influence between variables. Read every number through that lens.\n"
    )
    L.append(f"**Connections analysed:** {n}\n")

    # ---- Temporal section --------------------------------------------------
    L.append("\n## 1. Temporal accumulation\n")
    if not accu_all.empty:
        overall = accu_all[accu_all["industry"] == "All"]
        if not overall.empty:
            total_months = overall["month"].nunique()
            final_cum = int(overall["cumulative"].iloc[-1])
            first_month = str(overall["month"].iloc[0])
            last_month = str(overall["month"].iloc[-1])
            L.append(
                f"Connections span **{total_months} months** "
                f"({first_month} – {last_month}), reaching **{final_cum}** total.\n"
            )
        png = artifact_paths.get("accumulation")
        if png:
            L.append(f"![Accumulation curve]({png.name})\n")
    else:
        L.append("No dated connections available for temporal analysis.\n")

    if not growth_df.empty:
        # Growth rate summary
        L.append("\n### Growth rate\n")
        mean_gr = growth_df["growth_rate"].dropna().mean()
        if not np.isnan(mean_gr):
            L.append(f"Average month-over-month growth rate: **{mean_gr:.1%}**.\n")
        png = artifact_paths.get("growth")
        if png:
            L.append(f"![Monthly connections]({png.name})\n")

    if not bursts_df.empty:
        burst_months = bursts_df[bursts_df["is_burst"]]
        L.append("\n### Burst months (z ≥ 2)\n")
        if burst_months.empty:
            L.append("No months with unusually high connection rates detected.\n")
        else:
            L.append(
                "The following months show connection counts at least 2 standard "
                "deviations above the monthly mean. These may correspond to events "
                "such as career transitions or networking periods "
                "(no directional inference is possible from this data).\n"
            )
            L.append("\n| Month | New connections | Z-score |\n|---|---|---|")
            for _, r in burst_months.iterrows():
                L.append(f"| {r['month']} | {int(r['count'])} | {r['z_score']:.2f} |")
            L.append("")

    # ---- Invitation dynamics ------------------------------------------------
    L.append("\n## 2. Invitation dynamics\n")
    inc = inv_dyn.get("incoming", 0)
    out = inv_dyn.get("outgoing", 0)
    ratio = inv_dyn.get("outgoing_to_incoming_ratio", float("nan"))
    L.append(
        f"Incoming invitations: **{inc}**  ·  "
        f"Outgoing invitations: **{out}**  ·  "
        f"Outgoing-to-incoming ratio: **{ratio:.2f}**\n"
        if not np.isnan(ratio)
        else f"Incoming: **{inc}**  ·  Outgoing: **{out}**\n"
    )
    png = artifact_paths.get("invitations")
    if png and (inc + out > 0):
        L.append(f"![Invitations]({png.name})\n")

    # ---- Homophily logit ----------------------------------------------------
    L.append("\n## 3. Dyadic homophily logit\n")
    L.append(
        "A **case-control dyad sample** was constructed: *tie* dyads share a "
        "company or industry; *control* dyads are randomly sampled non-affiliated "
        "pairs. A logistic regression is then fit with dyad-level features.\n"
    )
    L.append(
        "**Feature key:**\n"
        "- `same_industry` — both nodes share the same inferred industry\n"
        "- `same_function` — both share the same inferred job function\n"
        "- `same_seniority` — both share the same inferred seniority level\n"
        "- `same_company` — both share the same listed company\n"
        "- `both_cmc` — both affiliated with the Claremont Consortium\n"
    )

    if logit_result and logit_result.get("result") is not None:
        n_ties = logit_result.get("n_ties", 0)
        n_ctrl = logit_result.get("n_controls", 0)
        perm_p = logit_result.get("perm_pvalue", float("nan"))
        L.append(
            f"Sample: **{n_ties} tie dyads** and **{n_ctrl} control dyads**.\n"
        )
        L.append(
            f"QAP-style permutation p-value: **{perm_p:.3f}** "
            f"(fraction of {logit_result.get('_n_perm', '—')} label-permuted fits "
            f"with LLR ≥ observed; see LIMITATIONS).\n"
        )

        # Coefficient table
        coefs = logit_result["coefs"]
        ors = logit_result["odds_ratios"]
        pvals = logit_result.get("pvalues", pd.Series(dtype=float))
        ci = logit_result.get("conf_int", pd.DataFrame())

        L.append("\n### Logit coefficients and odds ratios\n")
        L.append(
            "Odds ratios > 1 indicate the attribute is over-represented among tie "
            "dyads relative to random controls. This is an association, not a "
            "directional finding.\n"
        )
        L.append(
            "\n| Feature | Log-odds | Odds ratio | 95 % CI (OR) | p-value |\n"
            "|---|---|---|---|---|"
        )
        for feat in coefs.index:
            coef = coefs[feat]
            or_val = ors[feat]
            pv = pvals[feat] if feat in pvals.index else float("nan")
            if not ci.empty and feat in ci.index:
                lo_or = np.exp(ci.loc[feat, "ci_lower"])
                hi_or = np.exp(ci.loc[feat, "ci_upper"])
                ci_str = f"[{lo_or:.2f}, {hi_or:.2f}]"
            else:
                ci_str = "—"
            L.append(
                f"| {feat} | {coef:.3f} | {or_val:.3f} | {ci_str} | {pv:.3f} |"
            )
        L.append("")

        png = artifact_paths.get("homophily_odds")
        if png:
            L.append(f"![Homophily odds ratios]({png.name})\n")
    else:
        L.append(
            "The logit model could not be fit (too few dyads or "
            "insufficient variation in features).\n"
        )

    # ---- LIMITATIONS -------------------------------------------------------
    L.append("\n## LIMITATIONS\n")
    L.append(
        "The following limitations apply to every finding in this report and "
        "must be considered before drawing any conclusions:\n"
    )
    L.append(
        "1. **Observational data, not experimental.** All associations reported "
        "here are correlational. This analysis cannot establish any directional "
        "relationship between variables. The findings describe patterns in the data, "
        "nothing more.\n"
    )
    L.append(
        "2. **Case-control sampling.** The dyad sample over-represents tie pairs "
        "relative to the true population of all possible dyads. The logit intercept "
        "is therefore inflated and should not be interpreted as a base-rate "
        "probability of tie formation.\n"
    )
    L.append(
        "3. **Non-independence of dyads.** Each person appears in multiple dyads, "
        "so the observations are not independent. Standard errors from the logit "
        "are anti-conservative (too small), and asymptotic p-values are likely "
        "understated. The permutation p-value is a heuristic correction but does "
        "not fully account for the dependence structure.\n"
    )
    L.append(
        "4. **Selection bias.** The LinkedIn connections export reflects who the "
        "account owner chose to connect with and who chose to connect with them. "
        "It is not a random sample of any population. Homophily patterns may "
        "reflect platform usage patterns, career stage, or other unmeasured "
        "factors as much as genuine network preferences.\n"
    )
    L.append(
        "5. **Attribute quality.** Industry, function, and seniority labels are "
        "inferred from job titles and company names using keyword rules. "
        "Classification errors may attenuate or inflate homophily estimates.\n"
    )
    L.append(
        "6. **Permutation p-value interpretation.** The QAP-style p-value "
        "permutes outcome labels rather than network structure. This is an "
        "approximation; true QAP requires a full adjacency matrix. The p-value "
        "should be read as indicating whether the overall model fit exceeds "
        "what would be expected under random labelling of ties and controls.\n"
    )

    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run(
    person: pd.DataFrame,
    exp: Any,
    reports_dir: Path | str,
    controls_per_tie: int = 3,
    n_perm: int = 99,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the full econometric analysis and write outputs to ``reports_dir``.

    Parameters
    ----------
    person:
        Unified person table from ``linkedin_sna.li.resolve.build_person_table``.
        Required columns: ``node_id``, ``connected_on``, ``industry``, ``function``,
        ``seniority``, ``Company``, ``invite_direction``.
    exp:
        Export object; only ``exp.invitations`` is accessed (may be empty).
    reports_dir:
        Directory where charts and the report are written. Created if absent.
    controls_per_tie:
        Controls per tie dyad in the logit sample (default 3).
    n_perm:
        Number of label permutations for the QAP p-value (default 99).
    seed:
        Random seed.

    Returns
    -------
    dict with keys ``report_path``, ``n_ties``, ``n_controls``, ``perm_pvalue``,
    ``logit_result``.
    """
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    invitations = getattr(exp, "invitations", pd.DataFrame())

    # 1. Temporal
    accu = accumulation_curve(person)
    growth_df = growth_rate(person)
    bursts_df = detect_bursts(person)

    # 2. Invitation dynamics
    inv_dyn = invitation_dynamics(person, invitations)

    # 3. Dyadic homophily
    dyads = _build_dyad_sample(person, controls_per_tie=controls_per_tie, seed=seed)
    if not dyads.empty:
        logit_result = fit_homophily_logit(dyads, n_perm=n_perm, seed=seed)
        logit_result["_n_perm"] = n_perm
    else:
        logit_result = None

    # 4. Charts
    artifact_paths: dict[str, Path] = {}

    accu_path = reports_dir / "econ_accumulation.png"
    _plot_accumulation(accu, accu_path)
    if accu_path.exists():
        artifact_paths["accumulation"] = accu_path

    growth_path = reports_dir / "econ_growth_rate.png"
    _plot_growth_rate(growth_df, bursts_df, growth_path)
    if growth_path.exists():
        artifact_paths["growth"] = growth_path

    inv_path = reports_dir / "econ_invitations.png"
    _plot_invitations(inv_dyn, inv_path)
    if inv_path.exists():
        artifact_paths["invitations"] = inv_path

    odds_path = reports_dir / "econ_homophily_odds.png"
    _plot_homophily_odds(logit_result or {}, odds_path)
    if odds_path.exists():
        artifact_paths["homophily_odds"] = odds_path

    # 5. Report
    report_path = reports_dir / "econ_report.md"
    _write_report(
        report_path,
        person,
        accu,
        growth_df,
        bursts_df,
        inv_dyn,
        logit_result,
        artifact_paths,
    )

    return {
        "report_path": report_path,
        "n_ties": logit_result["n_ties"] if logit_result else 0,
        "n_controls": logit_result["n_controls"] if logit_result else 0,
        "perm_pvalue": logit_result["perm_pvalue"] if logit_result else float("nan"),
        "logit_result": logit_result,
    }
