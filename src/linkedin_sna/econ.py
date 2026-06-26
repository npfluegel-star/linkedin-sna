"""Econometric-style analysis of the person table.

Three analysis streams:

1. **Temporal** — connection-accumulation curve overall and by industry; month-over-month
   growth rate; simple burst detection (z-score) over ``connected_on``.
2. **Invitation dynamics** — incoming vs outgoing counts and ratio over time from
   ``person.invite_direction`` and ``exp.invitations``.
3. **Node-level engagement model** (centerpiece, NON-CIRCULAR) — among the owner's
   connections (``is_connection == True``), outcome = ``has_messaged`` (whether the owner
   actually exchanged messages). Predictors: industry, function, seniority, standardised
   tenure, CMC-affiliation, invite direction.  The outcome is *observed behaviour*, not
   tie existence, so there is no circularity.
4. **Seniority assortativity** with a label-permutation null p-value — genuine homophily
   signal because ``seniority`` is NOT used to build graph edges.

**Why the previous dyadic logit was removed**:
The prior implementation defined a "tie" as two people sharing a company or industry,
then used ``same_company`` and ``same_industry`` as predictors. This is tautological:
the predictor *defines* the outcome, producing a meaningless ~20 log-odds coefficient
via perfect separation. Any non-zero coefficient is guaranteed by construction and
carries no empirical content. That analysis has been replaced by the non-circular
node-level model above.

**Important design notes**:

- All findings are *associations* in an observed, self-selected network sample.
  No causal claims are supported by these methods.
- The engagement logit is cross-sectional; messaging and attribute values were
  observed at the same snapshot and directionality cannot be inferred.
- Dyads are non-independent; permutation p-values are heuristics only.

Public API
----------
``engagement_model(person) -> dict``
    Pure helper; unit-testable on synthetic data.

``homophily_permutation(graph_or_person, attr, n_perm, seed) -> (observed, pvalue)``
    Pure helper; unit-testable on synthetic data.

``run(person, exp, reports_dir) -> dict``
    Writes charts (PNG) and a markdown report with a **LIMITATIONS** section.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # headless backend — must precede pyplot import
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression as _SklearnLR

from .metrics import blau_index, iqv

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
    """Identify months with unusually high connection counts (z-score >= threshold).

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
# 3. Node-level engagement model (NON-CIRCULAR)
# ---------------------------------------------------------------------------

# Threshold above which a |log-odds| is considered "directionally strong but imprecise"
# (sign of quasi-separation or a very small cell). Exp(4) ≈ 55.
_QS_COEF_THRESHOLD: float = 4.0
# Minimum cell count (rows where a dummy == 1) below which we flag the estimate.
_QS_CELL_MIN: int = 5


def _fit_ridge_and_ci(
    y_vals: np.ndarray,
    X_arr: np.ndarray,
    feature_names: list[str],
    C: float = 1.0,
) -> tuple[pd.Series, pd.DataFrame]:
    """Ridge logistic regression (sklearn) with approximate Wald confidence intervals.

    Uses ``LogisticRegression(penalty='l2', fit_intercept=True)``; the intercept
    is NOT penalised (sklearn default behaviour). Approximate 95 % Wald CIs are
    derived from the ridge-penalised observed Fisher information matrix:

        H = X'WX + diag(0, 1/C, ..., 1/C)

    where W = diag(pi * (1-pi)) and pi are predicted probabilities. The intercept
    column of H is not penalised (first diagonal entry = 0).

    Using L2 as the DEFAULT (rather than a fallback) ensures coefficients are
    always finite, bounding odds ratios to credible values even when one category
    quasi-perfectly predicts the outcome.

    Parameters
    ----------
    y_vals : 1-D float array, binary outcome.
    X_arr  : 2-D float array of shape (n, p), WITHOUT an intercept column.
    feature_names : list of p strings, WITHOUT "const".
    C      : inverse regularisation strength (larger C = less regularisation).

    Returns
    -------
    ``(coef_series, ci_df)`` — both indexed by ``["const"] + feature_names``.
    ``ci_df`` has columns ``ci_lower`` / ``ci_upper`` on the log-odds scale.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = _SklearnLR(
            penalty="l2", C=C, fit_intercept=True,
            max_iter=2000, solver="lbfgs", random_state=0,
        )
        clf.fit(X_arr, y_vals)

    intercept = float(clf.intercept_[0])
    coefs_feat = clf.coef_[0].copy()
    coefs_all = np.concatenate([[intercept], coefs_feat])

    # Build X with explicit intercept for Fisher information computation.
    n_rows = X_arr.shape[0]
    X_full = np.column_stack([np.ones(n_rows), X_arr])

    pi = clf.predict_proba(X_arr)[:, 1]
    W = pi * (1.0 - pi)
    H = (X_full.T * W) @ X_full
    pen = np.full(X_full.shape[1], 1.0 / C)
    pen[0] = 0.0  # intercept not penalised
    H += np.diag(pen)

    try:
        H_inv = np.linalg.inv(H)
        se_all = np.sqrt(np.maximum(np.diag(H_inv), 0.0))
    except np.linalg.LinAlgError:
        se_all = np.full_like(coefs_all, np.nan)

    all_names = ["const"] + list(feature_names)
    coef_series = pd.Series(coefs_all, index=all_names)
    ci_df = pd.DataFrame({
        "ci_lower": coefs_all - 1.96 * se_all,
        "ci_upper": coefs_all + 1.96 * se_all,
    }, index=all_names)

    return coef_series, ci_df


def engagement_model(person: pd.DataFrame) -> dict[str, Any]:
    """Node-level logit predicting messaging engagement from node attributes.

    Outcome: ``has_messaged`` (whether the network owner exchanged at least one
    message with this connection). If the column is absent but ``msgs_total``
    is present, it is derived as ``msgs_total > 0``.

    This model is NON-CIRCULAR: the outcome is *observed messaging behaviour*,
    not tie existence. Being a connection does not determine whether you were
    messaged; the predictor variables (industry, seniority, etc.) are attributes
    that exist regardless of messaging.

    Contrast with regressing tie-existence on shared affiliation, which is
    tautological because the predictor defines the outcome.

    Predictors
    ----------
    - ``industry``: top-5 categories + "Other" (one-hot, most common as baseline).
    - ``function``: top-5 categories + "Other" (one-hot).
    - ``seniority``: top-6 categories (one-hot).
    - ``tenure_days``: z-score standardised (continuous).
    - ``invite_incoming``: 1 if invite direction is INCOMING, else 0.

    **NOTE: ``is_cmc`` is intentionally excluded.** In networks with a CMC cluster,
    ``is_cmc_affiliated(Company)`` and the ``ind_Campus / Claremont`` industry dummy
    are nearly perfectly collinear (both are 1 for the same people). Including both
    produces absurd, unstable coefficients (e.g. OR 2.5e10 vs 1e-10) via a singular
    Fisher information matrix. The industry dummy already captures CMC-affiliation,
    so ``is_cmc`` is redundant and removed.

    Fit strategy
    ------------
    L2-penalised ridge logistic regression via sklearn (``C=1.0``) is the **default
    and only fit method** — not a fallback. This guarantees finite, credible
    coefficients even when a category quasi-perfectly predicts the outcome
    (separation). Approximate Wald confidence intervals are derived from the
    ridge-penalised Fisher information matrix (see ``_fit_ridge_and_ci``).

    Quasi-separation flagging
    -------------------------
    Any predictor whose |log-odds| > 4 (OR > ~55) OR whose cell count < 5 is added
    to the ``quasi_separated_features`` list and flagged in the report as
    "directionally strong but imprecise". With ridge regularisation such extreme
    values are unusual; when they do appear they signal a very small or imbalanced
    cell and the OR should not be over-interpreted.

    Parameters
    ----------
    person:
        Person table. Rows with ``is_connection == False`` are excluded.

    Returns
    -------
    dict with keys:

    - ``odds_ratios``             — ``pd.Series`` of ``exp(coef)`` (includes const).
    - ``conf_int``                — ``pd.DataFrame`` with ``ci_lower`` / ``ci_upper``
      on the log-odds scale; exponentiate for OR scale.
    - ``n``                       — int, number of rows in the fitted sample.
    - ``base_rate``               — float, fraction of rows where ``has_messaged == 1``.
    - ``result``                  — ``None`` (sklearn has no statsmodels result object).
    - ``feature_names``           — list of predictor names (excluding const).
    - ``quasi_separated_features``— list of feature names flagged as imprecise.
    - ``note``                    — str, fit method note or error message.
    """
    _empty: dict[str, Any] = {
        "odds_ratios": pd.Series(dtype=float),
        "conf_int": pd.DataFrame(),
        "n": 0,
        "base_rate": float("nan"),
        "result": None,
        "feature_names": [],
        "quasi_separated_features": [],
        "note": "insufficient data",
    }

    # --- Filter to connections -----------------------------------------------
    conn = person.copy()
    if "is_connection" in conn.columns:
        conn = conn[conn["is_connection"].astype(bool)].copy()

    # --- Derive outcome -------------------------------------------------------
    if "has_messaged" not in conn.columns:
        if "msgs_total" in conn.columns:
            conn["has_messaged"] = conn["msgs_total"] > 0
        else:
            return {**_empty, "note": "no has_messaged or msgs_total column"}

    conn = conn.dropna(subset=["has_messaged"]).reset_index(drop=True)
    y = conn["has_messaged"].astype(int)

    if y.nunique() < 2:
        return {**_empty, "note": "outcome has no variation (all 0 or all 1)"}
    if len(y) < 5:
        return {**_empty, "note": "too few rows to fit model (< 5)"}

    base_rate = float(y.mean())
    n = len(y)

    feature_parts: list[pd.DataFrame] = []
    # cell_counts[col] = number of rows where that dummy column == 1.
    # Used to flag small-cell estimates as quasi-separated.
    cell_counts: dict[str, int] = {}

    # --- Industry: top-5 + Other (one-hot, drop most common baseline) ---------
    if "industry" in conn.columns:
        ind = conn["industry"].fillna("Other").astype(str)
        ind = ind.where(
            ~ind.str.strip().str.lower().isin({"", "unknown"}), other="Other"
        )
        top_cats = ind.value_counts().head(5).index.tolist()
        ind_c = ind.where(ind.isin(top_cats), other="Other")
        baseline = ind_c.value_counts().index[0]
        dummies = pd.get_dummies(ind_c, prefix="ind", dtype=float)
        dummies = dummies.drop(columns=[f"ind_{baseline}"], errors="ignore")
        if dummies.shape[1] > 0:
            for col in dummies.columns:
                cell_counts[col] = int(dummies[col].sum())
            feature_parts.append(dummies.reset_index(drop=True))

    # --- Function: top-5 + Other (one-hot) ------------------------------------
    if "function" in conn.columns:
        fn = conn["function"].fillna("Other").astype(str)
        fn = fn.where(
            ~fn.str.strip().str.lower().isin({"", "unknown"}), other="Other"
        )
        top_cats = fn.value_counts().head(5).index.tolist()
        fn_c = fn.where(fn.isin(top_cats), other="Other")
        baseline = fn_c.value_counts().index[0]
        dummies = pd.get_dummies(fn_c, prefix="fn", dtype=float)
        dummies = dummies.drop(columns=[f"fn_{baseline}"], errors="ignore")
        if dummies.shape[1] > 0:
            for col in dummies.columns:
                cell_counts[col] = int(dummies[col].sum())
            feature_parts.append(dummies.reset_index(drop=True))

    # --- Seniority: top-6 (one-hot) ------------------------------------------
    if "seniority" in conn.columns:
        sen = conn["seniority"].fillna("Unknown").astype(str)
        top_cats = sen.value_counts().head(6).index.tolist()
        sen_c = sen.where(sen.isin(top_cats), other="Other")
        baseline = sen_c.value_counts().index[0]
        dummies = pd.get_dummies(sen_c, prefix="sen", dtype=float)
        dummies = dummies.drop(columns=[f"sen_{baseline}"], errors="ignore")
        if dummies.shape[1] > 0:
            for col in dummies.columns:
                cell_counts[col] = int(dummies[col].sum())
            feature_parts.append(dummies.reset_index(drop=True))

    # --- Tenure days: z-score standardised ------------------------------------
    if "tenure_days" in conn.columns:
        td = conn["tenure_days"].fillna(0).astype(float)
        mu_td, sd_td = float(td.mean()), float(td.std(ddof=1))
        tenure_std = (
            ((td - mu_td) / sd_td).values if sd_td > 0 else np.zeros(len(td))
        )
        feature_parts.append(pd.DataFrame({"tenure_std": tenure_std}))

    # NOTE: is_cmc is intentionally EXCLUDED — it is nearly perfectly collinear
    # with the 'Campus / Claremont' industry dummy (both are 1 for CMC-affiliated
    # people). Including both causes singular Fisher information and absurd
    # unstable coefficients (one extreme positive, one extreme negative).
    # The industry dummy already captures this signal.

    # --- invite_direction: INCOMING=1, else 0 ---------------------------------
    if "invite_direction" in conn.columns:
        invite_in = (conn["invite_direction"] == "INCOMING").astype(float)
        cell_counts["invite_incoming"] = int(invite_in.sum())
        feature_parts.append(pd.DataFrame({"invite_incoming": invite_in.values}))

    if not feature_parts:
        return {**_empty, "note": "no usable predictor columns available"}

    X = pd.concat(feature_parts, axis=1)
    # Drop zero-variance columns (carry no information)
    zero_var = [c for c in X.columns if X[c].std(ddof=0) == 0]
    X = X.drop(columns=zero_var)
    feature_names = list(X.columns)

    if not feature_names:
        return {**_empty, "note": "all features have zero variance after encoding"}

    y_vals = y.values.astype(float)
    X_arr = X.values.astype(float)

    # --- Primary (and only) fit: sklearn L2 ridge — always stable ------------
    try:
        coef_series, ci_df = _fit_ridge_and_ci(y_vals, X_arr, feature_names, C=1.0)
    except Exception as exc:
        return {**_empty, "note": f"ridge fit failed: {exc}"}

    # --- Detect quasi-separated features -------------------------------------
    quasi_separated: list[str] = []
    for feat in feature_names:
        flagged = False
        coef_val = float(coef_series.get(feat, 0.0))
        if abs(coef_val) > _QS_COEF_THRESHOLD:
            flagged = True
        cc = cell_counts.get(feat)
        if cc is not None and cc < _QS_CELL_MIN:
            flagged = True
        if flagged:
            quasi_separated.append(feat)

    return {
        "odds_ratios": np.exp(coef_series),
        "conf_int": ci_df,
        "n": n,
        "base_rate": base_rate,
        "result": None,  # sklearn fit; no statsmodels result object
        "feature_names": feature_names,
        "quasi_separated_features": quasi_separated,
        "note": "L2-ridge logistic regression (sklearn C=1.0); CIs from penalised Fisher information",
    }


# ---------------------------------------------------------------------------
# 4. Seniority assortativity with permutation null
# ---------------------------------------------------------------------------

def _build_affiliation_graph(person: pd.DataFrame, attr: str) -> nx.Graph:
    """Build a co-affiliation graph with node attribute ``attr`` set.

    Nodes = people (``node_id``).  Edges connect people sharing the same
    non-empty ``Company`` or ``industry`` (groups > 100 are skipped to avoid
    trivially dense cliques). Edge-forming attributes are Company/industry only;
    ``attr`` (e.g. seniority) is assigned as a node attribute so assortativity
    on it is a genuine test of structure vs. an independent attribute.
    """
    G = nx.Graph()
    _bad = {"", "Unknown", "unknown", "Other", "Self-Employed", "Freelance",
            "Self Employed"}

    id_col = "node_id" if "node_id" in person.columns else None

    for idx, row in person.iterrows():
        nid = str(row[id_col]) if id_col else str(idx)
        attr_val = str(row.get(attr, "") or "")
        G.add_node(nid, **{attr: attr_val})

    node_ids = (
        person[id_col].astype(str).tolist()
        if id_col
        else [str(i) for i in person.index]
    )

    for col in ("Company", "industry"):
        if col not in person.columns:
            continue
        groups: dict[str, list[str]] = {}
        for nid, val in zip(node_ids, person[col].tolist()):
            v = str(val or "").strip()
            if v in _bad:
                continue
            groups.setdefault(v, []).append(nid)
        for members in groups.values():
            if len(members) < 2 or len(members) > 100:
                continue
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    G.add_edge(members[i], members[j])

    return G


def homophily_permutation(
    graph_or_person,
    attr: str = "seniority",
    n_perm: int = 200,
    seed: int = 42,
) -> tuple[float | None, float]:
    """Attribute assortativity on ``attr`` with a label-permutation null p-value.

    Genuine homophily test: ``attr`` must NOT be one of the edge-forming
    attributes (Company, industry).  Using seniority satisfies this because
    graph edges are inferred from shared companies/industries, not seniority.

    The permutation shuffles node labels for ``attr`` across the graph (edges
    unchanged) and recomputes the assortativity coefficient. The p-value is the
    proportion of permuted coefficients >= observed (one-sided, right tail),
    using the standard (+1)/(n_perm+1) correction to bound away from 0.

    Parameters
    ----------
    graph_or_person:
        Either a ``networkx.Graph`` with ``attr`` node attributes, OR a person
        ``DataFrame`` from which a co-affiliation graph is built internally.
    attr:
        Node attribute to test (default ``"seniority"``).
    n_perm:
        Number of permutations (capped at 200 for runtime <= ~25 s).
    seed:
        Random seed.

    Returns
    -------
    ``(observed, pvalue)`` — ``observed`` is the attribute assortativity
    coefficient (None if undefined); ``pvalue`` is in [0, 1].
    """
    n_perm = min(n_perm, 200)

    if isinstance(graph_or_person, pd.DataFrame):
        G = _build_affiliation_graph(graph_or_person, attr)
    else:
        G = graph_or_person

    if G.number_of_edges() == 0:
        return (None, float("nan"))

    # Observed assortativity
    try:
        observed = nx.attribute_assortativity_coefficient(G, attr)
        if observed is None or (isinstance(observed, float) and np.isnan(observed)):
            return (None, float("nan"))
    except Exception:
        return (None, float("nan"))

    observed = float(observed)

    # Permutation null
    rng = np.random.default_rng(seed)
    nodes = list(G.nodes)
    # Save original attribute values
    attr_vals_orig = [G.nodes[n].get(attr, "") for n in nodes]

    perm_coefs: list[float] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(n_perm):
            shuffled = rng.permutation(attr_vals_orig).tolist()
            for n, v in zip(nodes, shuffled):
                G.nodes[n][attr] = v
            try:
                c = nx.attribute_assortativity_coefficient(G, attr)
                if c is not None and not np.isnan(float(c)):
                    perm_coefs.append(float(c))
            except Exception:
                pass

    # Restore original attributes
    for n, v in zip(nodes, attr_vals_orig):
        G.nodes[n][attr] = v

    if not perm_coefs:
        return (observed, float("nan"))

    pvalue = float(
        (np.sum(np.array(perm_coefs) >= observed) + 1) / (n_perm + 1)
    )
    return (observed, pvalue)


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
    ax.set_title("Monthly new connections (red = burst month, z >= 2)")
    ax.set_xlabel("Month")
    ax.set_ylabel("New connections")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    _close(fig)


def _plot_invitations(inv_dyn: dict, path: Path) -> None:
    """Bar chart of invitation direction totals."""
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


def _plot_engagement_odds(eng_result: dict, path: Path) -> None:
    """Forest plot of engagement model odds ratios with 95 % CIs."""
    or_series: pd.Series = (
        eng_result.get("odds_ratios", pd.Series(dtype=float))
        if eng_result else pd.Series(dtype=float)
    )
    if or_series.empty:
        return
    ci: pd.DataFrame = eng_result.get("conf_int", pd.DataFrame())

    # Drop intercept for display
    mask = or_series.index != "const"
    or_plot = or_series[mask]
    if or_plot.empty:
        return

    fig, ax = plt.subplots(figsize=(8, max(3, len(or_plot) * 0.55 + 1.5)))
    y_pos = list(range(len(or_plot)))
    ax.barh(y_pos, or_plot.values, color="#4575b4", alpha=0.7, height=0.5)

    if not ci.empty:
        ci_plot = ci[mask] if hasattr(ci, "__len__") and len(ci) > 0 else ci
        for i, feat in enumerate(or_plot.index):
            if feat in ci_plot.index:
                lo = np.exp(float(ci_plot.loc[feat, "ci_lower"]))
                hi = np.exp(float(ci_plot.loc[feat, "ci_upper"]))
                ax.plot([lo, hi], [i, i], color="#d73027", linewidth=2, zorder=5)

    ax.axvline(1.0, color="black", linewidth=0.8, linestyle="--", label="OR = 1")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(or_plot.index.tolist(), fontsize=8)
    ax.set_xlabel("Odds ratio (log scale)")
    ax.set_xscale("log")
    ax.set_title("Engagement model: odds ratios with 95 % CI\n"
                 "(outcome: has_messaged; non-circular — behavior, not affiliation)")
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
    eng_result: dict | None,
    homophily_obs: float | None,
    homophily_pv: float,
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
        "any direction of influence between variables. Read every number through "
        "that lens.\n"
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
                f"({first_month} to {last_month}), reaching **{final_cum}** total.\n"
            )
        png = artifact_paths.get("accumulation")
        if png:
            L.append(f"![Accumulation curve]({png.name})\n")
    else:
        L.append("No dated connections available for temporal analysis.\n")

    if not growth_df.empty:
        L.append("\n### Growth rate\n")
        mean_gr = growth_df["growth_rate"].dropna().mean()
        if not np.isnan(mean_gr):
            L.append(f"Average month-over-month growth rate: **{mean_gr:.1%}**.\n")
        png = artifact_paths.get("growth")
        if png:
            L.append(f"![Monthly connections]({png.name})\n")

    if not bursts_df.empty:
        burst_months = bursts_df[bursts_df["is_burst"]]
        L.append("\n### Burst months (z >= 2)\n")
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
    if not np.isnan(ratio):
        L.append(
            f"Incoming invitations: **{inc}**  |  "
            f"Outgoing invitations: **{out}**  |  "
            f"Outgoing-to-incoming ratio: **{ratio:.2f}**\n"
        )
    else:
        L.append(f"Incoming: **{inc}**  |  Outgoing: **{out}**\n")
    png = artifact_paths.get("invitations")
    if png and (inc + out > 0):
        L.append(f"![Invitations]({png.name})\n")

    # ---- Engagement model --------------------------------------------------
    L.append("\n## 3. Node-level engagement model\n")
    L.append(
        "**Design:** this model is NON-CIRCULAR. The outcome (`has_messaged`) is "
        "*observed messaging behaviour* — whether the owner actually exchanged "
        "messages with a given connection. This is independent of how the connection "
        "was made and is not defined by any predictor variable. Contrast this with "
        "the tautological approach of regressing tie-existence on shared affiliation "
        "(excluded; see LIMITATIONS).\n"
    )
    L.append(
        "**Predictors:** industry (top-5 + Other, one-hot), function (top-5 + Other, "
        "one-hot), seniority (one-hot), tenure days (z-score standardised), "
        "invite direction (INCOMING = 1). "
        "``is_cmc`` is excluded because it is collinear with the "
        "``ind_Campus / Claremont`` industry dummy; see LIMITATIONS.\n"
    )
    L.append(
        "**Fit:** L2-ridge logistic regression (sklearn, C=1.0). "
        "CIs are approximate Wald intervals from the ridge-penalised Fisher "
        "information. Predictors marked `[imprecise]` have |log-odds| > 4 or "
        "cell n < 5 and should be interpreted with extra caution.\n"
    )

    _eng_or = eng_result.get("odds_ratios", pd.Series(dtype=float)) if eng_result else pd.Series(dtype=float)
    if eng_result and not _eng_or.empty:
        eng_n = eng_result.get("n", 0)
        base_rate_val = eng_result.get("base_rate", float("nan"))
        note = eng_result.get("note", "")
        qs_feats = set(eng_result.get("quasi_separated_features", []))

        L.append(
            f"**Sample:** {eng_n} connections.  "
            f"**Base rate** (has_messaged): **{base_rate_val:.1%}**.\n"
        )
        if note:
            L.append(f"*Model note:* {note}\n")

        or_series = eng_result["odds_ratios"]
        ci = eng_result.get("conf_int", pd.DataFrame())
        mask = or_series.index != "const"
        or_feats = or_series[mask]

        L.append("\n### Odds ratios (engagement model)\n")
        L.append(
            "OR > 1 means the attribute is associated with a *higher* probability "
            "of the owner having messaged that connection. This is an observed "
            "association; no directionality or intervention effect is implied.\n"
        )
        if qs_feats:
            L.append(
                f"*Imprecise estimates (`[imprecise]`): {', '.join(sorted(qs_feats))}. "
                "These features have |log-odds| > 4 or cell n < 5 — the odds ratio "
                "is directionally informative but numerically imprecise.*\n"
            )
        L.append("\n| Feature | Odds ratio | 95 % CI (OR scale) | Note |\n|---|---|---|---|")
        for feat in or_feats.index:
            or_val = float(or_feats[feat])
            if not ci.empty and feat in ci.index:
                lo_or = np.exp(float(ci.loc[feat, "ci_lower"]))
                hi_or = np.exp(float(ci.loc[feat, "ci_upper"]))
                ci_str = f"[{lo_or:.2f}, {hi_or:.2f}]"
            else:
                ci_str = "unavailable"
            flag = "[imprecise]" if feat in qs_feats else ""
            L.append(f"| {feat} | {or_val:.3f} | {ci_str} | {flag} |")
        L.append("")

        png = artifact_paths.get("engagement_odds")
        if png:
            L.append(f"![Engagement model odds ratios]({png.name})\n")
    else:
        note = eng_result.get("note", "unknown") if eng_result else "no result"
        L.append(
            f"The engagement model could not be fit: *{note}*. "
            "This is typically due to insufficient variation in ``has_messaged`` "
            "(e.g. the owner has messaged very few or all connections).\n"
        )

    # ---- Seniority assortativity -------------------------------------------
    L.append("\n## 4. Seniority assortativity\n")
    L.append(
        "Assortativity on ``seniority`` is a **non-tautological** homophily "
        "measure because seniority is NOT used to build graph edges "
        "(edges are inferred from shared Company or industry). A positive "
        "assortativity coefficient means that similarly senior people tend to "
        "be connected more than chance would predict — though this association "
        "could reflect career stage, shared companies, or unmeasured confounders.\n"
    )
    if homophily_obs is not None and not np.isnan(float(homophily_obs)):
        pv_str = (
            f"**{float(homophily_pv):.3f}**"
            if not np.isnan(float(homophily_pv))
            else "unavailable"
        )
        L.append(
            f"Observed seniority assortativity: **{float(homophily_obs):.4f}**  |  "
            f"Label-permutation p-value: {pv_str}\n"
        )
        L.append(
            "The permutation p-value is the fraction of randomly re-labelled "
            "attribute assignments that produced an equal or higher assortativity. "
            "This is a heuristic — see LIMITATIONS.\n"
        )
    else:
        L.append(
            "Seniority assortativity could not be computed "
            "(no graph edges or insufficient attribute variation).\n"
        )

    # ---- LIMITATIONS -------------------------------------------------------
    L.append("\n## LIMITATIONS\n")
    L.append(
        "The following limitations apply to every finding in this report and "
        "must be considered before drawing any conclusions:\n"
    )
    L.append(
        "1. **Tautological dyadic homophily excluded.** A previous version of "
        "this analysis regressed tie-existence on ``same_company`` / "
        "``same_industry`` features. This is circular: those features are "
        "defined by whether two people share a company or industry, which is "
        "exactly what the 'tie' outcome captured. Any non-zero coefficient "
        "is guaranteed by construction and carries no empirical content. "
        "That analysis has been removed and replaced by the non-circular "
        "node-level engagement model above.\n"
    )
    L.append(
        "2. **Collinear predictor excluded (is_cmc).** The ``is_cmc`` flag "
        "(1 if Company is CMC-affiliated) is nearly perfectly collinear with "
        "the ``ind_Campus / Claremont`` industry dummy — both are 1 for the "
        "same people. Including both produces a singular Fisher information "
        "matrix, inflating one coefficient to extreme positive values and the "
        "other to extreme negative values (e.g. OR ≈ 2.5e10 vs ≈ 0). "
        "``is_cmc`` has been removed; the industry dummy captures the same "
        "signal without redundancy.\n"
    )
    L.append(
        "3. **Small messaged-N.** The ``has_messaged`` outcome depends on the "
        "owner having exchanged messages with their connections. In many "
        "LinkedIn exports, this count is low (often < 20 %), which reduces "
        "statistical power for the engagement model and makes precise odds "
        "ratio estimates difficult. Interpret with caution, especially for "
        "rare categories. Features flagged `[imprecise]` have cell n < 5 or "
        "|log-odds| > 4 and are especially unreliable.\n"
    )
    L.append(
        "4. **Observational data — association, not causation.** All associations "
        "reported here are correlational and cross-sectional. No directional "
        "relationship between any variables can be established from these "
        "methods. The findings describe patterns in a single network snapshot; "
        "nothing about mechanism or intervention is implied.\n"
    )
    L.append(
        "5. **Non-independence of observations.** Connections share a single "
        "network owner, so rows are not statistically independent. Standard "
        "errors are likely anti-conservative (too small). The permutation p-value "
        "for assortativity is also a heuristic because it permutes labels "
        "rather than graph structure.\n"
    )
    L.append(
        "6. **Selection bias.** The connections export reflects who the owner "
        "chose to connect with and who chose to connect with them. It is not "
        "a random sample of any population. Patterns may reflect platform "
        "usage, career stage, or other unmeasured factors.\n"
    )
    L.append(
        "7. **Attribute quality.** Industry, function, and seniority labels "
        "are inferred from job titles and company names using keyword rules. "
        "Classification errors may attenuate or inflate estimates.\n"
    )

    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run(
    person: pd.DataFrame,
    exp: Any,
    reports_dir: Path | str,
    n_perm: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the full econometric analysis and write outputs to ``reports_dir``.

    Parameters
    ----------
    person:
        Unified person table. Required columns: ``node_id``, ``connected_on``,
        ``industry``, ``function``, ``seniority``, ``Company``,
        ``invite_direction``, ``is_connection``, ``has_messaged`` (or
        ``msgs_total``), ``tenure_days``.
    exp:
        Export object; only ``exp.invitations`` is accessed (may be empty).
    reports_dir:
        Directory where charts and the report are written. Created if absent.
    n_perm:
        Number of label permutations for the seniority assortativity test
        (capped at 200 internally).
    seed:
        Random seed.

    Returns
    -------
    dict with keys ``report_path``, ``engagement_result``,
    ``homophily_observed``, ``homophily_pvalue``.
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

    # 3. Node-level engagement model (non-circular)
    eng_result = engagement_model(person)

    # 4. Seniority assortativity with permutation null
    homophily_obs, homophily_pv = homophily_permutation(
        person, attr="seniority", n_perm=n_perm, seed=seed
    )

    # 5. Charts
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

    odds_path = reports_dir / "econ_engagement_odds.png"
    _plot_engagement_odds(eng_result, odds_path)
    if odds_path.exists():
        artifact_paths["engagement_odds"] = odds_path

    # 6. Report
    report_path = reports_dir / "econ_report.md"
    _write_report(
        report_path,
        person,
        accu,
        growth_df,
        bursts_df,
        inv_dyn,
        eng_result,
        homophily_obs,
        homophily_pv,
        artifact_paths,
    )

    return {
        "report_path": report_path,
        "engagement_result": eng_result,
        "homophily_observed": homophily_obs,
        "homophily_pvalue": homophily_pv,
    }
