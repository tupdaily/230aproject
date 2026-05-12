"""
analysis.py
===========
Channel-decomposition regression analysis. All models fit by OLS with HC3
heteroskedasticity-robust standard errors (statsmodels).

Workflow:
    1. Sequential channel-addition models (baseline -> +real-rate -> ... -> full).
       Documents how the recession coefficient shrinks as channels are absorbed.
    2. Full period-interacted model with mid-2015 cutoff.
       Tests whether the recession premium and channel mix differ between
       the GFC and COVID episodes.
    3. F-tests on three hypotheses of interest.
    4. Residual diagnostics: Breusch-Pagan, Durbin-Watson, VIF, influence.
    5. Robustness checks: alternative recession indicator, drop COVID shock,
       alternative cutoffs.

Run:
    python analysis.py
"""
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import (
    variance_inflation_factor, OLSInfluence
)
from statsmodels.stats.stattools import durbin_watson

DATA_PATH = "data/analysis_data.csv"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Channel groups, each motivated by a distinct economic mechanism
CHANNELS = {
    "real_rate":      ["d_tips_10y"],
    "inflation_exp":  ["d_breakeven_5y"],
    "dollar":         ["twd_ret"],
    "flight_safety":  ["d_vix", "sp500_ret"],
    "credit":         ["d_credit_spread"],
    "macro_controls": ["wti_ret", "d_fed_funds", "d_slope", "d_sentiment"],
}

CUTOFF = "2015-07-01"   # mid-2015 — Fed liftoff from ZIRP


def fit_ols_hc3(df: pd.DataFrame, y: str, x: list) -> sm.regression.linear_model.RegressionResultsWrapper:
    """Fit OLS with HC3 robust standard errors."""
    X = sm.add_constant(df[x], has_constant="add")
    return sm.OLS(df[y], X).fit(cov_type="HC3")


def _summary_row(label: str, fit, key_var: str = "nber_recession") -> dict:
    return {
        "model":      label,
        "coef":       fit.params.get(key_var, np.nan),
        "se":         fit.bse.get(key_var, np.nan),
        "p_value":    fit.pvalues.get(key_var, np.nan),
        "r2_adj":     fit.rsquared_adj,
        "n":          int(fit.nobs),
        "k_params":   len(fit.params),
    }


# ---------- sequential models ----------

def sequential_channel_models(df: pd.DataFrame):
    """Add channel groups one at a time; track the recession coefficient."""
    rows, models = [], {}
    x_cum = ["nber_recession"]

    fit = fit_ols_hc3(df, "gld_ret", x_cum)
    models["M0_recession_only"] = fit
    rows.append(_summary_row("M0: recession only", fit))

    for name, vars_ in CHANNELS.items():
        x_cum = x_cum + vars_
        fit = fit_ols_hc3(df, "gld_ret", x_cum)
        models[f"M_{name}"] = fit
        rows.append(_summary_row(f"M: +{name}", fit))

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(RESULTS_DIR, "sequential_models.csv"), index=False)
    return models, summary


# ---------- full interacted model ----------

def interacted_model(df: pd.DataFrame):
    """
    Fit:  y_t = a + a'*D + g*Rec + d*(D*Rec)
                + X_t*beta + (D*X_t)*beta' + eps_t
    """
    df = df.copy()
    df["post"] = (df.index >= CUTOFF).astype(int)
    df["rec_x_post"] = df["nber_recession"] * df["post"]

    channel_vars = [v for vs in CHANNELS.values() for v in vs]
    channel_x_post = []
    for c in channel_vars:
        col = f"{c}_x_post"
        df[col] = df[c] * df["post"]
        channel_x_post.append(col)

    x_full = (
        ["nber_recession", "post", "rec_x_post"]
        + channel_vars + channel_x_post
    )
    fit_full = fit_ols_hc3(df, "gld_ret", x_full)

    # reduced model (no period interactions) for descriptive comparison
    x_red = ["nber_recession", "post"] + channel_vars
    fit_red = fit_ols_hc3(df, "gld_ret", x_red)

    # save coefficient tables
    pd.DataFrame({
        "coef":     fit_full.params,
        "hc3_se":   fit_full.bse,
        "t":        fit_full.tvalues,
        "p_value":  fit_full.pvalues,
        "ci_lo":    fit_full.conf_int()[0],
        "ci_hi":    fit_full.conf_int()[1],
    }).to_csv(os.path.join(RESULTS_DIR, "full_model_coefs.csv"))

    with open(os.path.join(RESULTS_DIR, "full_model_summary.txt"), "w") as f:
        f.write(fit_full.summary().as_text())

    return fit_full, fit_red, df, channel_vars, channel_x_post


# ---------- F-tests ----------

def f_tests(fit_full, channel_x_post: list) -> pd.DataFrame:
    """Robust Wald (F) tests on hypotheses of interest."""
    tests = {}
    tests["H1_recession_differs_by_period"] = fit_full.f_test("rec_x_post = 0")
    tests["H2_channels_differ_by_period"]   = fit_full.f_test(
        [f"{c} = 0" for c in channel_x_post]
    )
    tests["H3_any_difference_by_period"]    = fit_full.f_test(
        ["rec_x_post = 0"] + [f"{c} = 0" for c in channel_x_post]
    )

    rows = []
    for name, t in tests.items():
        rows.append({
            "test":    name,
            "F_stat":  float(np.squeeze(t.statistic)),
            "df_num":  int(t.df_num),
            "df_den":  int(t.df_denom),
            "p_value": float(t.pvalue),
        })
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RESULTS_DIR, "f_tests.csv"), index=False)
    return out


# ---------- diagnostics ----------

def diagnostics(fit_full, df_aug: pd.DataFrame, x_cols: list) -> dict:
    """Standard regression diagnostics on the full model."""
    resid  = fit_full.resid
    X      = sm.add_constant(df_aug[x_cols], has_constant="add")

    # Breusch-Pagan
    bp_stat, bp_p, _, _ = het_breuschpagan(resid, X)

    # Durbin-Watson
    dw = durbin_watson(resid)

    # VIF
    vifs = []
    for i, c in enumerate(X.columns):
        if c == "const":
            continue
        vifs.append({"variable": c, "VIF": variance_inflation_factor(X.values, i)})
    df_vif = pd.DataFrame(vifs).sort_values("VIF", ascending=False)
    df_vif.to_csv(os.path.join(RESULTS_DIR, "vif.csv"), index=False)

    # Influence (Cook's distance)
    infl = OLSInfluence(fit_full)
    cooks = infl.cooks_distance[0]
    df_inf = pd.DataFrame({"date": df_aug.index, "cooks_d": cooks})
    top5 = df_inf.nlargest(5, "cooks_d")
    top5.to_csv(os.path.join(RESULTS_DIR, "influential_obs.csv"), index=False)

    summary = {
        "n":           int(fit_full.nobs),
        "k_params":    len(fit_full.params),
        "r2_adj":      fit_full.rsquared_adj,
        "BP_stat":     bp_stat,
        "BP_p":        bp_p,
        "DW":          dw,
        "max_VIF":     df_vif["VIF"].max(),
        "max_cooks":   cooks.max(),
        "top_obs_date": str(top5.iloc[0]["date"])[:10],
    }
    pd.DataFrame([summary]).to_csv(
        os.path.join(RESULTS_DIR, "diagnostics.csv"), index=False
    )
    return summary


# ---------- robustness ----------

def robustness_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Re-fit final model under alternative specifications."""
    channel_vars = [v for vs in CHANNELS.values() for v in vs]
    rows = []

    # 1. Baseline (replicate for reference)
    df_b = df.copy()
    df_b["post"] = (df_b.index >= CUTOFF).astype(int)
    df_b["rec_x_post"] = df_b["nber_recession"] * df_b["post"]
    x = ["nber_recession", "post", "rec_x_post"] + channel_vars
    fit = fit_ols_hc3(df_b, "gld_ret", x)
    rows.append({
        "spec":             "baseline_cutoff_2015_USREC",
        "main_coef":        fit.params["nber_recession"],
        "interaction":      fit.params["rec_x_post"],
        "interaction_p":    fit.pvalues["rec_x_post"],
        "r2_adj":           fit.rsquared_adj,
        "n":                int(fit.nobs),
    })

    # 2. NY Fed continuous recession probability
    df_c = df.copy()
    df_c["post"] = (df_c.index >= CUTOFF).astype(int)
    df_c["ny_x_post"] = df_c["ny_fed_prob"] * df_c["post"]
    x = ["ny_fed_prob", "post", "ny_x_post"] + channel_vars
    fit = fit_ols_hc3(df_c, "gld_ret", x)
    rows.append({
        "spec":             "alt_indicator_NY_Fed_prob",
        "main_coef":        fit.params["ny_fed_prob"],
        "interaction":      fit.params["ny_x_post"],
        "interaction_p":    fit.pvalues["ny_x_post"],
        "r2_adj":           fit.rsquared_adj,
        "n":                int(fit.nobs),
    })

    # 3. Drop March 2020 (the liquidity-shock month when gold fell with everything).
    #    NB: dropping April as well leaves only one COVID-era recession month and
    #    makes rec_x_post near-collinear with nber_recession, so we drop only March.
    df_d = df.drop(df.loc["2020-03":"2020-03"].index).copy()
    df_d["post"] = (df_d.index >= CUTOFF).astype(int)
    df_d["rec_x_post"] = df_d["nber_recession"] * df_d["post"]
    x = ["nber_recession", "post", "rec_x_post"] + channel_vars
    fit = fit_ols_hc3(df_d, "gld_ret", x)
    rows.append({
        "spec":             "drop_2020_03",
        "main_coef":        fit.params["nber_recession"],
        "interaction":      fit.params["rec_x_post"],
        "interaction_p":    fit.pvalues["rec_x_post"],
        "r2_adj":           fit.rsquared_adj,
        "n":                int(fit.nobs),
    })

    # 4. Alternative cutoffs
    for year in [2014, 2016]:
        df_e = df.copy()
        df_e["post"] = (df_e.index >= f"{year}-07-01").astype(int)
        df_e["rec_x_post"] = df_e["nber_recession"] * df_e["post"]
        x = ["nber_recession", "post", "rec_x_post"] + channel_vars
        fit = fit_ols_hc3(df_e, "gld_ret", x)
        rows.append({
            "spec":             f"cutoff_{year}_07",
            "main_coef":        fit.params["nber_recession"],
            "interaction":      fit.params["rec_x_post"],
            "interaction_p":    fit.pvalues["rec_x_post"],
            "r2_adj":           fit.rsquared_adj,
            "n":                int(fit.nobs),
        })

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RESULTS_DIR, "robustness.csv"), index=False)
    return out


# ---------- Lasso variable selection (additional work) ----------

def lasso_selection(df: pd.DataFrame):
    """Lasso with CV penalty selection; refit OLS-HC3 on selected variables."""
    from sklearn.linear_model import LassoCV
    from sklearn.preprocessing import StandardScaler

    channel_vars = [v for vs in CHANNELS.values() for v in vs]
    feats = ["nber_recession"] + channel_vars
    X = df[feats].values
    y = df["gld_ret"].values

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    lasso = LassoCV(cv=10, random_state=0, max_iter=20000).fit(Xs, y)

    selected = [f for f, c in zip(feats, lasso.coef_) if abs(c) > 1e-8]
    if "nber_recession" not in selected:
        selected = ["nber_recession"] + selected   # force include for interpretability

    fit = fit_ols_hc3(df, "gld_ret", selected)
    pd.DataFrame({
        "selected_vars": selected,
        "alpha_cv":      [lasso.alpha_] * len(selected),
        "coef_postOLS":  fit.params[selected].values,
        "hc3_se":        fit.bse[selected].values,
        "p_value":       fit.pvalues[selected].values,
    }).to_csv(os.path.join(RESULTS_DIR, "lasso_postOLS.csv"), index=False)
    return fit, selected


# ---------- main ----------

def main():
    df = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)
    print(f"Loaded {len(df)} monthly observations: "
          f"{df.index.min().date()} to {df.index.max().date()}\n")

    print("=== Sequential channel models ===")
    _, seq_summary = sequential_channel_models(df)
    print(seq_summary.to_string(index=False))

    print("\n=== Full interacted model ===")
    fit_full, fit_red, df_aug, channel_vars, channel_x_post = interacted_model(df)
    print(fit_full.summary())

    print("\n=== F-tests ===")
    fdf = f_tests(fit_full, channel_x_post)
    print(fdf.to_string(index=False))

    print("\n=== Diagnostics ===")
    x_full = (["nber_recession", "post", "rec_x_post"]
              + channel_vars + channel_x_post)
    diag = diagnostics(fit_full, df_aug, x_full)
    for k, v in diag.items():
        print(f"  {k:>15s}: {v}")

    print("\n=== Robustness ===")
    rob = robustness_checks(df)
    print(rob.to_string(index=False))

    print("\n=== Lasso variable selection (post-OLS refit) ===")
    fit_lasso, selected = lasso_selection(df)
    print(f"Selected variables: {selected}")
    print(f"Post-Lasso OLS-HC3 recession coef: "
          f"{fit_lasso.params['nber_recession']:.4f} "
          f"(SE {fit_lasso.bse['nber_recession']:.4f})")


if __name__ == "__main__":
    main()
