"""
visualize.py
============
Generate the figures referenced in the LaTeX report.

Run after analysis.py (or standalone; it re-fits the needed models).

Outputs (figures/):
    fig_recession_shrinkage.png
    fig_period_split.png
    fig_diagnostics.png
    fig_timeseries.png
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm

from analysis import (
    CHANNELS, CUTOFF, DATA_PATH,
    sequential_channel_models, interacted_model,
)

FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

# Aesthetic defaults
sns.set_context("paper", font_scale=1.0)
sns.set_style("whitegrid", {"axes.edgecolor": "0.3"})
plt.rcParams.update({
    "font.family":      "serif",
    "axes.titlesize":   11,
    "axes.labelsize":   10,
    "xtick.labelsize":  9,
    "ytick.labelsize":  9,
    "legend.fontsize":  9,
    "figure.dpi":       120,
})

C_PRIMARY = "#264653"
C_ACCENT  = "#e76f51"


# ---------- figures ----------

def fig_recession_shrinkage(seq_summary: pd.DataFrame):
    """Forest plot of the recession coefficient as channels accumulate."""
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(seq_summary))
    coefs = seq_summary["coef"].values
    ci = 1.96 * seq_summary["se"].values

    ax.errorbar(x, coefs, yerr=ci, fmt="o", color=C_PRIMARY,
                ecolor=C_PRIMARY, capsize=5, elinewidth=1.2, markersize=6)
    ax.axhline(0, color="0.4", linestyle=":", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(seq_summary["model"], rotation=22, ha="right")
    ax.set_ylabel(r"Coefficient on $\mathrm{NBER}_t$")
    ax.set_title("Recession-coefficient shrinkage as channels are added\n"
                 "(95% HC3 CIs)")
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_recession_shrinkage.png"),
                dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_period_split(fit_full):
    """Pre-2015 vs post-2015 recession coefficient with 95% CIs."""
    rec     = fit_full.params["nber_recession"]
    diff    = fit_full.params["rec_x_post"]
    rec_post = rec + diff

    # SE of (rec + rec_x_post) by delta method
    cov     = fit_full.cov_params()
    v_rec   = cov.loc["nber_recession", "nber_recession"]
    v_diff  = cov.loc["rec_x_post", "rec_x_post"]
    c_rd    = cov.loc["nber_recession", "rec_x_post"]
    se_pre  = np.sqrt(v_rec)
    se_post = np.sqrt(v_rec + v_diff + 2 * c_rd)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.errorbar([0, 1], [rec, rec_post],
                yerr=[1.96 * se_pre, 1.96 * se_post],
                fmt="o", markersize=8, color=C_PRIMARY,
                capsize=7, elinewidth=1.5)
    ax.axhline(0, color="0.4", linestyle=":", linewidth=0.8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Pre-2015\n(GFC era)", "Post-2015\n(COVID era)"])
    ax.set_ylabel(r"Effect of $\mathrm{NBER}_t$ on monthly GLD return")
    ax.set_title("Period-specific recession effect\n(channel-adjusted, full model)")
    ax.set_xlim(-0.5, 1.5)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_period_split.png"),
                dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_diagnostics(fit_full):
    """4-panel residual diagnostics."""
    resid  = fit_full.resid
    fitted = fit_full.fittedvalues

    fig, axes = plt.subplots(2, 2, figsize=(9, 7))

    # Residuals vs fitted
    axes[0, 0].scatter(fitted, resid, alpha=0.55, s=18, color=C_PRIMARY)
    axes[0, 0].axhline(0, color="0.4", ls=":")
    axes[0, 0].set_xlabel("Fitted")
    axes[0, 0].set_ylabel("Residual")
    axes[0, 0].set_title("Residuals vs. fitted")

    # Normal Q-Q
    sm.qqplot(resid, line="45", fit=True, ax=axes[0, 1],
              markerfacecolor=C_PRIMARY, markeredgecolor=C_PRIMARY,
              alpha=0.55, markersize=4)
    axes[0, 1].set_title("Normal Q-Q")

    # Residuals over time
    axes[1, 0].plot(resid.index, resid.values, lw=0.7, color=C_PRIMARY)
    axes[1, 0].axhline(0, color="0.4", ls=":")
    axes[1, 0].set_xlabel("Date")
    axes[1, 0].set_ylabel("Residual")
    axes[1, 0].set_title("Residuals over time")

    # Scale-location
    std = resid / resid.std()
    axes[1, 1].scatter(fitted, np.sqrt(np.abs(std)),
                       alpha=0.55, s=18, color=C_PRIMARY)
    axes[1, 1].set_xlabel("Fitted")
    axes[1, 1].set_ylabel(r"$\sqrt{|\mathrm{Std.\ residuals}|}$")
    axes[1, 1].set_title("Scale-location")

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_diagnostics.png"),
                dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_timeseries(df: pd.DataFrame):
    """Monthly GLD log returns with NBER recession bars."""
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(df.index, df["gld_ret"] * 100, lw=0.8, color=C_PRIMARY)

    # Recession bars
    rec = df["nber_recession"]
    in_rec, start = False, None
    for d, v in rec.items():
        if v == 1 and not in_rec:
            start = d; in_rec = True
        elif v == 0 and in_rec:
            ax.axvspan(start, d, color=C_ACCENT, alpha=0.22)
            in_rec = False
    if in_rec:
        ax.axvspan(start, df.index[-1], color=C_ACCENT, alpha=0.22)

    ax.axhline(0, color="0.4", ls=":", lw=0.6)
    ax.set_ylabel("GLD monthly return (%)")
    ax.set_title("Monthly GLD log returns, with NBER recessions shaded")
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_timeseries.png"),
                dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------- main ----------

def main():
    df = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)

    print("Fitting models for figures...")
    _, seq_summary = sequential_channel_models(df)
    fit_full, _, _, _, _ = interacted_model(df)

    print("Generating fig_recession_shrinkage.png ...")
    fig_recession_shrinkage(seq_summary)

    print("Generating fig_period_split.png ...")
    fig_period_split(fit_full)

    print("Generating fig_diagnostics.png ...")
    fig_diagnostics(fit_full)

    print("Generating fig_timeseries.png ...")
    fig_timeseries(df)

    print(f"\nAll figures saved to {FIG_DIR}/")


if __name__ == "__main__":
    main()
