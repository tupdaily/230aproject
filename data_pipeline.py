"""
data_pipeline.py
================
Pull raw data from FRED and Yahoo Finance, aggregate to monthly frequency,
compute returns / first differences, and save the merged analysis dataset.

Run:
    export FRED_API_KEY="your_key"
    python data_pipeline.py

Output:
    data/analysis_data.csv   monthly merged dataset
    data/fred_raw.csv        raw FRED pull (for reference)
    data/yf_raw.csv          raw Yahoo pull (for reference)
"""
import os
import warnings

import numpy as np
import pandas as pd
import yfinance as yf
from fredapi import Fred

warnings.filterwarnings("ignore")

START = "2004-11-01"   # GLD inception
END = "2024-12-31"

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

# FRED series codes mapped to friendly names
FRED_SERIES = {
    "DFII10":        "tips_10y",         # 10y TIPS real yield
    "T5YIE":         "breakeven_5y",     # 5y breakeven inflation
    "VIXCLS":        "vix",              # VIX
    "BAA":           "baa",              # Moody's Baa corporate
    "AAA":           "aaa",              # Moody's Aaa corporate
    "DCOILWTICO":    "wti",              # WTI crude (Cushing)
    "DFF":           "fed_funds",        # effective federal funds rate
    "T10Y2Y":        "slope",            # 10y - 2y Treasury slope
    "UMCSENT":       "umich_sentiment",  # U Michigan consumer sentiment
    "CFNAI":         "cfnai",            # Chicago Fed National Activity Index
    "USREC":         "nber_recession",   # NBER recession indicator
    "RECPROUSM156N": "ny_fed_prob",      # NY Fed 12-mo recession probability
    "DTWEXBGS":      "twd",              # trade-weighted dollar, broad
}


def get_fred_data() -> pd.DataFrame:
    """Pull all FRED series; return one DataFrame aligned on date."""
    api_key = os.environ.get("FRED_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Please set FRED_API_KEY environment variable. "
            "Get a free key at https://fred.stlouisfed.org/docs/api/api_key.html"
        )
    fred = Fred(api_key=api_key)
    raw = {}
    for code, name in FRED_SERIES.items():
        print(f"  FRED: {code:>15s} -> {name}")
        raw[name] = fred.get_series(
            code, observation_start=START, observation_end=END
        )
    return pd.DataFrame(raw)


def _yf_close(ticker: str) -> pd.Series:
    """Robust close-price extraction across yfinance versions."""
    df = yf.download(ticker, start=START, end=END, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        return df["Close"][ticker].rename(ticker)
    return df["Close"].rename(ticker)


def get_yfinance_data() -> pd.DataFrame:
    """Pull GLD and S&P 500 daily closes."""
    print("  Yahoo: GLD, ^GSPC")
    gld = _yf_close("GLD")
    spx = _yf_close("^GSPC")
    return pd.concat([gld.rename("gld"), spx.rename("sp500")], axis=1)


def build_analysis_dataset(fred_df: pd.DataFrame,
                           yf_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate to monthly; compute returns / first differences."""
    out = {}

    # ---- Equity / commodity / currency: monthly log returns ----
    yf_m = yf_df.resample("ME").last()
    out["gld_ret"]   = np.log(yf_m["gld"]).diff()
    out["sp500_ret"] = np.log(yf_m["sp500"]).diff()

    wti_m = fred_df["wti"].resample("ME").last()
    out["wti_ret"] = np.log(wti_m).diff()

    twd_m = fred_df["twd"].resample("ME").last()
    out["twd_ret"] = np.log(twd_m).diff()

    # ---- Yields / rates: monthly mean, then first difference ----
    for var in ["tips_10y", "breakeven_5y", "vix", "fed_funds", "slope"]:
        m = fred_df[var].resample("ME").mean()
        out[f"d_{var}"] = m.diff()

    # ---- Credit spread Baa - Aaa, in first differences ----
    baa_m = fred_df["baa"].resample("ME").mean()
    aaa_m = fred_df["aaa"].resample("ME").mean()
    out["d_credit_spread"] = (baa_m - aaa_m).diff()

    # ---- Consumer sentiment: first difference of monthly level ----
    sent_m = fred_df["umich_sentiment"].resample("ME").last()
    out["d_sentiment"] = sent_m.diff()

    # ---- Recession indicators ----
    out["nber_recession"] = (
        fred_df["nber_recession"].resample("ME").last().astype(int)
    )
    out["ny_fed_prob"] = fred_df["ny_fed_prob"].resample("ME").last()
    out["cfnai"]       = fred_df["cfnai"].resample("ME").last()

    df = pd.DataFrame(out)
    df.index.name = "date"
    df = df.dropna()
    return df


def main():
    print("Pulling FRED data...")
    fred_df = get_fred_data()
    print(f"  -> shape {fred_df.shape}")
    fred_df.to_csv(os.path.join(DATA_DIR, "fred_raw.csv"))

    print("Pulling Yahoo Finance data...")
    yf_df = get_yfinance_data()
    print(f"  -> shape {yf_df.shape}")
    yf_df.to_csv(os.path.join(DATA_DIR, "yf_raw.csv"))

    print("Building monthly analysis dataset...")
    df = build_analysis_dataset(fred_df, yf_df)
    print(f"  -> shape {df.shape}")
    print(f"  -> range {df.index.min().date()} to {df.index.max().date()}")

    out_path = os.path.join(DATA_DIR, "analysis_data.csv")
    df.to_csv(out_path)
    print(f"Saved: {out_path}")

    # Summary stats for paper appendix
    summary = df.describe().T[["mean", "std", "min", "max"]]
    summary.to_csv(os.path.join(DATA_DIR, "summary_stats.csv"))
    print(f"Saved: {DATA_DIR}/summary_stats.csv")


if __name__ == "__main__":
    main()
