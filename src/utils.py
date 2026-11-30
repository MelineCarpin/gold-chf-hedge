"""Shared functions for the gold-in-CHF project."""
import numpy as np
import pandas as pd

TRAIN_END = "2017-12-31"


def load_prices(path):
    """Read the raw daily close prices saved by 01_get_data."""
    return pd.read_csv(path, index_col="date", parse_dates=True)


def align(prices):
    """Start when USD/CHF starts; keep only days with all three prices.
    Returns the clean prices and the number of days dropped."""
    start = prices["usdchf"].first_valid_index()
    sample = prices.loc[start:]
    clean = sample.dropna()
    return clean, len(sample) - len(clean)


def add_gold_chf(prices):
    """Gold in CHF = gold in USD x USD/CHF (CHF per USD)."""
    out = prices.copy()
    out["gold_chf"] = out["gold_usd"] * out["usdchf"]
    return out


def log_returns(prices):
    return np.log(prices).diff().dropna()


def weekly_prices(daily):
    """Last available price of each week ending on Friday."""
    return daily.resample("W-FRI").last().dropna()


def large_loss_flag(smi_returns, q=0.10, train_end=TRAIN_END):
    """Flag weeks below the q-quantile of SMI returns, computed on the training sample only."""
    threshold = smi_returns.loc[:train_end].quantile(q)
    return smi_returns < threshold, threshold


def monthly_realized_vol(daily_returns, min_days=15):
    """Monthly realized volatility = sqrt(sum of squared daily log returns).
    Months with fewer than min_days trading days are dropped."""
    month = daily_returns.index.to_period("M")
    rv = np.sqrt((daily_returns ** 2).groupby(month).sum())
    n_days = daily_returns.groupby(month).count()
    return rv[n_days.iloc[:, 0] >= min_days]