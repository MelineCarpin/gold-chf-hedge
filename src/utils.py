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

# ---------------------------------------------------------------------------
# Modelling helpers (used in 03_linear, 04_gp and 05_volatility)
# ---------------------------------------------------------------------------

def train_test_split_time(df, train_end=TRAIN_END):
    """Chronological split: training up to train_end, test afterwards. Never shuffled."""
    train = df.loc[:train_end]
    test = df.loc[df.index > pd.Timestamp(train_end)]
    return train, test


def rmse(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def tail_design(smi_returns, large_loss):
    """Design matrix for r_gold = a + b*SMI + g*SMI*D: constant, SMI, SMI x large-loss dummy."""
    import statsmodels.api as sm
    X = pd.DataFrame({"smi": smi_returns,
                      "smi_x_D": smi_returns * large_loss.astype(float)})
    return sm.add_constant(X)


def fit_tail_regression(y, smi_returns, large_loss, hac_lags=4):
    """OLS with an extra slope in large-loss weeks; Newey-West (HAC) standard errors."""
    import statsmodels.api as sm
    X = tail_design(smi_returns, large_loss)
    return sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})


# ---------------------------------------------------------------------------
# Monthly features for the volatility forecast (used in 05_volatility)
# ---------------------------------------------------------------------------

def monthly_features(daily_returns, min_days=15):
    """Month-t information from daily log returns: realized volatility of each series,
    the SMI monthly return, and the within-month correlation of gold (USD) with USD/CHF.
    Months with fewer than min_days trading days are dropped."""
    month = daily_returns.index.to_period("M")
    g = daily_returns.groupby(month)
    out = pd.DataFrame({
        "rv_gold_chf": np.sqrt((daily_returns["gold_chf"] ** 2).groupby(month).sum()),
        "rv_smi": np.sqrt((daily_returns["smi"] ** 2).groupby(month).sum()),
        "rv_usdchf": np.sqrt((daily_returns["usdchf"] ** 2).groupby(month).sum()),
        "ret_smi": g["smi"].sum(),
        "corr_gold_usdchf": g.apply(lambda d: d["gold_usd"].corr(d["usdchf"])),
        "n_days": g.size(),
    })
    return out[out["n_days"] >= min_days].drop(columns="n_days")


def clark_west(y, pred_small, pred_large, hac_lags=3):
    """Clark-West (2007) test of equal predictive accuracy for NESTED models.
    H0: the larger model does not improve on the smaller one. One-sided: large t = larger model better.
    Returns (t statistic, one-sided p-value)."""
    import statsmodels.api as sm
    from scipy import stats
    y, p1, p2 = map(np.asarray, (y, pred_small, pred_large))
    f = (y - p1) ** 2 - ((y - p2) ** 2 - (p1 - p2) ** 2)
    res = sm.OLS(f, np.ones_like(f)).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    t = float(res.tvalues[0])
    return t, float(1 - stats.norm.cdf(t))


# ---------------------------------------------------------------------------
# Market regimes with a Gaussian mixture (used in 06_regimes and 07_volatility_expanding)
# ---------------------------------------------------------------------------

REGIME_FEATURES = ["smi", "usdchf", "lrv_smi"]


def weekly_regime_features(daily_returns, weekly_returns):
    """Weekly inputs for the GMM: SMI and USD/CHF weekly returns, and the log of the SMI's
    realized volatility within the week (from daily returns). Gold is deliberately NOT included."""
    rv_smi = np.sqrt((daily_returns["smi"] ** 2).resample("W-FRI").sum())
    return pd.DataFrame({
        "smi": weekly_returns["smi"],
        "usdchf": weekly_returns["usdchf"],
        "lrv_smi": np.log(rv_smi.reindex(weekly_returns.index)),
    }).dropna()


def fit_regimes(X_train, n_regimes, seed=0):
    """Standardise on the training weeks, fit a full-covariance GMM, and order the regimes
    by their mean SMI return (regime 0 = lowest). Returns (scaler, gmm, order)."""
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(X_train)
    gmm = GaussianMixture(n_regimes, covariance_type="full", n_init=10, random_state=seed)
    gmm.fit(scaler.transform(X_train))
    smi_mean = gmm.means_[:, list(X_train.columns).index("smi")]
    order = np.argsort(smi_mean)          # order[j] = GMM component that becomes regime j
    return scaler, gmm, order


def regime_probabilities(scaler, gmm, order, X):
    """Posterior probability of each regime (columns ordered by mean SMI return)."""
    p = gmm.predict_proba(scaler.transform(X))[:, order]
    return pd.DataFrame(p, index=X.index, columns=[f"R{j}" for j in range(p.shape[1])])


def stress_regimes(scaler, gmm, order):
    """Regimes whose mean SMI return (in original units) is negative."""
    smi_col = 0  # REGIME_FEATURES order: smi first
    means = scaler.inverse_transform(gmm.means_)[order, smi_col]
    return [f"R{j}" for j, m in enumerate(means) if m < 0]


# ---------------------------------------------------------------------------
# Volatility forecast data set (used in 05_volatility and 07_volatility_expanding)
# ---------------------------------------------------------------------------

VOL_BLOCKS = {
    "A. Own past": ["lrv_1m", "lrv_3m", "lrv_6m"],
    "B. SMI stress": ["lrv_smi", "ret_smi"],
    "C. The franc": ["lrv_usdchf", "corr_gold_usdchf"],
}


def volatility_dataset(daily_prices):
    """One row per TARGET month: features measured in the previous month, and the
    target log realized volatility of gold in CHF in the target month."""
    monthly = monthly_features(log_returns(daily_prices))
    assert all((b - a).n == 1 for a, b in zip(monthly.index[:-1], monthly.index[1:])), "months not consecutive"
    lrv = np.log(monthly["rv_gold_chf"])
    data = pd.DataFrame({
        "lrv_1m": lrv,
        "lrv_3m": lrv.rolling(3).mean(),
        "lrv_6m": lrv.rolling(6).mean(),
        "lrv_smi": np.log(monthly["rv_smi"]),
        "ret_smi": monthly["ret_smi"],
        "lrv_usdchf": np.log(monthly["rv_usdchf"]),
        "corr_gold_usdchf": monthly["corr_gold_usdchf"],
        "target": lrv.shift(-1),
    }).dropna()
    data.index = data.index + 1          # label each row by the month being forecast
    return data
