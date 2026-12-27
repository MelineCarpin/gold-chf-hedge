# Attribution: this module was written by an AI assistant, Claude (Anthropic),
# at my request: it was asked to collect the functions shared by the notebooks
# (data loading, returns, train-test split, the large-loss regression design,
# the Gaussian mixture regimes, the monthly data set) and to implement the
# Clark-West and Diebold-Mariano tests, which are not available in the
# libraries used. I ran and tested it through the notebooks. See Appendix A
# of the paper.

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


# ---------------------------------------------------------------------------
# Modelling helpers (used in 03_linear, 04_gp and 06_hedge_forecast)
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
# Forecast evaluation (used in 06_hedge_forecast)
# ---------------------------------------------------------------------------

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
# Market regimes with a Gaussian mixture (used in 05_regimes and 06_hedge_forecast)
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


def diebold_mariano(y, pred_a, pred_b, hac_lags=3):
    """Diebold-Mariano test of equal squared-error accuracy for NON-nested forecasts.
    Positive t = forecast b is more accurate than forecast a. Returns (t statistic, two-sided p-value)."""
    import statsmodels.api as sm
    from scipy import stats
    y, a, b = map(np.asarray, (y, pred_a, pred_b))
    d = (y - a) ** 2 - (y - b) ** 2
    res = sm.OLS(d, np.ones_like(d)).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    t = float(res.tvalues[0])
    return t, float(2 * (1 - stats.norm.cdf(abs(t))))


# ---------------------------------------------------------------------------
# Hedge forecast data set (used in 06_hedge_forecast)
# ---------------------------------------------------------------------------

HEDGE_BLOCKS = {
    "A. Past of the hedge": ["corr_1m", "corr_3m", "corr_6m"],
    "B. Market stress": ["lrv_smi", "ret_smi"],          # + GMM stress probability, added in the notebook
    "C. The franc": ["corr_gusd_smi", "corr_fx_smi", "lrv_usdchf"],
}


def hedge_dataset(daily_prices, min_days=15, lead_adjust_target=False):
    """One row per TARGET month T.
    Features (measured in month T-1, from daily log returns):
      corr_1m / corr_3m / corr_6m : correlation of gold in CHF with the SMI over the last 1, 3, 6 months
      lrv_smi, ret_smi            : log realized volatility and return of the SMI
      corr_gusd_smi, corr_fx_smi  : correlation of gold in USD and of USD/CHF with the SMI
      lrv_usdchf                  : log realized volatility of USD/CHF
    Target: Fisher z = arctanh of the correlation of gold in CHF with the SMI in month T.
    lead_adjust_target=True correlates gold with SMI(day d) + SMI(day d+1) in the target only,
    because gold closes about two hours after the SMI (robustness check)."""
    r = log_returns(daily_prices)
    month = r.index.to_period("M")
    n_days = r.groupby(month).size()
    months = n_days[n_days >= min_days].index

    def corr(x, a, b):
        return x[a].corr(x[b])

    rows = {}
    for t in months:
        cur = r[month == t]
        last = lambda k: r[(month > t - k) & (month <= t)]
        rows[t] = {
            "corr_1m": corr(cur, "gold_chf", "smi"),
            "corr_3m": corr(last(3), "gold_chf", "smi"),
            "corr_6m": corr(last(6), "gold_chf", "smi"),
            "lrv_smi": np.log(np.sqrt((cur["smi"] ** 2).sum())),
            "ret_smi": cur["smi"].sum(),
            "corr_gusd_smi": corr(cur, "gold_usd", "smi"),
            "corr_fx_smi": corr(cur, "usdchf", "smi"),
            "lrv_usdchf": np.log(np.sqrt((cur["usdchf"] ** 2).sum())),
        }
    data = pd.DataFrame(rows).T.astype(float)
    data.index = pd.PeriodIndex(data.index, freq="M")
    assert all((b - a).n == 1 for a, b in zip(data.index[:-1], data.index[1:])), "months not consecutive"

    if lead_adjust_target:
        smi_2day = r["smi"] + r["smi"].shift(-1)
        target = pd.Series({t: np.corrcoef(r.loc[month == t, "gold_chf"],
                                           smi_2day[month == t].fillna(0))[0, 1] for t in months})
        target.index = pd.PeriodIndex(target.index, freq="M")
    else:
        target = data["corr_1m"]
    data["target"] = np.arctanh(target).shift(-1)

    data = data.iloc[5:].dropna()        # first 5 months lack a full 6-month window
    data.index = data.index + 1          # label each row by the month being forecast
    return data
