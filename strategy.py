"""
Compass Quantamental Global Equities Fund -- strategy calculations.

This module contains the calculations of the notebook `Compass_Fund_Backtest_v3.ipynb`
(2270 Financial Modeling, group CS), reorganised into functions so that the Streamlit app
can re-run them with different assumptions. The formulas, data sources, sample period and
default assumptions are identical to the notebook: with the default inputs the app
reproduces the prospectus numbers.

Notebook section -> function in this module
    Sample period / assumptions / universe   -> constants below
    Data download (Yahoo Finance, FRED)      -> download_data()
    Monthly EUR returns, risk-free rate      -> Backtest.__init__()
    Characteristics (mom, vol, rev)          -> Backtest.__init__()
    PPP weights, 10% cap, CRRA estimation    -> Backtest.ppp_weights(), apply_cap(), Backtest.estimate_theta()
    Rolling yearly re-estimation             -> Backtest.run_backtest()
    Net returns and turnover                 -> Backtest.portfolio_returns()
    Performance measures                     -> perf_stats()
"""
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize

# ---------------- Sample period (as in the notebook) ----------------
START = '2009-01-01'        # first day of the data download
END = '2026-10-01'          # yfinance 'end' is exclusive -> last price used: 30 Sep 2026
BT_START = '2020-02-29'     # first monthly return reported
BT_END = '2026-09-30'       # last monthly return reported

# ---------------- Default strategy assumptions (base case of the prospectus) ----------------
GAMMA = 3                   # relative risk aversion of the client (CRRA utility)
TC = 0.005                  # transaction cost: 0.5% of traded value (one-way)
THETA_MAX = 1.0             # maximum tilt per characteristic: |theta_k| <= 1
MAX_WEIGHT = 0.10           # maximum weight per stock: 10% (UCITS single-issuer limit)
CHAR_NAMES = ['mom', 'vol', 'rev']   # momentum, volatility, long-term reversal
CHAR_LABELS = {'mom': 'Momentum', 'vol': 'Volatility', 'rev': 'Long-term reversal'}

# ---------------- Investment universe (NIC-UD QSR Q3 2026, 31 equity positions) ----------------
UNIVERSE = {
    # ticker:   (name,                         currency, sector,                   country)
    'META':     ('Meta Platforms',              'USD', 'Communication Services', 'United States'),
    'GOOGL':    ('Alphabet',                    'USD', 'Communication Services', 'United States'),
    'TMUS':     ('T-Mobile US',                 'USD', 'Communication Services', 'United States'),
    'MELI':     ('MercadoLibre',                'USD', 'Consumer Cyclical',      'Uruguay'),
    'LEA':      ('Lear',                        'USD', 'Consumer Cyclical',      'United States'),
    'DECK':     ('Deckers Outdoor',             'USD', 'Consumer Cyclical',      'United States'),
    'SN':       ('SharkNinja',                  'USD', 'Consumer Cyclical',      'United States'),
    'BKNG':     ('Booking Holdings',            'USD', 'Consumer Cyclical',      'United States'),
    'INGR':     ('Ingredion',                   'USD', 'Consumer Defensive',     'United States'),
    'CVSA':     ('Covista',                     'USD', 'Consumer Defensive',     'United States'),
    'EPD':      ('Enterprise Products Partners','USD', 'Energy',                 'United States'),
    'JNJ':      ('Johnson & Johnson',           'USD', 'Healthcare',             'United States'),
    'AZN':      ('AstraZeneca',                 'USD', 'Healthcare',             'United Kingdom'),
    'ZBH':      ('Zimmer Biomet',               'USD', 'Healthcare',             'United States'),
    'ABBNY':    ('ABB',                         'USD', 'Industrials',            'Switzerland'),
    'VICI':     ('VICI Properties',             'USD', 'Real Estate',            'United States'),
    'ATEN':     ('A10 Networks',                'USD', 'Technology',             'United States'),
    'ARW':      ('Arrow Electronics',           'USD', 'Technology',             'United States'),
    'LDOS':     ('Leidos',                      'USD', 'Technology',             'United States'),
    'DOX':      ('Amdocs',                      'USD', 'Technology',             'United States'),
    'ITX.MC':   ('Inditex',                     'EUR', 'Consumer Cyclical',      'Spain'),
    'VOW3.DE':  ('Volkswagen',                  'EUR', 'Consumer Cyclical',      'Germany'),
    'MC.PA':    ('LVMH',                        'EUR', 'Consumer Cyclical',      'France'),
    'BFIT.AS':  ('Basic-Fit',                   'EUR', 'Consumer Cyclical',      'Netherlands'),
    'G.MI':     ('Generali',                    'EUR', 'Financial Services',     'Italy'),
    'NOV.DE':   ('Novo Nordisk',                'EUR', 'Healthcare',             'Denmark'),
    'MRN.PA':   ('Mersen',                      'EUR', 'Industrials',            'France'),
    'RENE.LS':  ('REN - Redes Energeticas',     'EUR', 'Utilities',              'Portugal'),
    'BA.L':     ('BAE Systems',                 'GBp', 'Industrials',            'United Kingdom'),
    'TPFG.L':   ('Property Franchise Group',    'GBp', 'Real Estate',            'United Kingdom'),
    'EQB.TO':   ('EQB',                         'CAD', 'Financial Services',     'Canada'),
}
STOCKS = list(UNIVERSE)
INFO = pd.DataFrame(UNIVERSE, index=['name', 'currency', 'sector', 'country']).T

BENCHMARK = 'IWDA.AS'       # iShares Core MSCI World UCITS ETF, traded in EUR
FX = {'USD': 'EURUSD=X', 'GBp': 'EURGBP=X', 'CAD': 'EURCAD=X'}   # units of foreign currency per 1 EUR
FRED_URL = 'https://fred.stlouisfed.org/graph/fredgraph.csv?id=ECBDFR'   # ECB deposit facility rate
TICKERS = STOCKS + [BENCHMARK] + list(FX.values())

SNAPSHOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
SNAPSHOT_PRICES = os.path.join(SNAPSHOT_DIR, 'prices.csv.gz')
SNAPSHOT_RF = os.path.join(SNAPSHOT_DIR, 'ecbdfr.csv')


# =====================================================================================
# Data
# =====================================================================================
def download_data():
    """Daily adjusted close prices (Yahoo Finance) and the ECB deposit rate (FRED), as in the notebook."""
    import yfinance as yf
    prices = yf.download(TICKERS, start=START, end=END, interval='1d',
                         auto_adjust=True, progress=False)['Close']
    rf_annual = pd.to_numeric(pd.read_csv(FRED_URL, index_col=0, parse_dates=True)['ECBDFR'],
                              errors='coerce')   # % per year, daily
    no_data = [t for t in TICKERS if (t not in prices.columns) or prices[t].dropna().empty]
    if no_data:
        raise RuntimeError(f'Download failed for {no_data}')
    return prices, rf_annual


def load_snapshot():
    """Fallback: a saved copy of the same API data (created with `python strategy.py --snapshot`)."""
    prices = pd.read_csv(SNAPSHOT_PRICES, index_col=0, parse_dates=True)
    rf_annual = pd.read_csv(SNAPSHOT_RF, index_col=0, parse_dates=True).iloc[:, 0]
    return prices, rf_annual


def save_snapshot(prices, rf_annual):
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    prices.to_csv(SNAPSHOT_PRICES)
    rf_annual.rename('ECBDFR').to_csv(SNAPSHOT_RF)


def get_data():
    """Try the APIs first; use the saved snapshot only if the download fails. Returns (prices, rf, source)."""
    try:
        prices, rf_annual = download_data()
        return prices, rf_annual, 'Yahoo Finance + FRED APIs (live download)'
    except Exception as err:
        if os.path.exists(SNAPSHOT_PRICES) and os.path.exists(SNAPSHOT_RF):
            prices, rf_annual = load_snapshot()
            return prices, rf_annual, f'saved snapshot of the API data (live download failed: {err})'
        raise


# =====================================================================================
# Strategy
# =====================================================================================
def apply_cap(w, cap):
    # weight above the cap is redistributed pro rata to the other holdings (repeated until no weight exceeds it)
    for _ in range(100):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = np.where(over, w - cap, 0).sum(axis=1, keepdims=True)
        w = np.where(over, cap, w)
        room = np.where((w > 0) & (w < cap), w, 0)
        w = w + excess * room / np.maximum(room.sum(axis=1, keepdims=True), 1e-12)
    return w


def crra_utility(r, gamma):
    return (1 + r) ** (1 - gamma) / (1 - gamma)


class Backtest:
    """Prepares the monthly data and characteristics once; the strategy can then be re-run cheaply."""

    def __init__(self, prices, rf_annual):
        self.prices = prices
        monthly = prices.resample('ME').last()          # last available price of each month
        self.monthly = monthly

        # convert every stock price into EUR
        px_eur = pd.DataFrame(index=monthly.index)
        for t in STOCKS:
            cur = UNIVERSE[t][1]
            if cur == 'EUR':
                px_eur[t] = monthly[t]
            elif cur == 'GBp':
                px_eur[t] = monthly[t] / 100 / monthly[FX['GBp']]    # pence -> pounds -> euros
            else:
                px_eur[t] = monthly[t] / monthly[FX[cur]]
        self.px_eur = px_eur

        self.returns = px_eur.pct_change(fill_method=None)                     # monthly simple returns in EUR
        self.bench_ret = monthly[BENCHMARK].pct_change(fill_method=None)       # MSCI World ETF (already in EUR)

        rf_m = rf_annual.resample('ME').last()                                 # rate at each month-end
        self.rf = ((1 + rf_m / 100) ** (1 / 12) - 1).shift(1).reindex(self.returns.index)   # known at start of month

        # ---- characteristics (use only information available at t) ----
        mom = px_eur.shift(1) / px_eur.shift(12) - 1                           # momentum (12-1)
        vol = pd.DataFrame(index=monthly.index, columns=STOCKS, dtype=float)   # 252-day volatility
        for t in STOCKS:
            daily_ret = prices[t].dropna().pct_change()
            vol[t] = (daily_ret.rolling(252, min_periods=200).std() * np.sqrt(252)).resample('ME').last()
        rev = -(px_eur.shift(13) / px_eur.shift(60) - 1)                       # long-term reversal

        eligible = mom.notna() & px_eur.notna()
        self.eligible = eligible

        def standardise(x):
            # cross-sectional z-score among eligible stocks; missing values -> 0 (no tilt); ineligible -> NaN
            x = x.where(eligible)
            z = x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1), axis=0)
            return z.fillna(0).where(eligible)

        self.chars = {'mom': standardise(mom), 'vol': standardise(vol), 'rev': standardise(rev)}

        # ---- arrays for fast computation ----
        self.dates = dates = self.returns.index
        self.Z = np.stack([self.chars[c].reindex(index=dates, columns=STOCKS).values for c in CHAR_NAMES], axis=2)
        self.ELIG = eligible.reindex(index=dates, columns=STOCKS).values
        self.NEXT_RET = self.returns.shift(-1).reindex(index=dates, columns=STOCKS).values
        self.usable = (self.ELIG.sum(axis=1) >= 10) & ~np.isnan(np.where(self.ELIG, self.NEXT_RET, 0)).any(axis=1)

        self.bench_bt = self.bench_ret.loc[BT_START:BT_END]
        self.rf_bt = self.rf.loc[BT_START:BT_END]

    # ---------------- weights ----------------
    def ppp_weights(self, theta, rows, cap=MAX_WEIGHT):
        # long-only PPP weights for the month-ends in 'rows' (array of row positions)
        z, elig = np.nan_to_num(self.Z[rows]), self.ELIG[rows]
        n = elig.sum(axis=1, keepdims=True)                     # N_t: number of eligible stocks
        w = np.where(elig, (1 + z @ theta) / n, 0.0)            # benchmark 1/N_t plus tilt
        w = np.clip(w, 0, None)                                 # no short sales ...
        w = w / w.sum(axis=1, keepdims=True)                    # ... and rescale to 100%
        return apply_cap(w, cap) if cap else w                  # limit per stock

    def estimate_theta(self, rows, gamma, theta_max=THETA_MAX, cap=MAX_WEIGHT):
        # theta that maximises the average CRRA utility over the formation months in 'rows'
        def negative_avg_utility(theta):
            w = self.ppp_weights(theta, rows, cap)
            rp = np.nansum(w * self.NEXT_RET[rows], axis=1)
            return -np.mean(crra_utility(rp, gamma))
        bounds = [(-theta_max, theta_max)] * len(CHAR_NAMES) if theta_max else None
        best = None
        for x0 in np.vstack([np.zeros(3), 0.5 * np.eye(3), -0.5 * np.eye(3)]):   # several starting points
            res = minimize(negative_avg_utility, x0=x0, method='Nelder-Mead', bounds=bounds,
                           options={'xatol': 1e-5, 'fatol': 1e-12, 'maxiter': 5000})
            if best is None or res.fun < best.fun:
                best = res
        return best.x

    def run_backtest(self, gamma, fixed_theta=None, theta_max=THETA_MAX, cap=MAX_WEIGHT):
        # formation-date weights (DataFrame) and estimated thetas (DataFrame, one row per year)
        dates = self.dates
        form_dates = dates[(dates >= pd.Timestamp(BT_START) - pd.offsets.MonthEnd(1)) &
                           (dates <= pd.Timestamp(BT_END) - pd.offsets.MonthEnd(1))]
        weights, thetas = [], {}
        for year in sorted(set(form_dates.year)):
            if fixed_theta is None:
                cutoff = pd.Timestamp(f'{year - 1}-11-30')            # last formation month whose return is known by Dec
                train_rows = np.where(self.usable & (dates <= cutoff))[0]
                theta = self.estimate_theta(train_rows, gamma, theta_max, cap)
            else:
                theta = np.asarray(fixed_theta, dtype=float)
            thetas[year] = theta
            rows = np.where(dates.isin(form_dates[form_dates.year == year]))[0]
            weights.append(pd.DataFrame(self.ppp_weights(theta, rows, cap), index=dates[rows], columns=STOCKS))
        return pd.concat(weights), pd.DataFrame(thetas, index=CHAR_NAMES).T

    def portfolio_returns(self, W, tc=TC):
        # gross/net monthly returns and turnover of formation-date weights W (index = formation dates)
        R = self.returns.shift(-1).loc[W.index, STOCKS].fillna(0)    # month t+1 returns, aligned to t
        gross = (W * R).sum(axis=1)
        drifted = (W * (1 + R)).div(1 + gross, axis=0).shift(1)       # weights just before rebalancing at t
        turnover = (W - drifted.fillna(0)).abs().sum(axis=1)           # first month: initial purchase = 1
        net = gross - tc * turnover
        out = pd.DataFrame({'gross': gross, 'net': net, 'turnover': turnover})
        out.index = out.index + pd.offsets.MonthEnd(1)                 # label each return with its month
        return out

    def current_weights(self, theta, cap=MAX_WEIGHT):
        """Portfolio at the last formation date (BT_END) with the given theta, as in the notebook."""
        row_now = np.where(self.dates == pd.Timestamp(BT_END))[0]
        return pd.Series(self.ppp_weights(np.asarray(theta, dtype=float), row_now, cap)[0], index=STOCKS)


# =====================================================================================
# Performance measures (identical to the notebook)
# =====================================================================================
def perf_stats(r, rf, bench):
    ex, bex, active = r - rf, bench - rf, r - bench
    beta = ex.cov(bex) / bex.var()
    alpha_m = ex.mean() - beta * bex.mean()
    resid = ex - alpha_m - beta * bex
    n = len(r)
    se_alpha = np.sqrt((resid ** 2).sum() / (n - 2)) * np.sqrt(1 / n + bex.mean() ** 2 / ((bex - bex.mean()) ** 2).sum())
    te_m = active.std()
    wealth = (1 + r).cumprod()
    return pd.Series({
        'Annualised average return': 12 * r.mean(),
        'Annualised volatility': np.sqrt(12) * r.std(),
        'Sharpe ratio': 12 * ex.mean() / (np.sqrt(12) * ex.std()),
        'Alpha (annualised)': 12 * alpha_m,
        'Alpha t-statistic': alpha_m / se_alpha if se_alpha > 1e-12 else np.nan,
        'Beta': beta,
        'Information ratio': 12 * active.mean() / (np.sqrt(12) * te_m) if te_m > 1e-12 else np.nan,
        'Tracking error': np.sqrt(12) * te_m if te_m > 1e-12 else np.nan,
        'Annualised compound return (CAGR)': wealth.iloc[-1] ** (12 / n) - 1,
        'Cumulative return': wealth.iloc[-1] - 1,
        'Maximum drawdown': (wealth / wealth.cummax().clip(lower=1) - 1).min(),
        'Best month': r.max(),
        'Worst month': r.min(),
    })


PCT_ROWS = ['Annualised average return', 'Annualised volatility', 'Alpha (annualised)', 'Tracking error',
            'Annualised compound return (CAGR)', 'Cumulative return', 'Maximum drawdown', 'Best month',
            'Worst month', 'Average annual turnover']


def format_table(perf):
    table = perf.copy().astype(object)
    for row in perf.index:
        fmt = '{:.1%}' if row in PCT_ROWS else '{:.2f}'
        table.loc[row] = [fmt.format(v) if pd.notna(v) else '—' for v in perf.loc[row]]
    return table


if __name__ == '__main__':
    import sys
    prices, rf_annual = download_data()
    if '--snapshot' in sys.argv:
        save_snapshot(prices, rf_annual)
        print('Snapshot saved to', SNAPSHOT_DIR)
    # quick check: base case, as in the notebook
    b = Backtest(prices, rf_annual)
    W, theta = b.run_backtest(GAMMA)
    W_ew, _ = b.run_backtest(GAMMA, fixed_theta=[0, 0, 0])
    bt = pd.DataFrame({'Compass fund (net)': b.portfolio_returns(W)['net'],
                       'Equal-weight (net)': b.portfolio_returns(W_ew)['net'],
                       'MSCI World': b.bench_bt})
    print(theta.round(3))
    print(format_table(bt.apply(perf_stats, rf=b.rf_bt, bench=b.bench_bt)))
