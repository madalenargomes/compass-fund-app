"""
Compass Quantamental Global Equities Fund -- interactive backtest (Streamlit app).

2270 Financial Modeling, group CS. All calculations come from strategy.py, which contains the
notebook's code; with the default inputs the app reproduces the numbers in the prospectus.
Run locally with:  streamlit run app.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import strategy as S

GITHUB_URL = 'https://github.com/<your-user>/compass-fund-app'   # <-- replace after creating the repo

# ---------------- page and chart style ----------------
st.set_page_config(page_title='Compass Fund – Backtest explorer', page_icon='🧭', layout='wide')
plt.rcParams.update({'axes.grid': True, 'grid.alpha': 0.3, 'grid.linewidth': 0.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
                     'font.size': 9, 'axes.titlesize': 10, 'legend.fontsize': 8})
C_FUND, C_EW, C_MSCI, C_GREY = '#1F5FA8', '#D18A00', '#139C8A', '#6B6B6B'   # same colours as the prospectus
C_THETA = ['#6A4CE2', '#C2571A', '#0E8A5F']

DEFAULTS = {'gamma': S.GAMMA, 'tc_pct': S.TC * 100, 'theta_max': S.THETA_MAX, 'cap_label': '10% (UCITS limit)'}
CAP_OPTIONS = {'10% (UCITS limit)': 0.10, '20%': 0.20, 'No cap': None}


# ---------------- cached calculations ----------------
@st.cache_resource(show_spinner='Downloading prices from Yahoo Finance and the ECB rate from FRED…', ttl=24 * 3600)
def load_backtest():
    prices, rf_annual, source = S.get_data()
    return S.Backtest(prices, rf_annual), source


@st.cache_data(ttl=24 * 3600, show_spinner='Re-estimating the policy coefficients for each year…')
def run_scenario(_b, gamma, theta_max, cap):
    """Out-of-sample backtest: theta re-estimated every January with data up to the previous December."""
    return _b.run_backtest(gamma, theta_max=theta_max, cap=cap)


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def run_equal_weight(_b):
    W_ew, _ = _b.run_backtest(S.GAMMA, fixed_theta=[0, 0, 0])   # theta = 0 -> equal weights
    return W_ew


def reset_defaults():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)

# ---------------- sidebar: assumptions the user can change ----------------
with st.sidebar:
    st.header('Your assumptions')
    gamma = st.select_slider(
        'Risk aversion γ (CRRA)', options=[2, 3, 4, 5, 7, 10], key='gamma',
        help='How strongly the investor dislikes losses. The prospectus uses γ = 3 for a young, risk-tolerant '
             'client. A higher γ penalises bad months more when the tilts θ are estimated each January.')
    tc_pct = st.slider('Transaction cost (% of value traded, one-way)', 0.0, 2.0, step=0.1, key='tc_pct',
                       format='%.1f%%', help='Applied at every monthly rebalancing. Prospectus: 0.5%.')
    with st.expander('Portfolio limits (advanced)'):
        theta_max = st.select_slider('Maximum tilt |θ| per characteristic', options=[0.5, 1.0, 2.0], key='theta_max',
                                     help='±1 means one characteristic can at most double a stock\'s equal weight.')
        cap_label = st.radio('Maximum weight per stock', list(CAP_OPTIONS), key='cap_label')
    st.button('Reset to prospectus base case', on_click=reset_defaults, width='stretch')
    st.caption('Base case: γ = 3, cost 0.5%, |θ| ≤ 1, 10% cap per stock.')

tc = tc_pct / 100
cap = CAP_OPTIONS[cap_label]
is_base = (gamma == S.GAMMA and np.isclose(tc, S.TC) and theta_max == S.THETA_MAX and cap == S.MAX_WEIGHT)

# ---------------- header ----------------
st.title('🧭 Compass Quantamental Global Equities Fund')
st.markdown(
    'Interactive backtest of the fund described in our prospectus: **31 stocks selected by the Nova Investment '
    'Club**, weighted every month by a **Parametric Portfolio Policy** that tilts the equal-weighted portfolio '
    'towards momentum, volatility and long-term reversal. Change the assumptions in the sidebar to see how the '
    'fund would have performed, in EUR, from **February 2020 to September 2026**, compared with the MSCI World.')

try:
    b, source = load_backtest()
except Exception as err:
    st.error(f'The market data could not be downloaded right now ({err}). Please reload the page in a minute.')
    st.stop()

# ---------------- run the strategy ----------------
W_base, theta_base = run_scenario(b, S.GAMMA, S.THETA_MAX, S.MAX_WEIGHT)
W_scn, theta_scn = run_scenario(b, gamma, theta_max, cap)
W_ew = run_equal_weight(b)

base = b.portfolio_returns(W_base, tc=S.TC)
scn = b.portfolio_returns(W_scn, tc=tc)
ew = b.portfolio_returns(W_ew, tc=tc)

FUND = 'Compass fund (net)' if is_base else 'Your scenario (net)'
BASE = 'Prospectus base case (net)'
EW = 'Equal-weight, same stocks (net)'
MSCI = 'MSCI World (IWDA)'

cols = {FUND: scn['net']}
if not is_base:
    cols[BASE] = base['net']
cols.update({EW: ew['net'], MSCI: b.bench_bt})
bt = pd.DataFrame(cols)

perf = bt.apply(S.perf_stats, rf=b.rf_bt, bench=b.bench_bt)
turn = {FUND: scn, BASE: base, EW: ew}
perf.loc['Average annual turnover'] = [12 * turn[c]['turnover'].iloc[1:].mean() if c in turn else np.nan
                                       for c in perf.columns]

# ---------------- headline numbers ----------------
if is_base:
    st.success('You are looking at the **prospectus base case**. These numbers match the prospectus and the notebook.')
else:
    st.info('You are looking at **your scenario**. The small grey numbers show the difference from the prospectus '
            'base case (γ = 3, 0.5% cost, |θ| ≤ 1, 10% cap).')

p, pb = perf[FUND], perf[BASE] if not is_base else perf[FUND]
m = st.columns(5)
m[0].metric('Annualised return', f"{p['Annualised average return']:.1%}",
            None if is_base else f"{p['Annualised average return'] - pb['Annualised average return']:+.1%}")
m[1].metric('Volatility', f"{p['Annualised volatility']:.1%}",
            None if is_base else f"{p['Annualised volatility'] - pb['Annualised volatility']:+.1%}", delta_color='inverse')
m[2].metric('Sharpe ratio', f"{p['Sharpe ratio']:.2f}",
            None if is_base else f"{p['Sharpe ratio'] - pb['Sharpe ratio']:+.2f}")
m[3].metric('Alpha vs MSCI World', f"{p['Alpha (annualised)']:.1%}",
            None if is_base else f"{p['Alpha (annualised)'] - pb['Alpha (annualised)']:+.1%}")
m[4].metric('Beta', f"{p['Beta']:.2f}", None if is_base else f"{p['Beta'] - pb['Beta']:+.2f}", delta_color='off')

# ---------------- cumulative performance ----------------
st.subheader('Growth of EUR 1 invested on 31 January 2020')
wealth = (1 + bt).cumprod()
wealth = pd.concat([pd.DataFrame(1.0, index=[pd.Timestamp('2020-01-31')], columns=bt.columns), wealth])
style = {FUND: dict(color=C_FUND, lw=2.2), BASE: dict(color=C_FUND, lw=1.1, ls='--'),
         EW: dict(color=C_EW, lw=1.6), MSCI: dict(color=C_MSCI, lw=1.6)}
fig, ax = plt.subplots(figsize=(10, 4.2))
for c in wealth.columns:
    ax.plot(wealth[c], label=c, **style[c])
    ax.annotate(f'{wealth[c].iloc[-1]:.2f}', (wealth.index[-1], wealth[c].iloc[-1]), xytext=(4, 0),
                textcoords='offset points', va='center', fontsize=8)
ax.axhline(1, color=C_GREY, lw=0.6)
ax.set_ylabel('Value of EUR 1 invested (EUR)')
ax.legend(loc='upper left', frameon=False)
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

# ---------------- performance table ----------------
st.subheader('Performance measures (Feb 2020 – Sep 2026, monthly returns in EUR)')
show_rows = ['Annualised average return', 'Annualised volatility', 'Sharpe ratio', 'Alpha (annualised)',
             'Alpha t-statistic', 'Beta', 'Information ratio', 'Tracking error',
             'Annualised compound return (CAGR)', 'Maximum drawdown', 'Average annual turnover']
st.dataframe(S.format_table(perf.loc[show_rows]), width='stretch')

sharpe_gap = p['Sharpe ratio'] - perf.loc['Sharpe ratio', MSCI]
st.markdown(
    f"**Reading the results.** With these assumptions the fund earned **{p['Annualised average return']:.1%}** a year "
    f"on average with **{p['Annualised volatility']:.1%}** volatility, against "
    f"{perf.loc['Annualised average return', MSCI]:.1%} and {perf.loc['Annualised volatility', MSCI]:.1%} for the "
    f"MSCI World. Its Sharpe ratio is **{'higher' if sharpe_gap > 0 else 'lower'}** than the index's "
    f"({p['Sharpe ratio']:.2f} vs {perf.loc['Sharpe ratio', MSCI]:.2f}). A beta of {p['Beta']:.2f} means the fund "
    f"moved on average {p['Beta']:.2f}% for each 1% move of the market. The alpha of {p['Alpha (annualised)']:.1%} a "
    f"year has a t-statistic of {p['Alpha t-statistic']:.2f}: "
    f"{'statistically significant at the 5% level' if abs(p['Alpha t-statistic']) > 1.96 else 'not statistically different from zero over this short sample'}."
)

with st.expander('How the measures are calculated'):
    st.markdown(
        '- Returns are monthly, in EUR, **net of transaction costs** (cost × value traded at each rebalancing; the '
        'initial purchase counts as a trade).\n'
        '- Annualised average return = 12 × mean monthly return; volatility = √12 × monthly standard deviation.\n'
        '- Risk-free rate: ECB deposit facility rate (FRED, series ECBDFR), converted to a monthly rate known at the '
        'start of each month.\n'
        '- Sharpe ratio = annualised mean excess return / annualised volatility of excess returns.\n'
        '- Alpha and beta come from regressing the fund\'s excess return on the MSCI World excess return; alpha is '
        'annualised (× 12), **beta is not annualised**.\n'
        '- Information ratio = annualised mean return relative to the MSCI World / tracking error '
        '(√12 × standard deviation of the return relative to the MSCI World).\n'
        '- Benchmarks: iShares Core MSCI World UCITS ETF (IWDA.AS, already in EUR, after its own fees) and the '
        'equal-weighted portfolio of the same stocks, rebalanced monthly with the same transaction cost.')

# ---------------- what the rule does ----------------
left, right = st.columns(2)
with left:
    st.subheader('Policy coefficients θ (re-estimated every January)')
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    x = np.arange(len(theta_scn))
    for k, (c, col) in enumerate(zip(S.CHAR_NAMES, C_THETA)):
        ax.bar(x + (k - 1) * 0.27, theta_scn[c], width=0.25, color=col, label=S.CHAR_LABELS[c])
    ax.axhline(0, color=C_GREY, lw=0.6)
    for bound in (theta_max, -theta_max):
        ax.axhline(bound, color=C_GREY, lw=0.6, ls=':')
    ax.set_ylim(-theta_max * 1.3, theta_max * 1.3)
    ax.set_xticks(x, [str(y) for y in theta_scn.index])
    ax.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.1), fontsize=7)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption('A positive θ overweights stocks that score high on the characteristic; a negative θ underweights '
               'them. Each year uses only data available up to the previous December (no look-ahead).')

with right:
    st.subheader('Portfolio on 30 September 2026')
    w_now = b.current_weights(theta_scn.loc[theta_scn.index.max()].values, cap=cap)
    holdings = S.INFO.assign(weight=w_now)
    holdings = holdings[holdings['weight'] > 1e-9].sort_values('weight', ascending=False)
    c1, c2, c3 = st.columns(3)
    c1.metric('Stocks held', f"{len(holdings)} of {int(b.eligible.loc[S.BT_END].sum())}")
    c2.metric('Largest position', f"{holdings['weight'].iloc[0]:.1%}")
    c3.metric('Effective no. of stocks', f"{1 / (w_now ** 2).sum():.1f}")
    st.dataframe(holdings[['name', 'sector', 'country', 'weight']].rename(columns=str.capitalize)
                 .style.format({'Weight': '{:.1%}'}), width='stretch', height=280)

# ---------------- download and sources ----------------
st.download_button('Download the monthly returns (CSV)', bt.to_csv().encode('utf-8'),
                   file_name='compass_fund_monthly_returns.csv', mime='text/csv')

st.divider()
st.caption(
    f'Data: {source}. Prices adjusted for splits and dividends, converted to EUR at month-end exchange rates. '
    f'Sample: monthly returns Feb 2020 – Sep 2026 (80 months). Calculations identical to the group notebook '
    f'(Compass_Fund_Backtest_v3.ipynb); source code: {GITHUB_URL}.  \n'
    '2270 Financial Modeling – Group CS. Educational project: past performance is not a reliable '
    'indicator of future results, and nothing here is investment advice.')
