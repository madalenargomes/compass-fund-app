# Compass Quantamental Global Equities Fund — Backtest explorer

Interactive Streamlit app for the **2270 Financial Modeling group assignment (Moodle group CS)**.

**Live app:** https://<your-app-name>.streamlit.app  ← *replace after deploying*

The app backtests the strategy described in our investor prospectus: a long-only portfolio of the 31 stocks held by the Nova Investment Club (Undergraduate Division, Q3 2026 report). Each month the stocks are weighted with a **Parametric Portfolio Policy** (Brandt, Santa-Clara & Valkanov, 2009). The policy tilts the equal-weighted portfolio towards three characteristics: momentum, volatility and long-term reversal. The tilts θ are re-estimated every January using only data available up to the previous December.

## What the user can change

| Assumption | Prospectus base case | Options in the app |
|---|---|---|
| Risk aversion γ (CRRA utility used to estimate θ) | 3 | 2, 3, 4, 5, 7, 10 |
| Transaction cost (one-way, % of value traded) | 0.5% | 0%–2% |
| Maximum tilt \|θ\| per characteristic | 1 | 0.5, 1, 2 |
| Maximum weight per stock | 10% (UCITS) | 10%, 20%, none |

For every combination the app re-runs the full out-of-sample backtest (Feb 2020 – Sep 2026, monthly, in EUR) and shows:

- the growth of EUR 1 against the MSCI World (IWDA.AS) and the equal-weighted portfolio, with all series starting at 1;
- annualised return, volatility, Sharpe ratio, alpha (with t-statistic), beta (not annualised), information ratio, tracking error, CAGR, maximum drawdown and turnover, next to the base case;
- the estimated θ for each year and the resulting portfolio on 30 September 2026.

## Consistency with the notebook

`strategy.py` contains the calculations of `Compass_Fund_Backtest_v3.ipynb`, with the same data sources, sample period, formulas and default assumptions. The notebook code is only reorganised into functions. **With the default inputs the app reproduces the numbers in the prospectus.** We checked this by running the notebook and `strategy.py` on the same price data: θ, the monthly returns and the performance table were identical.

## Data

- **Prices and exchange rates:** Yahoo Finance via `yfinance`. Daily prices are adjusted for splits and dividends and converted to EUR at month-end rates.
- **Risk-free rate:** ECB deposit facility rate from FRED (series `ECBDFR`).
- Data are downloaded through the APIs when the app starts and cached for 24 hours.
- *Fallback:* Yahoo sometimes blocks requests from cloud servers. If that happens, run `python strategy.py --snapshot` on your own computer. This saves the same API data in `data/`, which you then commit. The app still tries the live download first and only uses the snapshot if the download fails. It always says which source it used.

Note: Yahoo recalculates dividend-adjusted prices over time, so a later download can differ from the prospectus in the last decimal.

## Run locally

```bash
git clone https://github.com/<your-user>/compass-fund-app.git
cd compass-fund-app
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)

1. Push this repository to GitHub as a **public** repository.
2. Go to <https://share.streamlit.io>, sign in with GitHub and click **Create app**.
3. Select the repository, branch `main` and main file `app.py`. Under *Advanced settings*, choose Python 3.12.
4. Click **Deploy**. The first start takes a few minutes while the packages install and the data download.

## Files

| File | Content |
|---|---|
| `app.py` | Streamlit interface: inputs, charts and tables |
| `strategy.py` | Data download and all strategy and performance calculations (from the notebook) |
| `requirements.txt` | Python dependencies |
| `.streamlit/config.toml` | Colour theme |

## Use of generative AI

The app was built with AI coding assistance (Claude, Anthropic). It moved the notebook's code into `strategy.py` and wrote the Streamlit interface. We checked the output by running the notebook and `strategy.py` on the same data and confirming identical results, and by checking that the app's default case matches the prospectus. The group chose the strategy and the assumptions the app exposes.

*Educational project. Past performance is not a reliable indicator of future results, and nothing here is investment advice.*
