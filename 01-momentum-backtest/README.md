# Module 01 — Momentum Strategy Backtest

Turns a trading idea ("hold what is trending up, step aside when the trend breaks") into a testable strategy: fetch and clean daily prices, define entry/exit rules, backtest **without look-ahead bias**, and compare against **buy-and-hold**.

![Momentum strategy vs buy-and-hold on SPY, 2015-2026](images/equity_curve_spy.png)

## Results: SPY, 2 Jan 2015 – 16 Oct 2026

50/200-day moving-average crossover, long/flat, 5 bps cost per trade, adjusted prices (dividends reinvested). No parameter was tuned after seeing results.

| | Momentum strategy | Buy & hold |
|---|---:|---:|
| Total return | 157.8% | 350.7% |
| CAGR | 8.4% | 13.7% |
| Volatility | 14.8% | 17.5% |
| Sharpe ratio (risk-free = 0) | 0.62 | 0.82 |
| Maximum drawdown | −33.7% | −33.7% |
| Calmar ratio | 0.25 | 0.40 |
| Time invested | 82.0% | 100% |
| Number of entries | 6 | 1 |

### What the test showed

- **The strategy lost to buy-and-hold.** It was somewhat less volatile, but the Sharpe ratio was lower because return fell by more than risk did.
- **The worst drawdown was identical.** The strategy stayed fully invested through the February–March 2020 crash. Its exit signal appeared on 31 March (after the 23 March low) and the sale was executed on 1 April. SPY then gained 23.5% while the strategy sat in cash, and the strategy took until April 2021 to recover its February 2020 peak (buy-and-hold: August 2020).
- **The gap comes from time in cash, not costs.** On the days the strategy was invested, SPY compounds to +159.3% (strategy: +157.8%, so costs are under 2 points). On the 18% of days spent in cash, SPY compounded +73.8%. Of the six cash periods, only the 2022–23 one avoided a loss.
- **It helped in some years:** 2022 (−8.3% vs −18.2% for SPY) and 2018 (+0.7% vs −4.6%).

This does not prove trend following fails. It shows that this simple version, on one strongly rising index over this period, paid for protection with missed rebounds. Other assets, faster signals or other periods could give different answers. Numbers above come from a run on 17 Oct 2026; a later run extends the period and will differ slightly.

![The signal around the March 2020 crash](images/signal_example_spy_2020.png)

## What it does

1. **Fetch** daily prices with `yfinance` (raw close and dividend/split-adjusted close), starting before the test period so the moving averages are already "warmed up".
2. **Clean** the data: duplicate dates, non-numeric values, non-positive prices, short gaps, and a warning for daily moves above 30%.
3. **Signal** (two interchangeable ideas, long/flat only):
   - `ma`: invested when the 50-day average is above the 200-day average.
   - `return`: invested when the past 12-month return, excluding the latest month ("12-1"), is positive.
4. **Backtest** with the signal lagged by one day, so a decision made at the close of day *t* is only traded on day *t+1*. Every change of position pays a transaction cost (5 bps by default).
5. **Measure**: total return, CAGR, volatility, Sharpe ratio, maximum drawdown, Calmar ratio, time invested, number of entries.
6. **Compare** with buy-and-hold and plot equity curves (log scale) with a drawdown panel.

## No look-ahead bias

The key line is the one-day lag:

```python
position = signal.shift(1).fillna(0.0)    # decide at close of t, hold during t+1
```

The module also **tests** it: `check_no_lookahead` recomputes the position at several dates using only the data available up to each date and asserts it equals the position computed on the full history.

![One-day lag](images/one_day_lag.png)

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python momentum_backtest.py                                   # SPY, 50/200 crossover
python momentum_backtest.py --ticker QQQ --strategy return    # 12-1 return momentum
python momentum_backtest.py --cost-bps 20                     # stress the costs
python momentum_backtest.py --synthetic                       # offline demo with fake data
```

Outputs: a printed performance table, `momentum_backtest.png` (chart) and `backtest_results.csv` (daily numbers).

## Options

| Flag | Default | Meaning |
|------|---------|---------|
| `--ticker` | `SPY` | Asset to test |
| `--start` / `--end` | `2015-01-01` / today | Backtest period |
| `--strategy` | `ma` | `ma` (crossover) or `return` (12-1 momentum) |
| `--fast` / `--slow` | `50` / `200` | Moving-average windows (days) |
| `--lookback` / `--skip` | `252` / `21` | Return-momentum windows (days) |
| `--cost-bps` | `5` | Cost per unit of turnover, in basis points |
| `--synthetic` | off | Use fake data (offline; results are not real) |

## Limitations

- One asset, one history: results do not generalise by themselves.
- Parameters were not optimised on purpose (textbook values), but any tuning after seeing results risks overfitting.
- No taxes, market impact or slippage beyond the flat cost; risk-free rate set to zero in the Sharpe ratio.
- Backtests measure the past, not the future.

## Next

[Module 2: Monte Carlo Risk Simulator.](02-monte-carlo)

*Educational project, not investment advice.*
