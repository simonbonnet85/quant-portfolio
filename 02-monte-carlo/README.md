# Module 02 — Monte Carlo Risk Simulator

Turns one forecast into thousands of possible futures: measure how SPY behaved historically, simulate 10,000 five-year paths from two numbers (average return and volatility), and read the **risk** (percentiles, VaR, CVaR, drawdowns) directly off the simulated outcomes.

![Monte Carlo paths](images/01_monte_carlo_paths.png)

## Results: SPY, 2 Jan 2015 – 25 Nov 2026

Geometric Brownian Motion calibrated on SPY's daily log returns (adjusted close, dividends reinvested), 10,000 simulated paths, 5-year horizon (1,260 trading days), seed 42. A historical **bootstrap** (resampling real days) runs next to it as a model-risk check. All figures in %; VaR and CVaR are shown as losses. Full table for every horizon: [`images/risk_summary.csv`](images/risk_summary.csv).

| | GBM (Normal) | Bootstrap |
|---|---:|---:|
| 1-year 5th percentile | −15.8% | −15.9% |
| 1-year median | 13.5% | 13.0% |
| 1-year 95th percentile | 50.7% | 51.3% |
| Probability of a loss (1 year) | 24.2% | 25.0% |
| 1-year VaR 95% | 15.8% | 15.9% |
| 1-year CVaR 95% | 21.9% | 22.0% |
| 5-year 5th percentile | −2.3% | −5.1% |
| 5-year median | 83.8% | 82.8% |
| 5-year 95th percentile | 246.3% | 253.1% |
| Probability of a loss (5 years) | 5.7% | 6.4% |
| 1-day CVaR 99% | 2.9% | 4.9% |

What SPY actually did over the same period: CAGR 12.9%, annualised volatility 17.7%, skewness −0.56, excess kurtosis 14.2, worst day −10.9%, best day +10.5%, maximum drawdown −33.7%.

### What the simulation showed

- **The range of outcomes is wide.** Over one year the 5th to 95th percentile is −15.8% to +50.7% (median +13.5%), and about one simulated year in four loses money. Over five years the median is +83.8% and only 5.7% of paths end below their starting value.
- **VaR says where the bad zone starts, CVaR says how bad it is inside it.** The 1-year VaR at 95% is a 15.8% loss; the CVaR is 21.9%, so in the worst 5% of simulated years the average loss is about 22%.
- **The two models agree in the middle and disagree in the tails.** At one month and one year they give almost the same answer (1-year VaR 95%: 15.8% vs 15.9%). They diverge for extreme one-day losses (CVaR 99%: 2.9% vs 4.9%) and for the five-year bad case (5th percentile: −2.3% vs −5.1%). Real returns have fat tails (excess kurtosis 14.2) that the Normal model cannot produce.
- **Volatility is not constant.** The rolling 21-day volatility ranged from under 10% in calm periods to above 90% in early 2020. The model uses one fixed 17.7%.
- **Drawdowns hurt more than final returns suggest.** The median worst drawdown along a simulated 5-year path is −24.5%. SPY's actual worst drawdown since 2015 was −33.7%, but that covers almost twelve years against five simulated, so the comparison is only indicative: a longer window naturally contains deeper falls.

This is not a forecast. It describes what would happen **if the next years looked like the sample used to calibrate the model**. 2015–2026 was a strong period for US equities, which flatters the average return the model uses. Numbers above come from a run on data up to 25 Nov 2026; a later run extends the period and will differ slightly.

![Historical returns and volatility](images/02_historical_returns_volatility.png)

## What it does

1. **Fetch** daily SPY prices with `yfinance` (dividend/split-adjusted close). The download is cached, so later runs reuse exactly the same data.
2. **Compute** daily log returns and estimate their mean (`mu`) and standard deviation (`sigma`). Annualised volatility is `sigma * sqrt(252)`.
3. **Simulate** 10,000 × 1,260 daily returns drawn from `Normal(mu, sigma)` and cumulate them into portfolio paths starting at 1.0 (Geometric Brownian Motion). A second set is built by **bootstrapping** real historical days.
4. **Measure** the 5th / 50th / 95th percentile paths, final-return percentiles, probability of loss, **VaR** and **CVaR** (95% and 99%) at horizons of 1 day, 1 month, 1 year and 5 years, and the worst drawdown along every path.
5. **Check** the simulation against the exact GBM formula and flag any gap above 3%.
6. **Plot** three charts and save `risk_summary.csv`.

## How the risk is read

Listing every possible future is impossible, so the module draws a large random sample and counts. The idea fits in two coin flips: a portfolio of 100 gains 20% or loses 10% each year, so there are four equally likely paths.

![Coin-flip example](images/coin_flip_table.png)

With real daily returns there are far too many paths to list, so 10,000 are simulated. The risk numbers are then simple counts:

```python
cutoff = np.percentile(returns, (1 - confidence) * 100)      # the worst 5% start here
var, cvar = -cutoff, -returns[returns <= cutoff].mean()      # VaR: where the bad zone starts. CVaR: its average loss
max_dd = (paths / running_peak - 1).min(axis=1)              # worst fall from a previous peak, per path
```

![VaR, CVaR and drawdown](images/03_var_cvar.png)

## Sanity check: simulation versus exact maths

Under GBM the final log-return is Normal with mean `mu * T` and standard deviation `sigma * sqrt(T)`, so the exact percentiles are known. The module compares them with the simulated ones:

```python
exact = analytic_percentiles(mu_daily, sigma_daily, n_days, INITIAL_VALUE)
for q, exact_value in exact.items():
    sim_value = np.percentile(paths[:, -1], q)
    err = sim_value / exact_value - 1
    flag = "OK" if abs(err) < 0.03 else "CHECK"
```

It prints the simulated and exact 5th / 50th / 95th percentiles and flags any gap above 3%. A Monte Carlo that cannot reproduce a known answer should not be trusted on an unknown one.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python monte_carlo_simulator.py                            # SPY, 10,000 paths, 5 years
python monte_carlo_simulator.py --sims 50000 --years 10    # more paths, longer horizon
python monte_carlo_simulator.py --seed 1                   # different random numbers
python monte_carlo_simulator.py --demo                     # offline demo with fake data
```

Outputs: a printed sanity check and risk table, three charts and `risk_summary.csv`, all saved in `images/`.

## Options

| Flag | Default | Meaning |
|---|---|---|
| `--sims` | `10000` | Number of simulated paths |
| `--years` | `5` | Simulation horizon in years |
| `--seed` | `42` | Random seed (same seed, same results) |
| `--refresh` | off | Re-download prices instead of using the cache |
| `--demo` | off | Use SYNTHETIC data (offline; charts are labelled as synthetic) |

The ticker (`SPY`), start date (`2015-01-01`), confidence levels and risk horizons are set in the configuration block at the top of the script.

## Limitations

- **Constant volatility and Normal returns.** Real volatility clusters and real returns have fat tails; GBM understates extreme days.
- **The average return is the weakest input.** It is estimated from a strongly rising market (SPY CAGR 12.9%), which makes long-horizon losses look rarer than they may be.
- **One asset, one history.** No costs, taxes or changes in regime.
- **A simulation is not a forecast.** It describes "if the next years behave like the sample".
- **Sampling noise.** With 10,000 paths, tail percentiles carry a few points of noise; more simulations reduce it.

## Next

Module 03: mean-reversion pairs strategy.

*Educational project, not investment advice.*
