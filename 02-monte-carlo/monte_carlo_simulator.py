"""
02 - Monte Carlo Risk Simulator
================================
Quant Portfolio, module 02

The idea
--------
Nobody knows what the market will do over the next 5 years. What we CAN do is
describe the *range* of things that could happen, and how likely each one is.

This module:
  1. measures how a real asset (SPY) behaved historically: average return and
     volatility,
  2. uses those two numbers to simulate thousands of possible futures,
  3. reads the risk directly off the simulated outcomes:
     percentiles (5th / 50th / 95th), probability of loss, VaR and CVaR.

How to run
----------
    python monte_carlo_simulator.py             # real SPY data (Yahoo Finance)
    python monte_carlo_simulator.py --demo      # offline demo, SYNTHETIC data
    python monte_carlo_simulator.py --refresh   # force a fresh download

Outputs (in ./images): 3 PNG charts + risk_summary.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

# =============================================================================
# STEP 1 - CONFIGURATION
# Everything you may want to change lives here, in one place.
# =============================================================================
TICKER = "SPY"                 # same asset as the Momentum module
START_DATE = "2015-01-01"      # same start date as the Momentum module
N_SIMULATIONS = 10_000         # number of simulated futures
HORIZON_YEARS = 5              # how far each simulated future goes
TRADING_DAYS = 252             # trading days in one year
INITIAL_VALUE = 1.0            # portfolio starts at 1.0 (= 100%)
CONFIDENCE_LEVELS = (0.95, 0.99)
RISK_HORIZONS = {"1 day": 1, "1 month": 21, "1 year": 252, "5 years": 1260}
VAR_HORIZON_DAYS = 252         # horizon shown in the VaR / CVaR chart
N_PATHS_DRAWN = 3_000          # paths DRAWN (all 10,000 are used for stats)
ROLLING_WINDOW = 21            # ~1 month, for rolling volatility
SEED = 42                      # fixes the random numbers -> reproducible results

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "images"

# Visual theme. Keep this block identical across all modules of the portfolio.
THEME = {                   # light theme, colours sampled from the Momentum module chart
    "bg": "#ffffff",        # figure + panel background
    "fill": "#eef2f9",      # light-blue shading (like the 'invested' zones)
    "grid": "#e8eaed",      # grid lines
    "axis": "#d9dfe8",      # axis lines
    "text": "#0f1419",      # main text (near-black)
    "muted": "#555555",     # secondary text, tick labels
    "paths": "#2f5fb3",     # simulated paths and histogram bars (blue)
    "median": "#0f1419",    # median (near-black)
    "p5": "#c0392b",        # 5th percentile / VaR (red = downside)
    "p95": "#2a8c5a",       # 95th percentile (green = upside)
    "accent": "#8a8f98",    # grey: CVaR, actual-history reference
}


def apply_theme() -> None:
    """Push the theme into matplotlib so every chart looks the same."""
    plt.rcParams.update({
        "figure.facecolor": THEME["bg"],
        "axes.facecolor": THEME["bg"],
        "savefig.facecolor": THEME["bg"],
        "axes.edgecolor": THEME["axis"],
        "axes.spines.top": False,          # open frame, like the Momentum chart
        "axes.spines.right": False,
        "axes.labelcolor": THEME["muted"],
        "axes.titlecolor": THEME["text"],
        "axes.titleweight": "bold",
        "axes.titlesize": 12.5,
        "axes.grid": True,
        "axes.axisbelow": True,            # grid lines stay behind bars and lines
        "grid.color": THEME["grid"],
        "grid.linewidth": 0.8,
        "xtick.color": THEME["muted"],
        "ytick.color": THEME["muted"],
        "text.color": THEME["text"],
        "legend.frameon": False,           # frameless legend
        "legend.labelcolor": THEME["text"],
        "font.size": 10.5,
        "font.family": "DejaVu Sans",
    })


# =============================================================================
# STEP 2 - GET THE DATA
# =============================================================================
def make_demo_prices(start: str, end: str = "2026-11-24", seed: int = 141) -> pd.Series:
    """
    SYNTHETIC SPY-like prices, only used with --demo (to test the pipeline
    offline). Volatility clusters (GARCH-style) and shocks have fat tails
    (Student-t), like real markets. THESE ARE NOT REAL PRICES.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)
    omega, alpha, beta, drift, dof = 2.4e-6, 0.10, 0.88, 0.0005, 5
    shocks = rng.standard_t(dof, size=n) / np.sqrt(dof / (dof - 2))  # unit variance
    variance = omega / (1 - alpha - beta)
    returns = np.empty(n)
    for i in range(n):
        eps = np.sqrt(variance) * shocks[i]
        returns[i] = drift + eps
        variance = omega + alpha * eps ** 2 + beta * variance
    return pd.Series(100 * np.exp(np.cumsum(returns)), index=dates, name=f"{TICKER}_DEMO")


def load_prices(ticker: str, start: str, demo: bool = False, refresh: bool = False) -> pd.Series:
    """Download adjusted closing prices (cached in ./data after the first run)."""
    if demo:
        return make_demo_prices(start)

    DATA_DIR.mkdir(exist_ok=True)
    cache = DATA_DIR / f"{ticker}_{start}.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache, index_col=0, parse_dates=True).iloc[:, 0]

    import yfinance as yf  # imported here so --demo works without it

    raw = yf.download(ticker, start=start, auto_adjust=True, progress=False)
    if raw.empty:
        raise RuntimeError(
            "No data downloaded. Check your internet connection, "
            "or run with --demo to test the pipeline on synthetic data."
        )
    close = raw["Close"]
    if isinstance(close, pd.DataFrame):      # newer yfinance returns 1 column per ticker
        close = close.iloc[:, 0]
    prices = close.dropna().rename(ticker)
    prices.to_csv(cache)
    return prices


# =============================================================================
# STEP 3 - HISTORICAL RETURNS AND VOLATILITY
# =============================================================================
def compute_log_returns(prices: pd.Series) -> pd.Series:
    """Daily log return = ln(price_today / price_yesterday)."""
    return np.log(prices / prices.shift(1)).dropna()


def historical_stats(prices: pd.Series, log_returns: pd.Series) -> dict:
    """The few numbers that describe the past, and that will drive the simulation."""
    mu_daily = log_returns.mean()
    sigma_daily = log_returns.std(ddof=1)
    years = (prices.index[-1] - prices.index[0]).days / 365.25
    drawdown = prices / prices.cummax() - 1
    return {
        "start": prices.index[0].date(),
        "end": prices.index[-1].date(),
        "n_days": len(log_returns),
        "mu_daily": mu_daily,
        "sigma_daily": sigma_daily,
        "cagr": (prices.iloc[-1] / prices.iloc[0]) ** (1 / years) - 1,
        "ann_vol": sigma_daily * np.sqrt(TRADING_DAYS),
        "skew": log_returns.skew(),
        "excess_kurtosis": log_returns.kurt(),
        "worst_day": np.expm1(log_returns.min()),
        "best_day": np.expm1(log_returns.max()),
        "max_drawdown": drawdown.min(),
    }


# =============================================================================
# STEP 4 - THE MONTE CARLO ENGINE
# =============================================================================
def shocks_to_paths(shocks: np.ndarray, initial_value: float) -> np.ndarray:
    """
    Turn daily log-returns (one row = one simulated future) into portfolio values.
    cumsum adds the daily log-returns up; exp converts back to a price level.
    Result shape: (n_simulations, n_days + 1); column 0 is the starting value.
    """
    n_sims, n_days = shocks.shape
    paths = np.empty((n_sims, n_days + 1))
    paths[:, 0] = initial_value
    paths[:, 1:] = initial_value * np.exp(np.cumsum(shocks, axis=1))
    return paths


def simulate_gbm(mu_daily, sigma_daily, n_sims, n_days, rng, initial_value=INITIAL_VALUE):
    """
    Main model (Geometric Brownian Motion): every daily log-return is drawn
    from a Normal distribution with the historical mean and volatility.
    """
    shocks = rng.normal(loc=mu_daily, scale=sigma_daily, size=(n_sims, n_days))
    return shocks_to_paths(shocks, initial_value)


def simulate_bootstrap(log_returns, n_sims, n_days, rng, initial_value=INITIAL_VALUE):
    """
    Comparison model (historical bootstrap): every daily return is a day picked
    at random (with replacement) from the real history. It keeps the fat tails
    the Normal distribution misses.
    """
    idx = rng.integers(0, len(log_returns), size=(n_sims, n_days))
    return shocks_to_paths(log_returns.to_numpy()[idx], initial_value)


def analytic_percentiles(mu_daily, sigma_daily, n_days, initial_value, qs=(5, 50, 95)):
    """
    Under GBM the answer has a closed form: the final log-return is Normal with
    mean mu*T and standard deviation sigma*sqrt(T). We use it to check the
    simulation is correct.
    """
    normal = NormalDist()
    return {
        q: initial_value * np.exp(mu_daily * n_days + normal.inv_cdf(q / 100) * sigma_daily * np.sqrt(n_days))
        for q in qs
    }


# =============================================================================
# STEP 5 - READ THE RISK OFF THE SIMULATIONS
# =============================================================================
def percentile_bands(paths: np.ndarray, qs=(5, 50, 95)) -> np.ndarray:
    """5th / 50th / 95th percentile of the portfolio value at EVERY point in time."""
    return np.percentile(paths, qs, axis=0)


def var_cvar(returns: np.ndarray, confidence: float) -> tuple[float, float]:
    """
    VaR  : the loss we do not expect to exceed, with `confidence` probability.
    CVaR : the average loss in the cases where that VaR level IS exceeded.
    Both are returned as positive numbers when they are losses.
    """
    cutoff = np.percentile(returns, (1 - confidence) * 100)
    return -cutoff, -returns[returns <= cutoff].mean()


def max_drawdowns(paths: np.ndarray) -> np.ndarray:
    """Worst peak-to-trough fall experienced along each simulated path."""
    running_peak = np.maximum.accumulate(paths, axis=1)
    return (paths / running_peak - 1).min(axis=1)


def risk_table(paths: np.ndarray, model: str, initial_value: float) -> pd.DataFrame:
    """One row per horizon: return percentiles, probability of loss, VaR, CVaR (in %)."""
    rows = []
    for label, days in RISK_HORIZONS.items():
        if days >= paths.shape[1]:
            continue
        ret = paths[:, days] / initial_value - 1
        row = {
            "model": model,
            "horizon": label,
            "P5": np.percentile(ret, 5),
            "P50": np.percentile(ret, 50),
            "P95": np.percentile(ret, 95),
            "prob_loss": (ret < 0).mean(),
        }
        for c in CONFIDENCE_LEVELS:
            var, cvar = var_cvar(ret, c)
            row[f"VaR{int(c * 100)}"] = var
            row[f"CVaR{int(c * 100)}"] = cvar
        rows.append(row)
    table = pd.DataFrame(rows)
    numeric = table.columns.difference(["model", "horizon"])
    table[numeric] = (table[numeric] * 100).round(1)       # shown in %
    return table


# =============================================================================
# STEP 6 - CHARTS
# =============================================================================
def pct_axis(ax, axis="x") -> None:
    fmt = FuncFormatter(lambda v, _: f"{v:.0f}%")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def add_footer(fig, text: str, demo: bool) -> None:
    color = THEME["p5"] if demo else THEME["muted"]
    fig.text(0.5, 0.012, text, ha="center", va="bottom", fontsize=8.5, color=color)


def plot_paths_and_distribution(paths, bands, footer, demo, out_file):
    """Chart 1 - the main result: simulated paths + distribution of final returns."""
    n_days = paths.shape[1] - 1
    years = np.arange(n_days + 1) / TRADING_DAYS
    final_ret = (paths[:, -1] / INITIAL_VALUE - 1) * 100
    p5, p50, p95 = np.percentile(final_ret, [5, 50, 95])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.4), gridspec_kw={"width_ratios": [1.1, 1]})

    # --- Left: paths. LineCollection draws thousands of lines quickly.
    drawn = paths[:N_PATHS_DRAWN]
    segments = np.stack([np.broadcast_to(years, drawn.shape), drawn], axis=-1)
    ax1.fill_between(years, bands[0], bands[2], color=THEME["fill"], zorder=0)   # 5th-95th band
    ax1.add_collection(LineCollection(segments, colors=THEME["paths"], linewidths=0.4, alpha=0.025))
    ax1.plot(years, bands[2], color=THEME["p95"], ls="--", lw=1.8)
    ax1.plot(years, bands[1], color=THEME["median"], lw=2.2)
    ax1.plot(years, bands[0], color=THEME["p5"], ls="--", lw=1.8)
    ax1.set_xlim(0, years[-1])
    ax1.set_ylim(max(0, np.percentile(paths[:, -1], 0.3) * 0.9), bands[2, -1] * 1.12)
    ax1.set_title("Monte Carlo Portfolio Paths")
    ax1.set_xlabel("Time (Years)")
    ax1.set_ylabel("Portfolio Value")
    ax1.legend(
        handles=[
            Line2D([], [], color=THEME["paths"], lw=2.5, label="Simulated paths"),
            Line2D([], [], color=THEME["median"], lw=2.2, label="Median (50th)"),
            Line2D([], [], color=THEME["p5"], lw=1.8, ls="--", label="5th percentile"),
            Line2D([], [], color=THEME["p95"], lw=1.8, ls="--", label="95th percentile"),
        ],
        loc="upper left",
    )

    # --- Right: histogram of final returns (extreme 0.5% right tail clipped for readability)
    lo, hi = np.percentile(final_ret, [0.1, 99.5])
    ax2.hist(final_ret, bins=60, range=(lo, hi), color=THEME["paths"], edgecolor=THEME["bg"], linewidth=0.4)
    for value, color in ((p5, THEME["p5"]), (p50, THEME["median"]), (p95, THEME["p95"])):
        ax2.axvline(value, color=color, ls="--", lw=1.8)
    ax2.set_title(f"Return Distribution at {n_days // TRADING_DAYS} Years")
    ax2.set_xlabel("Portfolio Return")
    ax2.set_ylabel("Frequency")
    pct_axis(ax2)
    ax2.legend(
        handles=[
            Line2D([], [], color=THEME["p5"], ls="--", lw=1.8, label=f"5th percentile ({p5:+.0f}%)"),
            Line2D([], [], color=THEME["median"], ls="--", lw=1.8, label=f"50th percentile ({p50:+.0f}%)"),
            Line2D([], [], color=THEME["p95"], ls="--", lw=1.8, label=f"95th percentile ({p95:+.0f}%)"),
        ],
        loc="upper right",
    )

    add_footer(fig, footer, demo)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out_file, dpi=170)
    plt.close(fig)


def plot_historical(prices, log_returns, stats, footer, demo, out_file):
    """Chart 2 - what the past looked like: daily returns, rolling volatility, distribution."""
    fig = plt.figure(figsize=(15, 7.2))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.6, 1], hspace=0.28, wspace=0.18)
    ax_ret = fig.add_subplot(gs[0, 0])
    ax_vol = fig.add_subplot(gs[1, 0], sharex=ax_ret)
    ax_hist = fig.add_subplot(gs[:, 1])

    daily_pct = np.expm1(log_returns) * 100
    ax_ret.plot(daily_pct.index, daily_pct, color=THEME["paths"], lw=0.7)
    ax_ret.axhline(0, color=THEME["muted"], lw=0.8)
    ax_ret.set_title(f"{TICKER} Daily Returns")
    ax_ret.set_ylabel("Daily return")
    pct_axis(ax_ret, "y")
    plt.setp(ax_ret.get_xticklabels(), visible=False)

    rolling_vol = log_returns.rolling(ROLLING_WINDOW).std() * np.sqrt(TRADING_DAYS) * 100
    ax_vol.plot(rolling_vol.index, rolling_vol, color=THEME["paths"], lw=1.3, label=f"Rolling {ROLLING_WINDOW}-day volatility")
    ax_vol.axhline(stats["ann_vol"] * 100, color=THEME["median"], ls="--", lw=1.5,
                   label=f"Full-period volatility ({stats['ann_vol'] * 100:.1f}%)")
    ax_vol.set_title("Annualised Volatility (it is NOT constant)")
    ax_vol.set_ylabel("Volatility")
    pct_axis(ax_vol, "y")
    ax_vol.legend(loc="upper right")

    # Distribution of daily returns vs the Normal curve with the same mean and std
    lo, hi = -5, 5
    ax_hist.hist(daily_pct, bins=80, range=(lo, hi), density=True, color=THEME["paths"],
                 edgecolor=THEME["bg"], linewidth=0.3)
    m, s = daily_pct.mean(), daily_pct.std()
    x = np.linspace(lo, hi, 400)
    ax_hist.plot(x, np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi)),
                 color=THEME["median"], lw=1.8, label="Normal fit")
    ax_hist.set_title("Distribution of Daily Returns")
    ax_hist.set_xlabel("Daily return")
    ax_hist.set_ylabel("Density")
    pct_axis(ax_hist)
    ax_hist.legend(loc="upper right", fontsize=9.5)
    rows = [
        ("CAGR", f"{stats['cagr'] * 100:.1f}%"),
        ("Volatility (ann.)", f"{stats['ann_vol'] * 100:.1f}%"),
        ("Skewness", f"{stats['skew']:.2f}"),
        ("Excess kurtosis", f"{stats['excess_kurtosis']:.1f}"),
        ("Worst day", f"{stats['worst_day'] * 100:.1f}%"),
        ("Best day", f"{stats['best_day'] * 100:.1f}%"),
        ("Max drawdown", f"{stats['max_drawdown'] * 100:.1f}%"),
    ]
    facts = "\n".join(f"{label:<18}{value:>8}" for label, value in rows)
    ax_hist.set_ylim(0, ax_hist.get_ylim()[1] * 1.3)   # headroom for the legend
    ax_hist.text(0.03, 0.97, facts, transform=ax_hist.transAxes, va="top", ha="left",
                 family="monospace", fontsize=9.5, color=THEME["text"],
                 bbox=dict(boxstyle="round,pad=0.5", fc=THEME["bg"], ec=THEME["grid"]))

    fig.suptitle("Historical Returns & Volatility", fontsize=14, fontweight="bold", color=THEME["text"])
    add_footer(fig, footer, demo)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.9, bottom=0.115)
    fig.savefig(out_file, dpi=170)
    plt.close(fig)


def plot_var_cvar(paths, hist_max_dd, footer, demo, out_file):
    """Chart 3 - the risk: VaR / CVaR on the 1-year distribution + drawdown distribution."""
    ret = (paths[:, VAR_HORIZON_DAYS] / INITIAL_VALUE - 1) * 100
    var95, cvar95 = (v * 100 for v in var_cvar(ret / 100, 0.95))
    cutoff = -var95

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2))

    # --- Left: 1-year return distribution with the worst 5% shaded
    lo, hi = np.percentile(ret, [0.1, 99.7])
    bins = np.linspace(lo, hi, 71)
    counts, edges = np.histogram(ret, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    colors = [THEME["p5"] if c <= cutoff else THEME["paths"] for c in centers]
    ax1.bar(centers, counts, width=np.diff(edges), color=colors, edgecolor=THEME["bg"], linewidth=0.4)
    ax1.axvline(cutoff, color=THEME["p5"], ls="--", lw=2)
    ax1.axvline(-cvar95, color=THEME["accent"], ls="--", lw=2)
    ax1.axvline(0, color=THEME["muted"], lw=0.9)
    ax1.set_title(f"{VAR_HORIZON_DAYS // TRADING_DAYS}-Year Return Distribution: VaR & CVaR (95%)")
    ax1.set_xlabel("Portfolio Return")
    ax1.set_ylabel("Frequency")
    pct_axis(ax1)
    ax1.legend(
        handles=[
            Line2D([], [], color=THEME["p5"], ls="--", lw=2, label=f"VaR 95%: {var95:.1f}% loss"),
            Line2D([], [], color=THEME["accent"], ls="--", lw=2, label=f"CVaR 95%: {cvar95:.1f}% loss"),
        ],
        loc="upper right",
    )
    ax1.text(0.97, 0.80, "Red bars = worst 5% of\nsimulated outcomes", transform=ax1.transAxes,
             va="top", ha="right", color=THEME["p5"], fontsize=10)

    # --- Right: distribution of the worst fall along each path
    dd = max_drawdowns(paths) * 100
    ax2.hist(dd, bins=60, color=THEME["paths"], edgecolor=THEME["bg"], linewidth=0.4)
    ax2.axvline(np.median(dd), color=THEME["median"], ls="--", lw=2)
    ax2.axvline(hist_max_dd * 100, color=THEME["accent"], ls=":", lw=2.6)
    ax2.set_title(f"Worst Drawdown Along Each {paths.shape[1] // TRADING_DAYS}-Year Path")
    ax2.set_xlabel("Maximum drawdown")
    ax2.set_ylabel("Frequency")
    pct_axis(ax2)
    ax2.legend(
        handles=[
            Line2D([], [], color=THEME["median"], ls="--", lw=2, label=f"Simulated median ({np.median(dd):.1f}%)"),
            Line2D([], [], color=THEME["accent"], ls=":", lw=2.6, label=f"Actual {TICKER} history ({hist_max_dd * 100:.1f}%)"),
        ],
        loc="upper left",
    )

    add_footer(fig, footer, demo)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out_file, dpi=170)
    plt.close(fig)


# =============================================================================
# STEP 7 - PUT IT ALL TOGETHER
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser(description="Monte Carlo Risk Simulator")
    p.add_argument("--demo", action="store_true", help="use SYNTHETIC data (offline test)")
    p.add_argument("--refresh", action="store_true", help="re-download prices")
    p.add_argument("--sims", type=int, default=N_SIMULATIONS)
    p.add_argument("--years", type=int, default=HORIZON_YEARS)
    p.add_argument("--seed", type=int, default=SEED)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    apply_theme()
    OUTPUT_DIR.mkdir(exist_ok=True)

    # 1) data -> returns -> historical stats
    prices = load_prices(TICKER, START_DATE, demo=args.demo, refresh=args.refresh)
    log_returns = compute_log_returns(prices)
    stats = historical_stats(prices, log_returns)

    print(f"\n=== Historical statistics: {TICKER} ({stats['start']} -> {stats['end']}, {stats['n_days']} days) ===")
    print(f"CAGR {stats['cagr']:.1%} | volatility {stats['ann_vol']:.1%} | "
          f"skew {stats['skew']:.2f} | excess kurtosis {stats['excess_kurtosis']:.1f} | "
          f"max drawdown {stats['max_drawdown']:.1%}")

    # 2) simulate
    rng = np.random.default_rng(args.seed)
    n_days = args.years * TRADING_DAYS
    paths = simulate_gbm(stats["mu_daily"], stats["sigma_daily"], args.sims, n_days, rng)
    paths_boot = simulate_bootstrap(log_returns, args.sims, n_days, rng)

    # 3) sanity check against the closed-form GBM answer
    exact = analytic_percentiles(stats["mu_daily"], stats["sigma_daily"], n_days, INITIAL_VALUE)
    print(f"\n=== Sanity check: simulated vs exact percentiles of final value ({args.sims:,} paths) ===")
    for q, exact_value in exact.items():
        sim_value = np.percentile(paths[:, -1], q)
        err = sim_value / exact_value - 1
        flag = "OK" if abs(err) < 0.03 else "CHECK"
        print(f"P{q:<3} simulated {sim_value:6.3f} | exact {exact_value:6.3f} | error {err:+.2%}  {flag}")

    # 4) risk tables
    table = pd.concat([risk_table(paths, "GBM (Normal)", INITIAL_VALUE),
                       risk_table(paths_boot, "Bootstrap", INITIAL_VALUE)], ignore_index=True)
    print("\n=== Risk summary, all figures in % (VaR / CVaR: positive = loss) ===")
    print(table.to_string(index=False))
    table.to_csv(OUTPUT_DIR / "risk_summary.csv", index=False)

    # 5) charts
    source = "SYNTHETIC DEMO DATA, NOT REAL PRICES" if args.demo else f"{TICKER} adjusted close, Yahoo Finance"
    footer = (f"{source} | {stats['start']} to {stats['end']} | {args.sims:,} simulations | "
              f"GBM calibrated on historical daily log-returns | seed {args.seed}")
    bands = percentile_bands(paths)
    plot_paths_and_distribution(paths, bands, footer, args.demo, OUTPUT_DIR / "01_monte_carlo_paths.png")
    plot_historical(prices, log_returns, stats, footer, args.demo, OUTPUT_DIR / "02_historical_returns_volatility.png")
    plot_var_cvar(paths, stats["max_drawdown"], footer, args.demo, OUTPUT_DIR / "03_var_cvar.png")
    print(f"\nDone. Charts and risk_summary.csv saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
