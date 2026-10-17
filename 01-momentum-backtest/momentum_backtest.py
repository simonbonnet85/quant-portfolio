"""
Momentum Strategy Backtest
==========================

Turns a trading idea ("buy what is going up, step aside when it is not")
into a testable strategy, in 6 steps:

    1. Fetch historical prices
    2. Clean them
    3. Turn the idea into a SIGNAL (moving-average crossover OR return momentum)
    4. Backtest it WITHOUT look-ahead bias (signal computed at t is traded at t+1)
    5. Measure performance (CAGR, volatility, Sharpe, max drawdown...)
    6. Compare against Buy & Hold and plot the result

Usage
-----
    pip install pandas numpy matplotlib yfinance

    python momentum_backtest.py                              # SPY, 50/200 MA crossover
    python momentum_backtest.py --ticker QQQ --strategy return --lookback 252 --skip 21
    python momentum_backtest.py --synthetic                  # offline demo (fake data)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window needed
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

TRADING_DAYS = 252  # trading days in a year (used to annualise)


# ----------------------------------------------------------------------------
# 0. CONFIGURATION: every parameter of the experiment lives in one place
# ----------------------------------------------------------------------------
@dataclass
class Config:
    ticker: str = "SPY"
    start: str = "2015-01-01"        # start of the BACKTEST period
    end: str | None = None           # None = today
    strategy: str = "ma"             # "ma" (moving averages) or "return" (past return)
    fast: int = 50                   # fast moving average (days)
    slow: int = 200                  # slow moving average (days)
    lookback: int = 252              # return momentum: look back ~12 months
    skip: int = 21                   # ...but ignore the most recent ~1 month
    cost_bps: float = 5.0            # transaction cost per unit of turnover (basis points)
    output: str = "momentum_backtest.png"
    synthetic: bool = False          # use fake data (offline demo)

    @property
    def warmup(self) -> int:
        """Days of history needed before the first valid signal."""
        return self.slow if self.strategy == "ma" else self.lookback


# ----------------------------------------------------------------------------
# 1. FETCH DATA
# ----------------------------------------------------------------------------
def make_synthetic_prices(start: pd.Timestamp, end: pd.Timestamp, seed: int = 42) -> pd.DataFrame:
    """Fake prices with bull/bear regimes. ONLY for testing the code offline."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)

    regime = np.zeros(n, dtype=int)  # 0 = bull, 1 = bear
    for i in range(1, n):
        stay = 0.995 if regime[i - 1] == 0 else 0.97
        regime[i] = regime[i - 1] if rng.random() < stay else 1 - regime[i - 1]

    mu = np.where(regime == 0, 0.14, -0.25) / TRADING_DAYS
    sigma = np.where(regime == 0, 0.12, 0.32) / np.sqrt(TRADING_DAYS)
    rets = mu + sigma * rng.standard_normal(n)

    close = 100 * np.exp(np.cumsum(rets))
    # "adjusted close" = total return: add a 1.5%/yr dividend yield back in the past
    t = np.arange(n)
    adj = close * np.exp(-0.015 * (n - 1 - t) / TRADING_DAYS)
    return pd.DataFrame({"Close": close, "Adj Close": adj}, index=dates)


def fetch_prices(cfg: Config) -> pd.DataFrame:
    """Download daily prices, starting EARLIER than cfg.start so the moving
    averages are already 'warmed up' on the first day of the backtest."""
    end = pd.Timestamp(cfg.end) if cfg.end else pd.Timestamp.today().normalize()
    buffer_days = int(cfg.warmup * 1.6) + 10  # calendar days ~ 1.4x trading days
    fetch_start = pd.Timestamp(cfg.start) - pd.Timedelta(days=buffer_days)

    if cfg.synthetic:
        return make_synthetic_prices(fetch_start, end)

    import yfinance as yf  # imported here so --synthetic works without it

    # auto_adjust=False keeps BOTH "Close" (price only) and "Adj Close"
    # (adjusted for dividends and splits = total return)
    raw = yf.download(cfg.ticker, start=fetch_start, end=end, auto_adjust=False, progress=False)
    if raw.empty:
        raise ValueError(f"No data returned for {cfg.ticker}. Check the ticker / internet.")
    if isinstance(raw.columns, pd.MultiIndex):  # newer yfinance versions
        raw.columns = raw.columns.get_level_values(0)
    return raw


# ----------------------------------------------------------------------------
# 2. CLEAN DATA
# ----------------------------------------------------------------------------
def clean_prices(raw: pd.DataFrame) -> pd.DataFrame:
    """Make sure the data is trustworthy before using it."""
    df = raw[["Close", "Adj Close"]].copy()

    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    df = df[~df.index.duplicated(keep="first")].sort_index()  # no duplicate dates, chronological
    df = df.apply(pd.to_numeric, errors="coerce")             # text -> numbers (bad -> NaN)
    df = df.where(df > 0)                                     # prices must be strictly positive
    df = df.ffill(limit=3)                                    # fill short holes (<= 3 days)
    df = df.dropna()                                          # drop whatever is still missing

    extreme = df["Adj Close"].pct_change().abs() > 0.30
    if extreme.any():
        print(f"[warning] {extreme.sum()} daily move(s) > 30% found. Check for data errors:")
        print(df.loc[extreme].index.strftime("%Y-%m-%d").tolist())
    return df


# ----------------------------------------------------------------------------
# 3. SIGNALS: define entry and exit rules
# ----------------------------------------------------------------------------
def compute_signal(price: pd.Series, cfg: Config) -> pd.Series:
    """Returns 1.0 (be invested) or 0.0 (be in cash) for each day.

    The signal at day t uses ONLY prices up to and including day t.
    It is a *decision*, not yet a *position*: see run_backtest.
    """
    if cfg.strategy == "ma":
        # ENTRY: fast average above slow average (short-term trend is stronger)
        # EXIT : fast average falls below slow average
        fast = price.rolling(cfg.fast).mean()
        slow = price.rolling(cfg.slow).mean()
        signal = (fast > slow).astype(float)
        signal[slow.isna()] = 0.0  # not enough history yet -> stay out

    elif cfg.strategy == "return":
        # ENTRY: the asset gained over the last `lookback` days (skipping the
        #        most recent `skip` days, the classic "12-1 month" momentum)
        # EXIT : that past return turns negative
        past_return = price.shift(cfg.skip) / price.shift(cfg.lookback) - 1
        signal = (past_return > 0).astype(float)
        signal[past_return.isna()] = 0.0

    else:
        raise ValueError("strategy must be 'ma' or 'return'")
    return signal


# ----------------------------------------------------------------------------
# 4. BACKTEST (no look-ahead bias)
# ----------------------------------------------------------------------------
def run_backtest(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    price = df["Adj Close"]
    asset_ret = price.pct_change().fillna(0.0)  # daily return of the asset

    signal = compute_signal(price, cfg)

    # THE most important line of the file:
    # the signal is known at the CLOSE of day t, so the earliest we can act is
    # day t+1. Shifting by 1 means: position held during day t+1 = signal of day t.
    position = signal.shift(1).fillna(0.0)

    # Costs: every change of position (buy or sell) costs cost_bps per unit traded
    turnover = position.diff().abs().fillna(0.0)
    costs = turnover * cfg.cost_bps / 10_000

    out = pd.DataFrame(
        {
            "close": df["Close"],
            "asset_ret": asset_ret,
            "signal": signal,
            "position": position,
            "strat_ret": position * asset_ret - costs,  # in cash => 0% return
        }
    )

    # Keep only the requested period (the earlier data was just for warm-up),
    # so the strategy and buy & hold start together on the same day
    out = out.loc[cfg.start:].copy()

    out["strategy"] = (1 + out["strat_ret"]).cumprod()    # growth of 1 invested in the strategy
    out["buy_hold"] = (1 + out["asset_ret"]).cumprod()    # growth of 1 in buy & hold (total return)
    out["price"] = out["close"] / out["close"].iloc[0]    # price only, normalised
    return out


def check_no_lookahead(df: pd.DataFrame, cfg: Config, n_checks: int = 8) -> None:
    """Safety test. Position at day t must be the same whether we compute it on
    the FULL history or only on data up to t. If a signal secretly used future
    data, the two would differ and this would fail."""
    price = df["Adj Close"]
    full_pos = compute_signal(price, cfg).shift(1)
    points = np.linspace(cfg.warmup + 5, len(price) - 1, n_checks).astype(int)
    for i in points:
        truncated = compute_signal(price.iloc[: i + 1], cfg).shift(1).iloc[-1]
        assert truncated == full_pos.iloc[i], f"LOOK-AHEAD BIAS detected at {price.index[i].date()}"
    print(f"[ok] look-ahead check passed on {n_checks} dates")


# ----------------------------------------------------------------------------
# 5. PERFORMANCE METRICS
# ----------------------------------------------------------------------------
def drawdown(equity: pd.Series) -> pd.Series:
    """How far below its previous peak the curve is (0% = at a new high)."""
    return equity / equity.cummax() - 1


def performance_table(out: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for name, ret_col in [("Momentum Strategy", "strat_ret"), ("Buy & Hold", "asset_ret")]:
        r = out[ret_col]
        equity = (1 + r).cumprod()
        years = len(r) / TRADING_DAYS
        cagr = equity.iloc[-1] ** (1 / years) - 1
        vol = r.std() * np.sqrt(TRADING_DAYS)
        sharpe = (r.mean() * TRADING_DAYS) / vol if vol > 0 else np.nan  # risk-free rate = 0
        max_dd = drawdown(equity).min()
        rows[name] = {
            "Total return": equity.iloc[-1] - 1,
            "CAGR": cagr,
            "Volatility": vol,
            "Sharpe": sharpe,
            "Max drawdown": max_dd,
            "Calmar (CAGR/|MDD|)": cagr / abs(max_dd) if max_dd < 0 else np.nan,
        }
    table = pd.DataFrame(rows)
    table.loc["Time invested"] = [out["position"].mean(), 1.0]
    table.loc["Number of entries"] = [(out["position"].diff() > 0).sum(), 1]
    return table


def print_table(table: pd.DataFrame) -> None:
    pct_rows = ["Total return", "CAGR", "Volatility", "Max drawdown", "Time invested"]
    print("\n" + "=" * 58)
    print(f"{'':<22}{'Momentum':>16}{'Buy & Hold':>16}")
    print("-" * 58)
    for label, row in table.iterrows():
        if label in pct_rows:
            a, b = f"{row.iloc[0]:.1%}", f"{row.iloc[1]:.1%}"
        elif label == "Number of entries":
            a, b = f"{int(row.iloc[0])}", f"{int(row.iloc[1])}"
        else:
            a, b = f"{row.iloc[0]:.2f}", f"{row.iloc[1]:.2f}"
        print(f"{label:<22}{a:>16}{b:>16}")
    print("=" * 58)


# ----------------------------------------------------------------------------
# 6. PLOT
# ----------------------------------------------------------------------------
def plot_results(out: pd.DataFrame, cfg: Config) -> None:
    bg, fg, grid, blue = "#161616", "#e6e6e6", "#2c2c2c", "#3b6fd4"

    fig, (ax, ax_dd) = plt.subplots(
        2, 1, figsize=(11, 5.8), sharex=True, gridspec_kw={"height_ratios": [4, 1], "hspace": 0.08}
    )
    fig.patch.set_facecolor(bg)
    for a in (ax, ax_dd):
        a.set_facecolor(bg)
        a.tick_params(colors=fg)
        a.grid(color=grid, linewidth=0.6)
        for s in a.spines.values():
            s.set_color(grid)

    # --- top panel: growth of 1 (log scale, like the reference image)
    ax.plot(out.index, out["strategy"], color=blue, lw=1.6, label="Momentum Strategy")
    ax.plot(out.index, out["buy_hold"], color="white", lw=1.4, label="Buy & Hold")
    ax.plot(out.index, out["price"], color="#cfcfcf", lw=1.2, ls=":", label="Price (Normalized)")
    ax.set_yscale("log")
    lo, hi = out[["strategy", "buy_hold", "price"]].min().min(), out[["strategy", "buy_hold", "price"]].max().max()
    ticks = [t for t in [0.25, 0.5, 1, 2, 4, 8, 16, 32] if lo * 0.8 <= t <= hi * 1.25]
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_ylabel("Normalized Value", color=fg)
    label = f"{cfg.ticker}, SYNTHETIC DATA" if cfg.synthetic else cfg.ticker
    ax.set_title(f"Momentum Strategy Backtest ({label})", color="white", loc="left", fontsize=14, fontweight="bold")
    leg = ax.legend(loc="upper left", frameon=False)
    for text in leg.get_texts():
        text.set_color(fg)

    # --- bottom panel: strategy drawdown (weekly worst point, as bars)
    dd = drawdown(out["strategy"]).resample("W").min()
    ax_dd.bar(dd.index, dd.values, width=5, color=blue)
    ax_dd.set_ylabel("Drawdown", color=fg)
    ax_dd.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax_dd.xaxis.set_major_locator(mdates.YearLocator())
    ax_dd.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.savefig(cfg.output, dpi=160, facecolor=bg, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] chart saved to {cfg.output}")


# ----------------------------------------------------------------------------
# MAIN: chain the 6 steps
# ----------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="Momentum strategy backtest")
    p.add_argument("--ticker", default="SPY")
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--strategy", choices=["ma", "return"], default="ma")
    p.add_argument("--fast", type=int, default=50)
    p.add_argument("--slow", type=int, default=200)
    p.add_argument("--lookback", type=int, default=252)
    p.add_argument("--skip", type=int, default=21)
    p.add_argument("--cost-bps", type=float, default=5.0)
    p.add_argument("--output", default="momentum_backtest.png")
    p.add_argument("--synthetic", action="store_true", help="use fake data (offline demo)")
    a = p.parse_args()

    cfg = Config(
        ticker=a.ticker, start=a.start, end=a.end, strategy=a.strategy, fast=a.fast,
        slow=a.slow, lookback=a.lookback, skip=a.skip, cost_bps=a.cost_bps,
        output=a.output, synthetic=a.synthetic,
    )
    if cfg.synthetic:
        print("[note] SYNTHETIC data: results are NOT real market results.")

    raw = fetch_prices(cfg)                 # 1. fetch
    df = clean_prices(raw)                  # 2. clean
    check_no_lookahead(df, cfg)             # 3-4. sanity test on the signal
    out = run_backtest(df, cfg)             # 4. backtest
    print_table(performance_table(out))     # 5. metrics
    plot_results(out, cfg)                  # 6. chart
    out.to_csv("backtest_results.csv")
    print("[ok] daily results saved to backtest_results.csv")


if __name__ == "__main__":
    main()
