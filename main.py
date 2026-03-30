"""
main.py — Alpha Factor Engine: Main Orchestrator
==================================================
Production-grade multi-factor stock selection and portfolio management
system. Designed to outperform S&P 500 and FTSE All-World through
disciplined, repeatable quantitative processes.

Usage:
    python main.py                  # Full run: score + portfolio + export
    python main.py --backtest       # Run backtest
    python main.py --quick          # Quick run with US stocks only
"""

import argparse
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import config
from data_loader import DataLoader
from factor_model import FactorModel
from earnings_revision import EarningsRevisionFactor
from regime import RegimeDetector
from portfolio import PortfolioConstructor, RebalanceEngine
from backtest import BacktestEngine

# ─── LOGGING ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(config.LOG_DIR / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("Main")


def parse_args():
    parser = argparse.ArgumentParser(description="Alpha Factor Engine")
    parser.add_argument("--backtest", action="store_true", help="Run backtesting engine")
    parser.add_argument("--quick", action="store_true", help="Quick run (US stocks only)")
    parser.add_argument("--top", type=int, default=20, help="Number of top candidates to display")
    return parser.parse_args()


def run_scoring(quick: bool = False) -> tuple:
    """Run the full scoring pipeline. Returns (ranked_df, prices, benchmark_prices)."""

    # ─── 1. DATA LOADING ─────────────────────────────────────────────────
    loader = DataLoader()

    tickers = config.US_TICKERS if quick else config.ALL_TICKERS
    logger.info(f"{'QUICK' if quick else 'FULL'} RUN: {len(tickers)} tickers")

    universe = loader.load_universe(tickers)
    if universe.empty:
        logger.error("No stocks passed filters. Exiting.")
        sys.exit(1)

    logger.info(f"Universe: {len(universe)} stocks passed filters")

    # ─── 2. PRICE DATA ───────────────────────────────────────────────────
    valid_tickers = universe["ticker"].tolist()
    prices = loader.fetch_price_history(valid_tickers, period="2y")
    benchmark_prices = loader.fetch_benchmark_data(period="2y")

    if prices.empty:
        logger.error("No price data available. Exiting.")
        sys.exit(1)

    # Get benchmark series
    spy_prices = benchmark_prices[config.BENCHMARK_SPY] if config.BENCHMARK_SPY in benchmark_prices.columns else None

    # ─── 3. EARNINGS REVISION FACTOR ─────────────────────────────────────
    logger.info("Computing earnings revision factor (25% weight)...")
    er_factor = EarningsRevisionFactor(loader)
    earnings_scores = er_factor.compute(universe)

    # ─── 4. MULTI-FACTOR SCORING ─────────────────────────────────────────
    model = FactorModel()
    ranked = model.compute_composite(
        universe, prices, benchmark_prices=spy_prices, earnings_scores=earnings_scores
    )

    return ranked, prices, benchmark_prices, loader


def run_regime(benchmark_prices: pd.DataFrame) -> dict:
    """Run market regime detection."""
    detector = RegimeDetector(benchmark_prices)
    return detector.detect()


def run_portfolio(ranked: pd.DataFrame, prices: pd.DataFrame, regime: dict) -> dict:
    """Construct portfolio."""
    constructor = PortfolioConstructor(regime_allocation=regime["allocation"])
    return constructor.construct(ranked, prices)


def export_results(ranked: pd.DataFrame, portfolio: dict, regime: dict, top_n: int = 20):
    """Export all results to CSV and print to console."""

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # ─── FULL RANKED LIST ─────────────────────────────────────────────────
    export_cols = [
        "rank", "ticker", "name", "sector", "market_cap_usd",
        "composite_score", "quality_z", "growth_z", "momentum_z",
        "value_z", "risk_z", "earnings_z",
        "roe", "revenue_growth", "forward_pe", "beta",
        "ret_3m", "ret_6m", "ret_12m", "ann_volatility",
    ]
    available_cols = [c for c in export_cols if c in ranked.columns]
    ranked_export = ranked[available_cols].copy()
    ranked_path = config.OUTPUT_DIR / f"ranked_universe_{timestamp}.csv"
    ranked_export.to_csv(ranked_path, index=False)
    logger.info(f"Ranked universe exported: {ranked_path}")

    # ─── TOP CANDIDATES ───────────────────────────────────────────────────
    top = ranked.head(top_n)
    top_path = config.OUTPUT_DIR / f"top_{top_n}_{timestamp}.csv"
    top[available_cols].to_csv(top_path, index=False)

    # ─── PORTFOLIO ────────────────────────────────────────────────────────
    portfolio_df = pd.DataFrame([
        {"ticker": t, "weight": w}
        for t, w in portfolio["holdings"].items()
    ])
    if not portfolio_df.empty:
        # Merge with ranked data
        portfolio_df = portfolio_df.merge(
            ranked[["ticker", "rank", "composite_score", "sector", "name"]],
            on="ticker", how="left",
        )
        port_path = config.OUTPUT_DIR / f"portfolio_{timestamp}.csv"
        portfolio_df.to_csv(port_path, index=False)
        logger.info(f"Portfolio exported: {port_path}")

    # ─── CONSOLE OUTPUT ──────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("  ALPHA FACTOR ENGINE — RESULTS")
    print("=" * 80)

    print(f"\n  Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"  Universe: {len(ranked)} stocks")
    print(f"  Regime: {regime['regime'].upper()} (Allocation: {regime['allocation']:.0%})")

    print(f"\n  {'─' * 76}")
    print(f"  TOP {top_n} CANDIDATES")
    print(f"  {'─' * 76}")
    print(f"  {'#':>3} {'Ticker':<10} {'Name':<25} {'Score':>7} {'Sector':<18} {'3M Ret':>8}")
    print(f"  {'─' * 76}")

    for _, row in top.iterrows():
        ret_3m = row.get("ret_3m", np.nan)
        ret_str = f"{ret_3m:>7.1%}" if pd.notna(ret_3m) else "    N/A"
        name = str(row.get("name", ""))[:24]
        print(
            f"  {int(row['rank']):>3} {row['ticker']:<10} {name:<25} "
            f"{row['composite_score']:>6.1f} {str(row.get('sector', 'N/A')):<18} {ret_str}"
        )

    print(f"\n  {'─' * 76}")
    print(f"  FINAL PORTFOLIO ({len(portfolio['holdings'])} positions, {portfolio['cash']:.1%} cash)")
    print(f"  {'─' * 76}")
    print(f"  {'Ticker':<10} {'Weight':>8} {'Rank':>6} {'Sector':<20}")
    print(f"  {'─' * 76}")

    for ticker, weight in sorted(portfolio["holdings"].items(), key=lambda x: -x[1]):
        row_data = ranked[ranked["ticker"] == ticker]
        rank = int(row_data["rank"].iloc[0]) if not row_data.empty else "?"
        sector = row_data["sector"].iloc[0] if not row_data.empty else "?"
        print(f"  {ticker:<10} {weight:>7.1%} {rank:>6} {str(sector):<20}")

    print("=" * 80)

    # ─── LOG DECISIONS ────────────────────────────────────────────────────
    decisions_path = config.LOG_DIR / f"decisions_{timestamp}.txt"
    with open(decisions_path, "w") as f:
        f.write(f"Alpha Factor Engine — Decision Log\n")
        f.write(f"Date: {datetime.now().isoformat()}\n")
        f.write(f"Regime: {regime['regime']} ({regime['allocation']:.0%})\n\n")
        for d in portfolio.get("decisions", []):
            f.write(f"{d}\n")
    logger.info(f"Decisions logged: {decisions_path}")


def run_backtest(ranked: pd.DataFrame, prices: pd.DataFrame, benchmark_prices: pd.DataFrame):
    """Run simplified backtest using current scoring as proxy."""

    logger.info("Running backtest simulation...")

    spy = benchmark_prices[config.BENCHMARK_SPY] if config.BENCHMARK_SPY in benchmark_prices.columns else None
    vt = benchmark_prices[config.BENCHMARK_VT] if config.BENCHMARK_VT in benchmark_prices.columns else None

    if spy is None:
        logger.error("SPY data required for backtest")
        return

    # Generate quarterly snapshots from the data we have
    dates = prices.index
    quarterly_dates = pd.date_range(start=dates[0], end=dates[-1], freq="QE")

    snapshots = []
    for qdate in quarterly_dates:
        # Use the ranking we have (this is a simplified forward-looking test)
        # In production, you'd re-score at each quarter with point-in-time data
        top = ranked.head(config.MAX_POSITIONS)
        n = len(top)
        if n == 0:
            continue

        holdings = {}
        weight_each = 0.9 / n  # 90% invested
        for _, row in top.iterrows():
            holdings[row["ticker"]] = round(weight_each, 4)

        snapshots.append({
            "date": qdate.strftime("%Y-%m-%d"),
            "holdings": holdings,
            "cash": round(1.0 - sum(holdings.values()), 4),
            "transaction_costs": len(holdings) * config.TRANSACTION_COST_BPS / 10000 * weight_each,
        })

    if not snapshots:
        logger.error("No snapshots for backtest")
        return

    engine = BacktestEngine(prices, spy, vt)
    stats = engine.run(
        snapshots,
        start_date=dates[0].strftime("%Y-%m-%d"),
        end_date=dates[-1].strftime("%Y-%m-%d"),
    )

    engine.print_report()
    engine.plot()

    return stats


def main():
    args = parse_args()
    start_time = time.time()

    logger.info("=" * 60)
    logger.info("  ALPHA FACTOR ENGINE — Starting")
    logger.info("=" * 60)

    # ─── SCORING ──────────────────────────────────────────────────────────
    ranked, prices, benchmark_prices, loader = run_scoring(quick=args.quick)

    # ─── REGIME ───────────────────────────────────────────────────────────
    regime = run_regime(benchmark_prices)

    # ─── PORTFOLIO ────────────────────────────────────────────────────────
    portfolio = run_portfolio(ranked, prices, regime)

    # ─── SELL DISCIPLINE CHECK ────────────────────────────────────────────
    sell_signals = PortfolioConstructor.check_sell_signals(
        portfolio["holdings"], ranked, prices
    )
    if sell_signals:
        print(f"\n  ⚠  SELL SIGNALS ({len(sell_signals)}):")
        for sig in sell_signals:
            print(f"    [{sig['action'].upper()}] {sig['ticker']}: {sig['reason']}")

    # ─── EXPORT ───────────────────────────────────────────────────────────
    export_results(ranked, portfolio, regime, top_n=args.top)

    # ─── BACKTEST ─────────────────────────────────────────────────────────
    if args.backtest:
        run_backtest(ranked, prices, benchmark_prices)

    elapsed = time.time() - start_time
    logger.info(f"Completed in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
