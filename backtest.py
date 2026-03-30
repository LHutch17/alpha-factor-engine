"""
backtest.py — Backtesting Engine with Performance Analytics
============================================================
Simulates the strategy over historical data with quarterly
rebalancing, transaction costs, and participation filter.
"""

import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

import config

logger = logging.getLogger("Backtest")


class BacktestEngine:
    """Full backtesting engine with performance reporting."""

    def __init__(
        self,
        prices: pd.DataFrame,
        benchmark_spy: pd.Series,
        benchmark_vt: Optional[pd.Series] = None,
    ):
        self.prices = prices
        self.benchmark_spy = benchmark_spy
        self.benchmark_vt = benchmark_vt
        self.results = None

    def run(
        self,
        portfolio_snapshots: List[Dict],
        start_date: str = None,
        end_date: str = None,
    ) -> Dict:
        """
        Run backtest from portfolio snapshots.

        portfolio_snapshots: list of {
          "date": str (YYYY-MM-DD),
          "holdings": {ticker: weight},
          "cash": float,
          "transaction_costs": float,
        }
        """
        start = pd.Timestamp(start_date or config.BACKTEST_START)
        end = pd.Timestamp(end_date or config.BACKTEST_END)

        # Align all data
        dates = self.prices.index
        dates = dates[(dates >= start) & (dates <= end)]

        if len(dates) < 20:
            logger.error("Insufficient data for backtest")
            return {}

        # Build portfolio return series
        port_values = [1.0]
        port_dates = [dates[0]]

        current_holdings = {}
        current_cash = 1.0
        snapshot_idx = 0
        total_costs = 0.0

        # Convert snapshots to sorted list by date
        snapshots_sorted = sorted(portfolio_snapshots, key=lambda x: x["date"])

        for i in range(1, len(dates)):
            date = dates[i]
            prev_date = dates[i - 1]

            # Check for rebalance
            while snapshot_idx < len(snapshots_sorted):
                snap_date = pd.Timestamp(snapshots_sorted[snapshot_idx]["date"])
                if snap_date <= date:
                    snap = snapshots_sorted[snapshot_idx]
                    current_holdings = snap["holdings"]
                    current_cash = snap.get("cash", 0.0)
                    total_costs += snap.get("transaction_costs", 0.0)
                    snapshot_idx += 1
                else:
                    break

            # Calculate daily return
            daily_return = 0.0
            invested_weight = 0.0

            for ticker, weight in current_holdings.items():
                if ticker in self.prices.columns:
                    p_today = self.prices.loc[date, ticker] if date in self.prices.index else np.nan
                    p_prev = self.prices.loc[prev_date, ticker] if prev_date in self.prices.index else np.nan

                    if pd.notna(p_today) and pd.notna(p_prev) and p_prev > 0:
                        ret = (p_today / p_prev) - 1
                        daily_return += weight * ret
                        invested_weight += weight

            # Cash earns nothing
            port_value = port_values[-1] * (1 + daily_return)
            port_values.append(port_value)
            port_dates.append(date)

        # Build series
        portfolio = pd.Series(port_values, index=port_dates, name="Portfolio")

        # Benchmark returns
        spy = self._align_benchmark(self.benchmark_spy, port_dates)
        vt = self._align_benchmark(self.benchmark_vt, port_dates) if self.benchmark_vt is not None else None

        self.results = {
            "portfolio": portfolio,
            "spy": spy,
            "vt": vt,
            "total_costs": total_costs,
        }

        return self._compute_stats()

    def _align_benchmark(self, bench: pd.Series, dates: list) -> pd.Series:
        """Align benchmark to portfolio dates, normalized to start at 1.0."""
        if bench is None or bench.empty:
            return None
        aligned = bench.reindex(dates, method="ffill")
        if aligned.iloc[0] > 0:
            aligned = aligned / aligned.iloc[0]
        return aligned

    def _compute_stats(self) -> Dict:
        """Compute comprehensive performance statistics."""
        p = self.results["portfolio"]
        spy = self.results["spy"]
        vt = self.results["vt"]

        stats = {"portfolio": self._calc_perf(p, "Portfolio")}
        if spy is not None:
            stats["spy"] = self._calc_perf(spy, "S&P 500")
        if vt is not None:
            stats["vt"] = self._calc_perf(vt, "FTSE All-World")

        self.results["stats"] = stats
        return stats

    @staticmethod
    def _calc_perf(values: pd.Series, name: str) -> Dict:
        """Calculate performance metrics for a return series."""
        if values is None or len(values) < 2:
            return {}

        total_ret = values.iloc[-1] / values.iloc[0] - 1
        n_years = (values.index[-1] - values.index[0]).days / 365.25
        ann_ret = (1 + total_ret) ** (1 / max(n_years, 0.01)) - 1

        daily_rets = values.pct_change().dropna()
        ann_vol = daily_rets.std() * np.sqrt(252)
        sharpe = ann_ret / ann_vol if ann_vol > 0 else 0

        # Max drawdown
        peak = values.expanding().max()
        drawdown = (values / peak) - 1
        max_dd = drawdown.min()

        return {
            "name": name,
            "total_return": round(total_ret * 100, 2),
            "annualized_return": round(ann_ret * 100, 2),
            "annualized_vol": round(ann_vol * 100, 2),
            "sharpe_ratio": round(sharpe, 3),
            "max_drawdown": round(max_dd * 100, 2),
            "n_years": round(n_years, 1),
        }

    # ─── PLOTTING ─────────────────────────────────────────────────────────
    def plot(self, save_path: str = None):
        """Generate performance plots."""
        if not self.results:
            logger.error("No results to plot. Run backtest first.")
            return

        fig, axes = plt.subplots(3, 1, figsize=(14, 16), gridspec_kw={"height_ratios": [3, 1.5, 1.5]})

        # ── Equity Curve ──────────────────────────────────────────────────
        ax1 = axes[0]
        p = self.results["portfolio"]
        ax1.plot(p.index, p.values, label="Portfolio", linewidth=2, color="#1a73e8")

        if self.results["spy"] is not None:
            s = self.results["spy"]
            ax1.plot(s.index, s.values, label="S&P 500", linewidth=1.5, color="#ea4335", alpha=0.8)

        if self.results["vt"] is not None:
            v = self.results["vt"]
            ax1.plot(v.index, v.values, label="FTSE All-World", linewidth=1.5, color="#34a853", alpha=0.8)

        ax1.set_title("Equity Curve", fontsize=14, fontweight="bold")
        ax1.set_ylabel("Growth of $1")
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

        # ── Drawdown ─────────────────────────────────────────────────────
        ax2 = axes[1]
        peak = p.expanding().max()
        dd = (p / peak - 1) * 100
        ax2.fill_between(dd.index, dd.values, 0, color="#ea4335", alpha=0.4)
        ax2.plot(dd.index, dd.values, color="#ea4335", linewidth=1)
        ax2.set_title("Drawdown", fontsize=14, fontweight="bold")
        ax2.set_ylabel("Drawdown %")
        ax2.grid(True, alpha=0.3)
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

        # ── Rolling 12-Month Return ──────────────────────────────────────
        ax3 = axes[2]
        rolling_ret = (p / p.shift(252) - 1) * 100
        ax3.plot(rolling_ret.index, rolling_ret.values, label="Portfolio", color="#1a73e8", linewidth=1.5)

        if self.results["spy"] is not None:
            s = self.results["spy"]
            spy_roll = (s / s.shift(252) - 1) * 100
            ax3.plot(spy_roll.index, spy_roll.values, label="S&P 500", color="#ea4335", alpha=0.7, linewidth=1)

        ax3.axhline(y=0, color="black", linewidth=0.5)
        ax3.set_title("Rolling 12-Month Return", fontsize=14, fontweight="bold")
        ax3.set_ylabel("Return %")
        ax3.legend(fontsize=10)
        ax3.grid(True, alpha=0.3)
        ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

        plt.tight_layout()

        save_to = save_path or str(config.OUTPUT_DIR / "backtest_results.png")
        plt.savefig(save_to, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Charts saved to {save_to}")

    def print_report(self):
        """Print formatted performance report to console."""
        if not self.results or "stats" not in self.results:
            print("No results available.")
            return

        stats = self.results["stats"]
        print("\n" + "=" * 70)
        print("  BACKTEST PERFORMANCE REPORT")
        print("=" * 70)
        print(f"  {'Metric':<25} {'Portfolio':>12} {'S&P 500':>12} {'All-World':>12}")
        print("-" * 70)

        metrics = [
            ("Total Return (%)", "total_return"),
            ("Annualized Return (%)", "annualized_return"),
            ("Annualized Vol (%)", "annualized_vol"),
            ("Sharpe Ratio", "sharpe_ratio"),
            ("Max Drawdown (%)", "max_drawdown"),
        ]

        for label, key in metrics:
            port = stats.get("portfolio", {}).get(key, "N/A")
            spy = stats.get("spy", {}).get(key, "N/A")
            vt = stats.get("vt", {}).get(key, "N/A")

            p_str = f"{port}" if isinstance(port, str) else f"{port:>12.2f}" if isinstance(port, (int, float)) else "N/A"
            s_str = f"{spy}" if isinstance(spy, str) else f"{spy:>12.2f}" if isinstance(spy, (int, float)) else "N/A"
            v_str = f"{vt}" if isinstance(vt, str) else f"{vt:>12.2f}" if isinstance(vt, (int, float)) else "N/A"

            print(f"  {label:<25} {p_str:>12} {s_str:>12} {v_str:>12}")

        print("=" * 70)
        print(f"  Total Transaction Costs: {self.results.get('total_costs', 0):.4%}")
        print("=" * 70 + "\n")
