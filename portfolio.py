"""
portfolio.py — Portfolio Construction, Position Sizing & Sell Discipline
========================================================================
Selects top 8-12 stocks, applies constraints, volatility-adjusted sizing,
and implements sell discipline.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import config

logger = logging.getLogger("Portfolio")


class PortfolioConstructor:
    """
    Builds and manages the portfolio:
      - Top N selection from ranked universe
      - Volatility-adjusted position sizing
      - Sector and position concentration limits
      - Participation filter (cash buffer in risk-off)
      - Sell discipline enforcement
    """

    def __init__(self, regime_allocation: float = 1.0):
        self.regime_allocation = regime_allocation

    def construct(
        self,
        ranked_df: pd.DataFrame,
        prices: pd.DataFrame,
        existing_portfolio: Optional[Dict[str, float]] = None,
    ) -> Dict:
        """
        Construct portfolio from ranked DataFrame.

        Returns dict:
          - holdings: {ticker: weight}
          - cash: float
          - decisions: list of decision logs
          - metadata: dict
        """
        decisions = []

        # ─── SELECT CANDIDATES ────────────────────────────────────────────
        candidates = ranked_df.head(config.MAX_POSITIONS * 2).copy()

        if candidates.empty:
            return {"holdings": {}, "cash": 1.0, "decisions": ["No candidates"], "metadata": {}}

        # ─── VOLATILITY-ADJUSTED SIZING ───────────────────────────────────
        # Inverse volatility weighting
        vols = candidates["ann_volatility"].copy()
        vols = vols.fillna(vols.median() if not vols.dropna().empty else 0.20)
        vols = vols.clip(lower=0.05)  # floor at 5% vol

        inv_vol = 1.0 / vols
        raw_weights = inv_vol / inv_vol.sum()

        candidates["raw_weight"] = raw_weights.values

        # ─── APPLY CONSTRAINTS ────────────────────────────────────────────
        selected = []
        sector_exposure = {}
        total_weight = 0.0

        for _, stock in candidates.iterrows():
            if len(selected) >= config.MAX_POSITIONS:
                break

            ticker = stock["ticker"]
            sector = stock.get("sector", "Unknown")
            weight = stock["raw_weight"]

            # Cap individual position
            weight = min(weight, config.MAX_POSITION_WEIGHT)

            # Check sector limit
            current_sector = sector_exposure.get(sector, 0.0)
            if current_sector + weight > config.MAX_SECTOR_WEIGHT:
                weight = max(0, config.MAX_SECTOR_WEIGHT - current_sector)
                if weight < 0.02:  # skip if trivial
                    decisions.append(f"SKIP {ticker}: sector {sector} at limit")
                    continue

            selected.append({"ticker": ticker, "weight": weight, "sector": sector, "rank": stock["rank"]})
            sector_exposure[sector] = current_sector + weight
            total_weight += weight

        # Ensure minimum positions
        if len(selected) < config.MIN_POSITIONS and len(candidates) >= config.MIN_POSITIONS:
            for _, stock in candidates.iterrows():
                if len(selected) >= config.MIN_POSITIONS:
                    break
                if stock["ticker"] not in [s["ticker"] for s in selected]:
                    weight = min(0.05, config.MAX_POSITION_WEIGHT)
                    selected.append({
                        "ticker": stock["ticker"],
                        "weight": weight,
                        "sector": stock.get("sector", "Unknown"),
                        "rank": stock["rank"],
                    })
                    total_weight += weight

        # ─── NORMALIZE TO ALLOCATION ────────────────────────────��─────────
        if total_weight > 0:
            for s in selected:
                s["weight"] = (s["weight"] / total_weight) * self.regime_allocation

        # Re-cap after normalization
        for s in selected:
            s["weight"] = min(s["weight"], config.MAX_POSITION_WEIGHT)

        # Final normalize
        total = sum(s["weight"] for s in selected)
        if total > self.regime_allocation and total > 0:
            for s in selected:
                s["weight"] *= self.regime_allocation / total

        cash = 1.0 - sum(s["weight"] for s in selected)

        holdings = {s["ticker"]: round(s["weight"], 4) for s in selected}

        decisions.append(f"Portfolio: {len(selected)} positions, {cash:.1%} cash")
        for s in selected:
            decisions.append(f"  {s['ticker']}: {s['weight']:.2%} (rank #{s['rank']}, {s['sector']})")

        logger.info(f"Portfolio: {len(holdings)} stocks, {cash:.1%} cash, regime alloc={self.regime_allocation:.0%}")

        return {
            "holdings": holdings,
            "cash": round(cash, 4),
            "decisions": decisions,
            "metadata": {
                "num_positions": len(holdings),
                "regime_allocation": self.regime_allocation,
                "sector_exposure": sector_exposure,
            },
        }

    # ─── SELL DISCIPLINE ──────────────────────────────────────────────────
    @staticmethod
    def check_sell_signals(
        holdings: Dict[str, float],
        ranked_df: pd.DataFrame,
        prices: pd.DataFrame,
        entry_prices: Optional[Dict[str, float]] = None,
    ) -> List[Dict]:
        """
        Check sell signals for current holdings.

        Returns list of sell decisions:
          [{"ticker": str, "reason": str, "action": "sell"|"reduce"}, ...]
        """
        sell_signals = []
        rank_map = dict(zip(ranked_df["ticker"], ranked_df["rank"]))

        for ticker, weight in holdings.items():
            reasons = []

            # 1. Rank decay: dropped out of top 30
            rank = rank_map.get(ticker, 999)
            if rank > config.SELL_RANK_THRESHOLD:
                reasons.append(f"Rank #{rank} > top {config.SELL_RANK_THRESHOLD}")

            # 2. Price below 200-day MA
            if ticker in prices.columns:
                p = prices[ticker].dropna()
                if len(p) >= 200:
                    ma200 = p.rolling(200).mean().iloc[-1]
                    if p.iloc[-1] < ma200:
                        reasons.append(f"Below 200-day MA ({p.iloc[-1]:.2f} < {ma200:.2f})")

            # 3. Drawdown from entry
            if entry_prices and ticker in entry_prices and ticker in prices.columns:
                current = prices[ticker].dropna().iloc[-1]
                entry = entry_prices[ticker]
                if entry > 0:
                    drawdown = (current / entry) - 1
                    if drawdown <= config.DRAWDOWN_EXIT:
                        reasons.append(f"Drawdown {drawdown:.1%} from entry")

            # 4. Negative short-term momentum
            if ticker in prices.columns:
                p = prices[ticker].dropna()
                if len(p) >= config.MOMENTUM_EXIT_LOOKBACK:
                    short_ret = p.iloc[-1] / p.iloc[-config.MOMENTUM_EXIT_LOOKBACK] - 1
                    if short_ret < -0.10:
                        reasons.append(f"Short-term momentum {short_ret:.1%}")

            if reasons:
                action = "sell" if len(reasons) >= 2 else "reduce"
                sell_signals.append({"ticker": ticker, "reason": "; ".join(reasons), "action": action})
                logger.info(f"SELL SIGNAL [{action.upper()}] {ticker}: {'; '.join(reasons)}")

        return sell_signals


class RebalanceEngine:
    """Handles quarterly rebalancing logic."""

    @staticmethod
    def compute_trades(
        current_holdings: Dict[str, float],
        target_holdings: Dict[str, float],
        min_trade: float = config.MIN_TRADE_THRESHOLD,
    ) -> List[Dict]:
        """
        Compute trades needed to move from current to target.
        Only trade when meaningful changes occur.
        """
        trades = []
        all_tickers = set(list(current_holdings.keys()) + list(target_holdings.keys()))

        for ticker in all_tickers:
            current = current_holdings.get(ticker, 0.0)
            target = target_holdings.get(ticker, 0.0)
            diff = target - current

            if abs(diff) < min_trade:
                continue

            trade_type = "buy" if diff > 0 else "sell"
            cost = abs(diff) * config.TRANSACTION_COST_BPS / 10000

            trades.append({
                "ticker": ticker,
                "type": trade_type,
                "current_weight": round(current, 4),
                "target_weight": round(target, 4),
                "trade_size": round(abs(diff), 4),
                "est_cost_pct": round(cost, 6),
            })

        total_cost = sum(t["est_cost_pct"] for t in trades)
        logger.info(f"Rebalance: {len(trades)} trades, est. cost {total_cost:.4%}")

        return trades
