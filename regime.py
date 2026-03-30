"""
regime.py — Market Regime Detection & Participation Filter
===========================================================
Determines whether to be fully invested or defensive based on:
  - 200-day MA trend (SPY & VT)
  - VIX / rolling volatility overlay
"""

import logging

import numpy as np
import pandas as pd

import config

logger = logging.getLogger("Regime")


class RegimeDetector:
    """Market regime detection and capital allocation filter."""

    def __init__(self, benchmark_prices: pd.DataFrame):
        """
        benchmark_prices: DataFrame with columns for SPY, VT, ^VIX
        """
        self.prices = benchmark_prices
        self.regime = None
        self.allocation = 1.0
        self.details = {}

    def detect(self) -> dict:
        """
        Run regime detection. Returns dict with:
          - regime: 'risk_on' or 'risk_off'
          - allocation: float (0.0 to 1.0)
          - details: breakdown of signals
        """
        signals = {}

        # ─── SPY 200-Day MA ──────────────────────────────────────────────
        spy_signal = self._check_ma(config.BENCHMARK_SPY, "SPY")
        signals["spy"] = spy_signal

        # ─── VT 200-Day MA ───────────────────────────────────────────────
        vt_signal = self._check_ma(config.BENCHMARK_VT, "VT")
        signals["vt"] = vt_signal

        # ─── VIX Level ───────────────────────────────────────────────────
        vix_signal = self._check_vix()
        signals["vix"] = vix_signal

        # ─── Rolling Volatility ──────────────────────────────────────────
        vol_signal = self._check_rolling_vol()
        signals["rolling_vol"] = vol_signal

        # ─── Decision Logic ──────────────────────────────────────────────
        trend_score = 0
        if spy_signal.get("above_ma"):
            trend_score += 1
        if vt_signal.get("above_ma"):
            trend_score += 1

        vol_penalty = 0.0
        if vix_signal.get("level") == "extreme":
            vol_penalty = 0.30
        elif vix_signal.get("level") == "high":
            vol_penalty = 0.15
        elif vol_signal.get("elevated"):
            vol_penalty = 0.10

        if trend_score == 2:
            # Both benchmarks above 200MA → FULL RISK
            base_alloc = config.FULL_RISK_ALLOCATION
            regime = "risk_on"
        elif trend_score == 1:
            # Mixed signals → cautious
            base_alloc = (config.REDUCED_RISK_ALLOCATION_MIN + config.REDUCED_RISK_ALLOCATION_MAX) / 2
            regime = "risk_off"
        else:
            # Both below 200MA → defensive
            base_alloc = config.REDUCED_RISK_ALLOCATION_MIN
            regime = "risk_off"

        allocation = max(0.20, base_alloc - vol_penalty)

        self.regime = regime
        self.allocation = allocation
        self.details = signals

        result = {
            "regime": regime,
            "allocation": round(allocation, 2),
            "trend_score": trend_score,
            "vol_penalty": round(vol_penalty, 2),
            "signals": signals,
        }

        logger.info(
            f"REGIME: {regime.upper()} | Allocation: {allocation:.0%} | "
            f"Trend: {trend_score}/2 | Vol penalty: {vol_penalty:.0%}"
        )

        return result

    def _check_ma(self, ticker: str, label: str) -> dict:
        """Check if ticker is above its 200-day MA."""
        if ticker not in self.prices.columns:
            return {"above_ma": True, "pct_from_ma": 0, "note": f"{label} data missing"}

        p = self.prices[ticker].dropna()
        if len(p) < config.MA_PERIOD:
            return {"above_ma": True, "pct_from_ma": 0, "note": f"{label} insufficient data"}

        ma200 = p.rolling(config.MA_PERIOD).mean().iloc[-1]
        current = p.iloc[-1]
        pct_from_ma = (current / ma200 - 1) * 100

        return {
            "above_ma": current > ma200,
            "current": round(float(current), 2),
            "ma200": round(float(ma200), 2),
            "pct_from_ma": round(pct_from_ma, 2),
        }

    def _check_vix(self) -> dict:
        """Check VIX level."""
        vix_col = config.BENCHMARK_VIX
        if vix_col not in self.prices.columns:
            return {"level": "normal", "value": 0, "note": "VIX data missing"}

        v = self.prices[vix_col].dropna()
        if v.empty:
            return {"level": "normal", "value": 0}

        current = float(v.iloc[-1])
        if current >= config.VIX_EXTREME_THRESHOLD:
            level = "extreme"
        elif current >= config.VIX_HIGH_THRESHOLD:
            level = "high"
        else:
            level = "normal"

        return {"level": level, "value": round(current, 2)}

    def _check_rolling_vol(self) -> dict:
        """Check rolling volatility of SPY."""
        spy = config.BENCHMARK_SPY
        if spy not in self.prices.columns:
            return {"elevated": False}

        p = self.prices[spy].dropna()
        if len(p) < config.VOL_LOOKBACK + 10:
            return {"elevated": False}

        rets = p.pct_change().dropna()
        rolling_vol = rets.rolling(config.VOL_LOOKBACK).std() * np.sqrt(252)
        current_vol = float(rolling_vol.iloc[-1])
        avg_vol = float(rolling_vol.mean())

        return {
            "elevated": current_vol > avg_vol * 1.5,
            "current_vol": round(current_vol * 100, 2),
            "avg_vol": round(avg_vol * 100, 2),
        }
