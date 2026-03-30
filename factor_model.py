"""
factor_model.py — Multi-Factor Scoring Engine
===============================================
Computes z-score normalized factor scores across Quality, Growth,
Momentum, Value, and Risk dimensions. Winsorizes outliers and
produces a weighted composite score (0-100).
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

import config

logger = logging.getLogger("FactorModel")


class FactorModel:
    """Multi-factor ranking and scoring engine."""

    def __init__(self):
        self.factor_weights = config.FACTOR_WEIGHTS

    # ─── Z-SCORE NORMALIZATION ────────────────────────────────────────────
    @staticmethod
    def zscore_series(s: pd.Series, winsorize_std: float = 3.0) -> pd.Series:
        """Z-score normalize a series with winsorization."""
        if s.dropna().empty or s.std() == 0:
            return pd.Series(0.0, index=s.index)

        # Winsorize outliers
        mean, std = s.mean(), s.std()
        lower = mean - winsorize_std * std
        upper = mean + winsorize_std * std
        clipped = s.clip(lower=lower, upper=upper)

        # Z-score
        z = (clipped - clipped.mean()) / clipped.std()
        return z.fillna(0.0)

    @staticmethod
    def zscore_series_inverse(s: pd.Series, winsorize_std: float = 3.0) -> pd.Series:
        """Z-score where lower is better (e.g., P/E, debt/equity)."""
        return -FactorModel.zscore_series(s, winsorize_std)

    @staticmethod
    def to_percentile(s: pd.Series) -> pd.Series:
        """Convert z-scores to 0-100 percentile scale."""
        if s.dropna().empty:
            return pd.Series(50.0, index=s.index)
        return s.rank(pct=True).fillna(0.5) * 100

    # ─── QUALITY FACTOR ───────────────────────────────────────────────────
    def score_quality(self, df: pd.DataFrame) -> pd.Series:
        """Quality: ROE + ROIC + Operating Margin."""
        w = config.QUALITY_WEIGHTS
        scores = pd.DataFrame(index=df.index)

        scores["roe"] = self.zscore_series(df["roe"].fillna(0))
        scores["roic"] = self.zscore_series(df["roic"].fillna(0))
        scores["operating_margin"] = self.zscore_series(df["operating_margin"].fillna(0))

        composite = (
            scores["roe"] * w["roe"]
            + scores["roic"] * w["roic"]
            + scores["operating_margin"] * w["operating_margin"]
        )
        return composite

    # ─── GROWTH FACTOR ─────────────────────────��──────────────────────────
    def score_growth(self, df: pd.DataFrame) -> pd.Series:
        """Growth: Revenue Growth + EPS Growth + Forward EPS Growth."""
        w = config.GROWTH_WEIGHTS
        scores = pd.DataFrame(index=df.index)

        scores["revenue_growth"] = self.zscore_series(df["revenue_growth"].fillna(0))
        scores["eps_growth"] = self.zscore_series(df["eps_growth"].fillna(0))

        # Forward EPS growth proxy: (forward_eps - trailing_eps) / |trailing_eps|
        fwd_growth = pd.Series(0.0, index=df.index)
        mask = (df["trailing_eps"].notna()) & (df["trailing_eps"].abs() > 0.01)
        fwd_growth[mask] = (
            (df.loc[mask, "forward_eps"].fillna(0) - df.loc[mask, "trailing_eps"])
            / df.loc[mask, "trailing_eps"].abs()
        )
        scores["forward_eps_growth"] = self.zscore_series(fwd_growth)

        composite = (
            scores["revenue_growth"] * w["revenue_growth"]
            + scores["eps_growth"] * w["eps_growth"]
            + scores["forward_eps_growth"] * w["forward_eps_growth"]
        )
        return composite

    # ─── MOMENTUM FACTOR ─────────────────────────────────────────────────
    def score_momentum(
        self, df: pd.DataFrame, prices: pd.DataFrame, benchmark_prices: Optional[pd.Series] = None
    ) -> pd.Series:
        """
        Momentum: 3M/6M/12M returns + relative strength vs benchmark.
        Prices should be a DataFrame of Close prices indexed by date.
        """
        w = config.MOMENTUM_WEIGHTS
        mom = pd.DataFrame(index=df.index)

        # Calculate returns for each stock
        ret_3m = pd.Series(np.nan, index=df.index)
        ret_6m = pd.Series(np.nan, index=df.index)
        ret_12m = pd.Series(np.nan, index=df.index)
        rel_str = pd.Series(np.nan, index=df.index)

        for i, row in df.iterrows():
            ticker = row["ticker"]
            if ticker not in prices.columns:
                continue
            p = prices[ticker].dropna()
            if len(p) < 63:  # Need at least 3 months
                continue

            current = p.iloc[-1]
            if len(p) >= 63:
                ret_3m.at[i] = (current / p.iloc[-63] - 1) if p.iloc[-63] > 0 else 0
            if len(p) >= 126:
                ret_6m.at[i] = (current / p.iloc[-126] - 1) if p.iloc[-126] > 0 else 0
            if len(p) >= 252:
                ret_12m.at[i] = (current / p.iloc[-252] - 1) if p.iloc[-252] > 0 else 0

            # Relative strength vs benchmark
            if benchmark_prices is not None and len(benchmark_prices) >= 252:
                bench_ret = (benchmark_prices.iloc[-1] / benchmark_prices.iloc[-252] - 1)
                stock_ret = ret_12m.at[i] if pd.notna(ret_12m.at[i]) else 0
                rel_str.at[i] = stock_ret - bench_ret

        mom["ret_3m"] = self.zscore_series(ret_3m)
        mom["ret_6m"] = self.zscore_series(ret_6m)
        mom["ret_12m"] = self.zscore_series(ret_12m)
        mom["rel_strength"] = self.zscore_series(rel_str)

        # Store raw returns on df for later use
        df["ret_3m"] = ret_3m
        df["ret_6m"] = ret_6m
        df["ret_12m"] = ret_12m

        composite = (
            mom["ret_3m"] * w["ret_3m"]
            + mom["ret_6m"] * w["ret_6m"]
            + mom["ret_12m"] * w["ret_12m"]
            + mom["rel_strength"] * w["rel_strength"]
        )
        return composite

    # ─── VALUE FACTOR ─────────────────────────────────────────────────────
    def score_value(self, df: pd.DataFrame) -> pd.Series:
        """Value: Forward P/E + PEG + EV/EBITDA (lower = better)."""
        w = config.VALUE_WEIGHTS
        scores = pd.DataFrame(index=df.index)

        scores["forward_pe"] = self.zscore_series_inverse(df["forward_pe"].fillna(df["forward_pe"].median()))
        scores["peg_ratio"] = self.zscore_series_inverse(df["peg_ratio"].fillna(df["peg_ratio"].median()))
        scores["ev_ebitda"] = self.zscore_series_inverse(df["ev_ebitda"].fillna(df["ev_ebitda"].median()))

        composite = (
            scores["forward_pe"] * w["forward_pe"]
            + scores["peg_ratio"] * w["peg_ratio"]
            + scores["ev_ebitda"] * w["ev_ebitda"]
        )
        return composite

    # ─── RISK FACTOR ──────────────────────────────────────────────────────
    def score_risk(self, df: pd.DataFrame, prices: pd.DataFrame) -> pd.Series:
        """Risk: Beta + Debt/Equity + Volatility (lower = better, i.e., safer)."""
        w = config.RISK_WEIGHTS
        scores = pd.DataFrame(index=df.index)

        scores["beta"] = self.zscore_series_inverse(df["beta"].fillna(1.0))
        scores["debt_equity"] = self.zscore_series_inverse(
            df["debt_equity"].fillna(df["debt_equity"].median())
        )

        # Calculate realized volatility
        vol = pd.Series(np.nan, index=df.index)
        for i, row in df.iterrows():
            ticker = row["ticker"]
            if ticker in prices.columns:
                rets = prices[ticker].pct_change().dropna()
                if len(rets) >= 60:
                    vol.at[i] = rets.tail(252).std() * np.sqrt(252)
        scores["volatility"] = self.zscore_series_inverse(vol)

        # Store vol for position sizing
        df["ann_volatility"] = vol

        composite = (
            scores["beta"] * w["beta"]
            + scores["debt_equity"] * w["debt_equity"]
            + scores["volatility"] * w["volatility"]
        )
        return composite

    # ─── COMPOSITE SCORE ──────────────────────────────────────────────────
    def compute_composite(
        self,
        df: pd.DataFrame,
        prices: pd.DataFrame,
        benchmark_prices: Optional[pd.Series] = None,
        earnings_scores: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        """
        Compute full multi-factor composite score.
        Returns DataFrame with all factor scores and final composite (0-100).
        """
        logger.info("Computing factor scores...")

        df = df.copy()

        # Individual factor scores (z-score space)
        df["quality_z"] = self.score_quality(df)
        df["growth_z"] = self.score_growth(df)
        df["momentum_z"] = self.score_momentum(df, prices, benchmark_prices)
        df["value_z"] = self.score_value(df)
        df["risk_z"] = self.score_risk(df, prices)

        if earnings_scores is not None:
            df["earnings_z"] = earnings_scores.reindex(df.index).fillna(0)
        else:
            df["earnings_z"] = 0.0

        # Weighted composite z-score
        w = self.factor_weights
        df["composite_z"] = (
            df["quality_z"] * w["quality"]
            + df["growth_z"] * w["growth"]
            + df["momentum_z"] * w["momentum"]
            + df["value_z"] * w["value"]
            + df["risk_z"] * w["risk"]
            + df["earnings_z"] * w["earnings_revision"]
        )

        # Convert to 0-100 score
        df["composite_score"] = self.to_percentile(df["composite_z"])

        # Rank (1 = best)
        df["rank"] = df["composite_score"].rank(ascending=False, method="min").astype(int)
        df = df.sort_values("rank")

        logger.info(f"Scoring complete. Top 5: {df['ticker'].head(5).tolist()}")
        return df
