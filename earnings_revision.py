"""
earnings_revision.py — Earnings Revision Factor (25% Weight)
=============================================================
Forward-looking sentiment factor based on:
  - EPS revision trend (forward vs trailing)
  - Earnings surprise history (last 4 quarters)
  - Analyst sentiment proxy (target price upside, recommendation)
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

import config
from data_loader import DataLoader

logger = logging.getLogger("EarningsRevision")


class EarningsRevisionFactor:
    """
    Computes the Earnings Revision factor score.
    This is the highest-priority alpha factor (25% weight).
    """

    def __init__(self, data_loader: DataLoader):
        self.loader = data_loader

    def compute(self, df: pd.DataFrame) -> pd.Series:
        """
        Compute earnings revision z-scores for all stocks in df.
        Returns a pd.Series aligned to df.index.
        """
        logger.info("Computing earnings revision factor...")
        w = config.EARNINGS_WEIGHTS

        eps_revision = pd.Series(np.nan, index=df.index)
        surprise_score = pd.Series(np.nan, index=df.index)
        analyst_trend = pd.Series(np.nan, index=df.index)

        for i, row in df.iterrows():
            ticker = row["ticker"]
            edata = self.loader.fetch_earnings_data(ticker)
            if not edata:
                continue

            # 1. EPS Revision: % change in forward vs trailing EPS
            eps_rev = edata.get("eps_revision_pct")
            if eps_rev is not None:
                eps_revision.at[i] = eps_rev

            # 2. Earnings Surprise: average of last 4 quarters
            avg_surp = edata.get("avg_surprise")
            if avg_surp is not None:
                surprise_score.at[i] = avg_surp / 100.0  # normalize from %

            # 3. Analyst Trend: combine target upside + recommendation
            upside = edata.get("analyst_upside")
            rec_mean = edata.get("recommendation_mean")
            if upside is not None and rec_mean is not None:
                # rec_mean: 1=Strong Buy, 5=Strong Sell → invert
                rec_score = (5.0 - rec_mean) / 4.0  # normalize to 0-1
                analyst_trend.at[i] = (upside * 0.6) + (rec_score * 0.4)
            elif upside is not None:
                analyst_trend.at[i] = upside

        # Z-score each component
        eps_z = self._zscore(eps_revision)
        surprise_z = self._zscore(surprise_score)
        analyst_z = self._zscore(analyst_trend)

        # Weighted composite
        composite = (
            eps_z * w["eps_revision"]
            + surprise_z * w["earnings_surprise"]
            + analyst_z * w["analyst_trend"]
        )

        logger.info(
            f"Earnings revision: {eps_revision.notna().sum()} EPS revisions, "
            f"{surprise_score.notna().sum()} surprises, "
            f"{analyst_trend.notna().sum()} analyst signals"
        )

        return composite

    @staticmethod
    def _zscore(s: pd.Series, winsorize_std: float = 3.0) -> pd.Series:
        """Z-score with winsorization."""
        if s.dropna().empty or s.std() == 0:
            return pd.Series(0.0, index=s.index)
        mean, std = s.mean(), s.std()
        clipped = s.clip(lower=mean - winsorize_std * std, upper=mean + winsorize_std * std)
        z = (clipped - clipped.mean()) / clipped.std()
        return z.fillna(0.0)
