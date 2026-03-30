"""
data_loader.py — Data Pipeline with Caching & Currency Normalization
=====================================================================
Fetches fundamentals and price data from yfinance.
Implements disk caching, FX normalization, and robust error handling.
"""

import json
import hashlib
import time
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(config.LOG_DIR / "data_loader.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("DataLoader")


class DataLoader:
    """Production-grade data loader with caching and FX normalization."""

    def __init__(self):
        self.cache_dir = config.CACHE_DIR
        self._fx_rates: Dict[str, float] = {}
        self._load_fx_rates()

    # ─── FX RATES ─────────────────────────────────────────────────────────
    def _load_fx_rates(self):
        """Load live FX rates, falling back to config defaults."""
        logger.info("Loading FX rates...")
        for ccy, ticker in config.FX_TICKERS.items():
            try:
                t = yf.Ticker(ticker)
                hist = t.history(period="5d")
                if not hist.empty:
                    self._fx_rates[ccy] = float(hist["Close"].iloc[-1])
                    logger.info(f"  {ccy}/USD = {self._fx_rates[ccy]:.4f}")
                else:
                    self._fx_rates[ccy] = config.FALLBACK_FX[ccy]
            except Exception as e:
                logger.warning(f"  FX fetch failed for {ccy}: {e}, using fallback")
                self._fx_rates[ccy] = config.FALLBACK_FX[ccy]
        self._fx_rates["USD"] = 1.0

    def get_fx_rate(self, currency: str) -> float:
        """Get USD conversion rate for a currency."""
        ccy = currency.upper()
        if ccy in self._fx_rates:
            return self._fx_rates[ccy]
        # Try to detect from ticker suffix
        return 1.0  # default assume USD

    def _detect_currency(self, ticker: str) -> str:
        """Detect currency from ticker suffix."""
        if ticker.endswith(".L"):
            return "GBP"
        elif ticker.endswith((".AS", ".PA", ".DE", ".MC", ".MI")):
            return "EUR"
        elif ticker.endswith(".SW"):
            return "CHF"
        elif ticker.endswith(".ST"):
            return "SEK"
        return "USD"

    # ─── CACHING ──────────────────────────────────────────────────────────
    def _cache_path(self, key: str) -> Path:
        h = hashlib.md5(key.encode()).hexdigest()
        return self.cache_dir / f"{h}.json"

    def _cache_get(self, key: str) -> Optional[dict]:
        path = self._cache_path(key)
        if path.exists():
            mtime = datetime.fromtimestamp(path.stat().st_mtime)
            if datetime.now() - mtime < timedelta(hours=config.CACHE_EXPIRY_HOURS):
                try:
                    with open(path, "r") as f:
                        return json.load(f)
                except Exception:
                    pass
        return None

    def _cache_set(self, key: str, data: dict):
        path = self._cache_path(key)
        try:
            # Convert non-serializable types
            clean = {}
            for k, v in data.items():
                if isinstance(v, (np.integer,)):
                    clean[k] = int(v)
                elif isinstance(v, (np.floating,)):
                    clean[k] = float(v) if not np.isnan(v) else None
                elif isinstance(v, (np.bool_,)):
                    clean[k] = bool(v)
                elif isinstance(v, float) and np.isnan(v):
                    clean[k] = None
                else:
                    clean[k] = v
            with open(path, "w") as f:
                json.dump(clean, f, default=str)
        except Exception as e:
            logger.debug(f"Cache write failed for {key}: {e}")

    # ─── FUNDAMENTALS ─────────────────────────────────────────────────────
    def fetch_fundamentals(self, ticker: str) -> Optional[dict]:
        """Fetch fundamental data for a single ticker with caching."""
        cache_key = f"fundamentals_{ticker}"
        cached = self._cache_get(cache_key)
        if cached:
            return cached

        try:
            t = yf.Ticker(ticker)
            info = t.info
            if not info or info.get("regularMarketPrice") is None:
                # Try fast_info as fallback
                try:
                    fi = t.fast_info
                    if hasattr(fi, 'market_cap') and fi.market_cap:
                        info = info or {}
                        info['marketCap'] = fi.market_cap
                except Exception:
                    pass

            if not info:
                logger.warning(f"No data for {ticker}")
                return None

            ccy = info.get("currency", self._detect_currency(ticker))
            fx = self.get_fx_rate(ccy) if ccy != "USD" else 1.0
            # For GBP pennies (GBp), convert
            if ccy == "GBp":
                fx = self.get_fx_rate("GBP") / 100.0

            market_cap_usd = (info.get("marketCap") or 0) * fx

            data = {
                "ticker": ticker,
                "name": info.get("shortName", info.get("longName", ticker)),
                "sector": info.get("sector", "Unknown"),
                "industry": info.get("industry", "Unknown"),
                "currency": ccy,
                "fx_rate": fx,
                "market_cap_usd": market_cap_usd,
                "avg_volume": info.get("averageVolume", 0),
                # Quality
                "roe": info.get("returnOnEquity"),
                "roic": self._calc_roic(info),
                "operating_margin": info.get("operatingMargins"),
                # Growth
                "revenue_growth": info.get("revenueGrowth"),
                "eps_growth": info.get("earningsGrowth"),
                "forward_eps": info.get("forwardEps"),
                "trailing_eps": info.get("trailingEps"),
                # Value
                "forward_pe": info.get("forwardPE"),
                "peg_ratio": info.get("pegRatio"),
                "ev_ebitda": info.get("enterpriseToEbitda"),
                "trailing_pe": info.get("trailingPE"),
                "price_to_book": info.get("priceToBook"),
                # Risk
                "beta": info.get("beta"),
                "debt_equity": info.get("debtToEquity"),
                # Earnings
                "forward_eps_estimate": info.get("forwardEps"),
                "trailing_eps_actual": info.get("trailingEps"),
                "earnings_quarterly_growth": info.get("earningsQuarterlyGrowth"),
                "target_mean_price": info.get("targetMeanPrice"),
                "current_price": info.get("currentPrice") or info.get("regularMarketPrice"),
                "recommendation_mean": info.get("recommendationMean"),
                "number_of_analyst_opinions": info.get("numberOfAnalystOpinions"),
                "52w_high": info.get("fiftyTwoWeekHigh"),
                "52w_low": info.get("fiftyTwoWeekLow"),
                "200d_ma": info.get("twoHundredDayAverage"),
                "50d_ma": info.get("fiftyDayAverage"),
            }

            self._cache_set(cache_key, data)
            return data

        except Exception as e:
            logger.error(f"Error fetching {ticker}: {e}")
            return None

    def _calc_roic(self, info: dict) -> Optional[float]:
        """Approximate ROIC from available data."""
        try:
            ebit = info.get("ebitda", 0)
            tax_rate = info.get("effectiveTaxRate", 0.21) or 0.21
            total_debt = info.get("totalDebt", 0) or 0
            total_equity = info.get("totalStockholderEquity") or info.get("bookValue", 0)
            invested_capital = total_debt + (total_equity if total_equity else 0)
            if invested_capital > 0 and ebit:
                nopat = ebit * (1 - tax_rate)
                return nopat / invested_capital
        except Exception:
            pass
        return None

    # ─── PRICE DATA ───────────────────────────────────────────────────────
    def fetch_price_history(
        self,
        tickers: List[str],
        period: str = "2y",
        interval: str = "1d",
    ) -> pd.DataFrame:
        """Fetch price history for multiple tickers. Returns Close prices."""
        logger.info(f"Downloading price data for {len(tickers)} tickers...")
        try:
            data = yf.download(
                tickers,
                period=period,
                interval=interval,
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
            if data.empty:
                logger.error("No price data returned")
                return pd.DataFrame()

            # Extract Close prices
            closes = pd.DataFrame()
            for ticker in tickers:
                try:
                    if len(tickers) == 1:
                        closes[ticker] = data["Close"]
                    else:
                        if ticker in data.columns.get_level_values(0):
                            closes[ticker] = data[ticker]["Close"]
                except Exception:
                    continue

            closes = closes.dropna(how="all")
            logger.info(f"Price data: {closes.shape[0]} days, {closes.shape[1]} tickers")
            return closes

        except Exception as e:
            logger.error(f"Price download failed: {e}")
            return pd.DataFrame()

    def fetch_benchmark_data(self, period: str = "2y") -> pd.DataFrame:
        """Fetch benchmark price data (SPY, VT, VIX)."""
        benchmarks = [config.BENCHMARK_SPY, config.BENCHMARK_VT, config.BENCHMARK_VIX]
        return self.fetch_price_history(benchmarks, period=period)

    # ─── UNIVERSE FILTERING ──────────────────────────────────────────────
    def load_universe(self, tickers: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Load full universe with fundamentals, apply market cap and volume filters.
        Returns DataFrame of qualifying stocks.
        """
        tickers = tickers or config.ALL_TICKERS
        logger.info(f"Loading universe: {len(tickers)} candidates...")

        records = []
        failed = 0
        for i, ticker in enumerate(tickers):
            if (i + 1) % 25 == 0:
                logger.info(f"  Progress: {i+1}/{len(tickers)}")
            data = self.fetch_fundamentals(ticker)
            if data:
                records.append(data)
            else:
                failed += 1
            # Rate limiting
            if (i + 1) % 10 == 0:
                time.sleep(0.5)

        df = pd.DataFrame(records)
        logger.info(f"Fetched {len(df)} stocks ({failed} failed)")

        if df.empty:
            return df

        # Apply filters
        pre_filter = len(df)
        df = df[df["market_cap_usd"] >= config.MIN_MARKET_CAP].copy()
        df = df[df["avg_volume"] >= config.MIN_AVG_VOLUME].copy()
        logger.info(f"After filters: {len(df)} stocks (removed {pre_filter - len(df)})")

        return df.reset_index(drop=True)

    # ─── EARNINGS DATA ────────────────────────────────────────────────────
    def fetch_earnings_data(self, ticker: str) -> Optional[dict]:
        """Fetch earnings-related data for earnings revision factor."""
        cache_key = f"earnings_{ticker}"
        cached = self._cache_get(cache_key)
        if cached:
            return cached

        try:
            t = yf.Ticker(ticker)
            data = {}

            # Earnings dates and surprise history
            try:
                ed = t.earnings_dates
                if ed is not None and not ed.empty:
                    # Get last 4 quarters of surprises
                    surprises = []
                    for _, row in ed.head(8).iterrows():
                        surprise = row.get("Surprise(%)")
                        if surprise is not None and not pd.isna(surprise):
                            surprises.append(float(surprise))
                    data["earnings_surprises"] = surprises[:4]
                    data["avg_surprise"] = np.mean(surprises[:4]) if surprises else None
            except Exception:
                data["earnings_surprises"] = []
                data["avg_surprise"] = None

            # EPS estimates trend (from analyst data)
            try:
                info = t.info
                data["forward_eps"] = info.get("forwardEps")
                data["trailing_eps"] = info.get("trailingEps")
                data["target_mean_price"] = info.get("targetMeanPrice")
                data["current_price"] = info.get("currentPrice") or info.get("regularMarketPrice")
                data["recommendation_mean"] = info.get("recommendationMean")
                data["num_analysts"] = info.get("numberOfAnalystOpinions")

                # Approximate EPS revision: forward vs trailing
                if data["forward_eps"] and data["trailing_eps"] and data["trailing_eps"] != 0:
                    data["eps_revision_pct"] = (
                        (data["forward_eps"] - data["trailing_eps"]) / abs(data["trailing_eps"])
                    )
                else:
                    data["eps_revision_pct"] = None

                # Analyst sentiment proxy: target price vs current
                if data["target_mean_price"] and data["current_price"] and data["current_price"] > 0:
                    data["analyst_upside"] = (
                        (data["target_mean_price"] - data["current_price"]) / data["current_price"]
                    )
                else:
                    data["analyst_upside"] = None

            except Exception:
                pass

            self._cache_set(cache_key, data)
            return data

        except Exception as e:
            logger.error(f"Earnings data fetch failed for {ticker}: {e}")
            return None
