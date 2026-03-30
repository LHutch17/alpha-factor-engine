"""
config.py — Central Configuration for Alpha Factor Engine
==========================================================
All tunable parameters, factor weights, universe definitions,
and thresholds in one place.
"""

import os
from pathlib import Path

# ─── DIRECTORIES ──────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
CACHE_DIR = BASE_DIR / "cache"
OUTPUT_DIR = BASE_DIR / "output"
LOG_DIR = BASE_DIR / "logs"

for d in [CACHE_DIR, OUTPUT_DIR, LOG_DIR]:
    d.mkdir(exist_ok=True)

# ─── UNIVERSE FILTERS ────────────────────────────────────────────────────────
MIN_MARKET_CAP = 1_000_000_000       # $1B USD
MIN_AVG_VOLUME = 500_000             # shares/day
CACHE_EXPIRY_HOURS = 12

# ─── STOCK UNIVERSE ──────────────────────────────────────────────────────────
# Representative large/mid-cap tickers from US, UK, Europe
# yfinance suffix conventions: .L = London, .AS = Amsterdam, .DE = Frankfurt,
# .PA = Paris, .MC = Madrid, .MI = Milan, .ZU = Zurich, .ST = Stockholm
US_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "BRK-B",
    "UNH", "JNJ", "V", "XOM", "JPM", "PG", "MA", "HD", "CVX", "MRK",
    "ABBV", "LLY", "PEP", "KO", "COST", "AVGO", "TMO", "MCD", "WMT",
    "CSCO", "ACN", "ABT", "DHR", "NEE", "LIN", "TXN", "PM", "UPS",
    "RTX", "HON", "LOW", "AMGN", "UNP", "ELV", "BMY", "SBUX", "CAT",
    "GS", "BLK", "ISRG", "DE", "GILD", "ADP", "MDLZ", "ADI", "SYK",
    "CI", "REGN", "CB", "MMC", "PLD", "ZTS", "NOW", "VRTX", "CME",
    "SO", "DUK", "CL", "EQIX", "ITW", "APD", "SHW", "ETN", "PNC",
    "ANET", "FDX", "ICE", "CRWD", "SNPS", "CDNS", "MRVL", "FTNT",
    "PANW", "ABNB", "DDOG", "ZS", "MNST", "IDXX", "CTAS", "CPRT",
    "ODFL", "ORLY", "AZO", "FAST", "PAYX", "WM", "RSG", "AMP",
    "MSCI", "ROP", "GWW", "STE", "WST", "POOL", "BR", "TDG",
]

UK_TICKERS = [
    "SHEL.L", "AZN.L", "ULVR.L", "HSBA.L", "BP.L", "GSK.L", "RIO.L",
    "LSEG.L", "DGE.L", "REL.L", "AAL.L", "CRH.L", "NG.L", "SSE.L",
    "ABF.L", "AHT.L", "BATS.L", "IMB.L", "EXPN.L", "MNDI.L",
    "SGE.L", "SMT.L", "WPP.L", "BNZL.L", "RTO.L",
]

EU_TICKERS = [
    # Netherlands
    "ASML.AS", "INGA.AS", "AD.AS", "PHIA.AS", "UNA.AS",
    # Germany
    "SAP.DE", "SIE.DE", "ALV.DE", "DTE.DE", "BAS.DE", "MBG.DE",
    "BMW.DE", "MUV2.DE", "AIR.DE", "ADS.DE", "DHL.DE", "IFX.DE",
    # France
    "MC.PA", "OR.PA", "SAN.PA", "AI.PA", "SU.PA", "BN.PA",
    "CS.PA", "AIR.PA", "KER.PA", "RI.PA", "CAP.PA",
    # Switzerland (via US-listed ADRs for simplicity, or .SW)
    "NESN.SW", "NOVN.SW", "ROG.SW", "UBSG.SW",
    # Spain
    "SAN.MC", "ITX.MC", "IBE.MC",
    # Italy
    "UCG.MI", "ISP.MI", "ENI.MI", "ENEL.MI",
    # Sweden/Nordics
    "ERIC-B.ST", "VOLV-B.ST", "INVE-B.ST",
]

ALL_TICKERS = US_TICKERS + UK_TICKERS + EU_TICKERS

# ─── BENCHMARKS ───────────────────────────────────────────────────────────────
BENCHMARK_SPY = "SPY"        # S&P 500
BENCHMARK_VT = "VT"          # FTSE All-World proxy
BENCHMARK_VIX = "^VIX"       # Volatility index

# ─── FACTOR WEIGHTS (must sum to 1.0) ────────────────────────────────────────
FACTOR_WEIGHTS = {
    "quality":           0.20,
    "growth":            0.15,
    "momentum":          0.20,
    "value":             0.10,
    "risk":              0.10,
    "earnings_revision": 0.25,
}

# ─── QUALITY SUB-WEIGHTS ─────────────────────────────────────────────────────
QUALITY_WEIGHTS = {"roe": 0.40, "roic": 0.30, "operating_margin": 0.30}
GROWTH_WEIGHTS = {"revenue_growth": 0.35, "eps_growth": 0.35, "forward_eps_growth": 0.30}
MOMENTUM_WEIGHTS = {"ret_3m": 0.20, "ret_6m": 0.30, "ret_12m": 0.30, "rel_strength": 0.20}
VALUE_WEIGHTS = {"forward_pe": 0.35, "peg_ratio": 0.35, "ev_ebitda": 0.30}
RISK_WEIGHTS = {"beta": 0.35, "debt_equity": 0.35, "volatility": 0.30}
EARNINGS_WEIGHTS = {"eps_revision": 0.40, "earnings_surprise": 0.35, "analyst_trend": 0.25}

# ─── REGIME PARAMETERS ───────────────────────────────────────────────────────
MA_PERIOD = 200
FULL_RISK_ALLOCATION = 1.00
REDUCED_RISK_ALLOCATION_MIN = 0.30
REDUCED_RISK_ALLOCATION_MAX = 0.60
VIX_HIGH_THRESHOLD = 25.0
VIX_EXTREME_THRESHOLD = 35.0
VOL_LOOKBACK = 60  # days for rolling vol

# ─── PORTFOLIO CONSTRAINTS ───────────────────────────────────────────────────
MIN_POSITIONS = 8
MAX_POSITIONS = 12
MAX_POSITION_WEIGHT = 0.15       # 15%
MAX_SECTOR_WEIGHT = 0.30         # 30%
SELL_RANK_THRESHOLD = 30         # drop below top 30 → sell
DRAWDOWN_EXIT = -0.20            # -20% from entry
MOMENTUM_EXIT_LOOKBACK = 21      # 1 month

# ─── TRANSACTION COSTS ───────────────────────────────────────────────────────
TRANSACTION_COST_BPS = 15        # 0.15% per trade
MIN_TRADE_THRESHOLD = 0.02       # don't trade if weight change < 2%

# ─── BACKTEST ─────────────────────────────────────────────────────────────────
BACKTEST_START = "2016-01-01"
BACKTEST_END = "2026-03-01"
REBALANCE_FREQUENCY = "Q"       # Quarterly

# ─── CURRENCY RATES (FALLBACK) ───────────────────────────────────────────────
# If live FX fetch fails, use these approximate rates
FALLBACK_FX = {
    "GBP": 1.27,   # GBP to USD
    "EUR": 1.08,   # EUR to USD
    "CHF": 1.13,   # CHF to USD
    "SEK": 0.095,  # SEK to USD
    "USD": 1.00,
}

# yfinance FX ticker map
FX_TICKERS = {
    "GBP": "GBPUSD=X",
    "EUR": "EURUSD=X",
    "CHF": "CHFUSD=X",
    "SEK": "SEKUSD=X",
}
