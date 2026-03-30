# Alpha Factor Engine

Production-grade multi-factor stock selection, ranking, and portfolio management system designed to outperform the S&P 500 and FTSE All-World over the long term.

## Architecture

| Module | Purpose |
|--------|---------|
| config.py | Central configuration (weights, thresholds, universe) |
| data_loader.py | Data pipeline with caching and FX normalization |
| factor_model.py | Multi-factor scoring engine (z-score normalized) |
| earnings_revision.py | Earnings revision alpha factor (25% weight) |
| regime.py | Market regime detection and participation filter |
| portfolio.py | Portfolio construction and sell discipline |
| backtest.py | Backtesting engine with performance analytics |
| main.py | Main orchestrator |

## Factor Model (Weighted Composite)

| Factor | Weight | Components |
|--------|--------|------------|
| Quality | 20% | ROE, ROIC, Operating Margin |
| Growth | 15% | Revenue Growth, EPS Growth, Forward EPS Growth |
| Momentum | 20% | 3M/6M/12M Returns, Relative Strength |
| Value | 10% | Forward P/E, PEG, EV/EBITDA |
| Risk | 10% | Beta, Debt/Equity, Volatility |
| Earnings Revision | 25% | EPS Revision, Earnings Surprise, Analyst Trend |

## Quick Start

    pip install -r requirements.txt
    python main.py              # Full global run
    python main.py --quick      # Quick US-only run
    python main.py --backtest   # With backtest
    python main.py --top 30     # Top 30 candidates

## Market Regime Filter

- SPY and VT above 200-day MA = Full Risk (100% deployed)
- Below 200-day MA = Reduced Risk (30-60% deployed)
- High VIX overlay further reduces exposure

## Sell Discipline

- Drop below top 30 ranking = SELL
- Price below 200-day MA = SELL/REDUCE
- -20% drawdown from entry = EXIT
- Negative short-term momentum = REDUCE

## Output

All outputs saved to output/:
- ranked_universe_*.csv - Full ranked stock list
- top_20_*.csv - Top candidates
- portfolio_*.csv - Final portfolio
- backtest_results.png - Performance charts
