"""
sell_engine.py — Portfolio Sell Engine (Smoke Alarm + Monthly Rescore)
======================================================================
Standalone sell-side monitoring with full 6-factor analytical depth.
Matches the buy engine's rigour for sell decisions.

Usage:
    python sell_engine.py --weekly      # Quick smoke alarm check
    python sell_engine.py --monthly     # Full 6-factor rescore + deterioration analysis
    python sell_engine.py --setup       # First-time setup: enter your holdings
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yfinance as yf

import config
from data_loader import DataLoader
from factor_model import FactorModel
from earnings_revision import EarningsRevisionFactor
from regime import RegimeDetector

# ─── LOGGING ──────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(config.LOG_DIR / f"sell_engine_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("SellEngine")

# ─── HOLDINGS FILE ────────────────────────────────────────────────────
HOLDINGS_FILE = config.BASE_DIR / "portfolio_holdings.json"


# ─── SELL FACTOR THRESHOLDS ──────────────────────────────────────────
# These mirror the buy engine's 6 factors but measure DETERIORATION.
# Each threshold is calibrated: breach = problem, multiple breaches = sell.

SELL_THRESHOLDS = {
    # ── QUALITY DETERIORATION ──────────────────────────────────────
    "quality": {
        "roe_min": 0.05,              # ROE below 5% = quality collapsing
        "roic_min": 0.04,             # ROIC below 4% = capital destruction
        "operating_margin_min": 0.05, # Op margin below 5% = margin squeeze
        "z_score_floor": -1.0,        # Quality z-score below -1.0 = bottom quartile
    },
    # ── GROWTH DETERIORATION ───────────────────────────────────────
    "growth": {
        "revenue_growth_min": -0.05,  # Revenue shrinking >5% = structural decline
        "eps_growth_min": -0.10,      # EPS shrinking >10% = earnings collapse
        "forward_eps_decline": -0.10, # Forward EPS declining >10% vs trailing = analysts giving up
        "z_score_floor": -1.0,
    },
    # ── MOMENTUM DEATH ─────────────────────────────────────────────
    "momentum": {
        "ret_3m_min": -0.15,          # Down >15% in 3 months
        "ret_6m_min": -0.20,          # Down >20% in 6 months
        "ret_12m_min": -0.15,         # Down >15% in 12 months (underperforming cash)
        "rel_strength_min": -0.15,    # Trailing SPY by >15% over 12 months
        "below_200ma": True,          # Below 200-day MA = broken trend
        "below_50ma": True,           # Below 50-day MA = short-term weakness
        "z_score_floor": -1.0,
    },
    # ── VALUE TRAP DETECTION ───────────────────────────────────────
    "value": {
        "forward_pe_max": 60.0,       # Extremely expensive = priced for perfection
        "peg_ratio_max": 3.0,         # PEG > 3 = overpaying for growth
        "ev_ebitda_max": 30.0,        # EV/EBITDA > 30 = speculative valuation
        "forward_pe_expansion": 0.50, # P/E expanded >50% = multiple expansion without earnings
        "z_score_floor": -1.0,
    },
    # ── RISK ESCALATION ���───────────────────────────────────────────
    "risk": {
        "beta_max": 2.0,              # Beta > 2 = extreme market sensitivity
        "debt_equity_max": 200.0,     # D/E > 200% = dangerously leveraged
        "volatility_max": 0.60,       # Annualized vol > 60% = casino stock
        "z_score_floor": -1.0,
    },
    # ── EARNINGS REVISION COLLAPSE ─────────────────────────────────
    "earnings": {
        "eps_revision_min": -0.15,    # Forward EPS cut by >15% = analysts slashing estimates
        "surprise_min": -0.05,        # Average earnings surprise < -5% = consistently missing
        "analyst_downgrade": 3.5,     # Recommendation mean > 3.5 (1=buy, 5=sell) = analysts bearish
        "z_score_floor": -1.0,
    },
    # ── PRICE ACTION (ABSOLUTE) ────────────────────────────────────
    "price_action": {
        "drawdown_warning": -0.15,    # -15% from buy = warning
        "drawdown_critical": -0.25,   # -25% from buy = critical
        "drawdown_exit": -0.35,       # -35% from buy = hard exit
        "monthly_momentum_warning": -0.10,  # Down >10% in 1 month
        "monthly_momentum_critical": -0.15, # Down >15% in 1 month
    },
}

# ─── SELL SCORING WEIGHTS (must sum to 1.0) ──────────────────────────
# How much each factor contributes to the sell decision.
# Mirrors buy engine weights but with momentum weighted higher
# because price action is the first sign of trouble.
SELL_WEIGHTS = {
    "quality": 0.15,
    "growth": 0.15,
    "momentum": 0.25,       # Higher than buy — price action leads fundamentals
    "value": 0.10,
    "risk": 0.10,
    "earnings_revision": 0.25,
}


def load_holdings() -> Dict:
    if not HOLDINGS_FILE.exists():
        print("\n  No holdings file found. Run: python sell_engine.py --setup")
        sys.exit(1)
    with open(HOLDINGS_FILE, "r") as f:
        return json.load(f)


def save_holdings(data: Dict):
    with open(HOLDINGS_FILE, "w") as f:
        json.dump(data, f, indent=2, default=str)


def setup_holdings():
    print("\n" + "=" * 60)
    print("  MULA PORTFOLIO SETUP")
    print("=" * 60)
    print("\n  Enter your holdings one by one.")
    print("  Format: TICKER BUY_PRICE")
    print("  Example: INTC 22.50")
    print("  Type 'done' when finished.\n")

    holdings = {}
    while True:
        entry = input("  > ").strip()
        if entry.lower() == "done":
            break
        parts = entry.split()
        if len(parts) != 2:
            print("  Format: TICKER PRICE (e.g., INTC 22.50)")
            continue
        try:
            ticker = parts[0].upper()
            price = float(parts[1])
            holdings[ticker] = {
                "buy_price": price,
                "buy_date": datetime.now().strftime("%Y-%m-%d"),
                "original_score": None,
                "original_quality_z": None,
                "original_growth_z": None,
                "original_momentum_z": None,
                "original_value_z": None,
                "original_risk_z": None,
                "original_earnings_z": None,
            }
            print(f"  Added {ticker} @ {price:.2f}")
        except ValueError:
            print("  Price must be a number")

    if not holdings:
        print("  No holdings entered.")
        return

    data = {
        "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "holdings": holdings,
    }
    save_holdings(data)
    print(f"\n  Saved {len(holdings)} holdings to {HOLDINGS_FILE}")


# ═══════════════════════════════════════════════════════════════════════
#  WEEKLY SMOKE ALARM
# ═══════════════════════════════════════════════════════════════════════
def run_weekly(holdings_data: Dict):
    """
    Weekly quick check. Fast price-based scan only.
    Checks: drawdown, 200MA, 50MA, 1-month momentum.
    """
    holdings = holdings_data["holdings"]
    tickers = list(holdings.keys())

    print("\n" + "=" * 70)
    print(f"  WEEKLY SMOKE ALARM — {datetime.now().strftime('%d %b %Y')}")
    print("=" * 70)
    print(f"\n  Checking {len(tickers)} holdings...\n")

    loader = DataLoader()
    prices = loader.fetch_price_history(tickers, period="1y")

    alerts = []
    all_clear = []

    for ticker in tickers:
        entry = holdings[ticker]
        buy_price = entry.get("buy_price", 0)
        issues = []

        if ticker not in prices.columns:
            issues.append("  No price data available")
            alerts.append({"ticker": ticker, "issues": issues, "severity": "warning"})
            continue

        p = prices[ticker].dropna()
        if p.empty:
            issues.append("  No price data available")
            alerts.append({"ticker": ticker, "issues": issues, "severity": "warning"})
            continue

        current_price = float(p.iloc[-1])
        thresholds = SELL_THRESHOLDS["price_action"]

        # 1. DRAWDOWN FROM BUY PRICE
        if buy_price > 0:
            drawdown = (current_price / buy_price - 1)
            if drawdown <= thresholds["drawdown_exit"]:
                issues.append(f"  HARD EXIT: {drawdown:.1%} from buy (${buy_price:.2f} -> ${current_price:.2f})")
            elif drawdown <= thresholds["drawdown_critical"]:
                issues.append(f"  DOWN {drawdown:.1%} from buy (${buy_price:.2f} -> ${current_price:.2f})")
            elif drawdown <= thresholds["drawdown_warning"]:
                issues.append(f"  Down {drawdown:.1%} from buy (${buy_price:.2f} -> ${current_price:.2f})")

        # 2. BELOW 200-DAY MA
        if len(p) >= 200:
            ma200 = float(p.rolling(200).mean().iloc[-1])
            pct_below = (current_price / ma200 - 1)
            if pct_below < -0.10:
                issues.append(f"  {pct_below:.1%} below 200-day MA (${current_price:.2f} vs MA ${ma200:.2f})")
            elif pct_below < 0:
                issues.append(f"  Below 200-day MA (${current_price:.2f} vs MA ${ma200:.2f})")

        # 3. BELOW 50-DAY MA
        if len(p) >= 50:
            ma50 = float(p.rolling(50).mean().iloc[-1])
            if current_price < ma50:
                pct_below_50 = (current_price / ma50 - 1)
                issues.append(f"  Below 50-day MA by {pct_below_50:.1%} (${current_price:.2f} vs MA ${ma50:.2f})")

        # 4. DEATH CROSS (50MA crosses below 200MA)
        if len(p) >= 200:
            ma50 = float(p.rolling(50).mean().iloc[-1])
            ma200 = float(p.rolling(200).mean().iloc[-1])
            if ma50 < ma200:
                issues.append(f"  DEATH CROSS: 50-day MA (${ma50:.2f}) below 200-day MA (${ma200:.2f})")

        # 5. SHORT-TERM MOMENTUM
        if len(p) >= 21:
            ret_1m = float(p.iloc[-1] / p.iloc[-21] - 1)
            if ret_1m < thresholds["monthly_momentum_critical"]:
                issues.append(f"  1-month return: {ret_1m:.1%} — momentum collapsed")
            elif ret_1m < thresholds["monthly_momentum_warning"]:
                issues.append(f"  1-month return: {ret_1m:.1%} — momentum weakening")

        # 6. VOLUME SPIKE (unusual selling pressure)
        if len(p) >= 21:
            full_prices = loader.fetch_price_history([ticker], period="3mo")
            if ticker in full_prices.columns:
                try:
                    t_data = yf.Ticker(ticker).history(period="3mo")
                    if "Volume" in t_data.columns and len(t_data) >= 21:
                        avg_vol = t_data["Volume"].iloc[-21:-1].mean()
                        recent_vol = t_data["Volume"].iloc[-5:].mean()
                        if avg_vol > 0 and recent_vol > avg_vol * 2.0:
                            issues.append(f"  Volume spike: {recent_vol/avg_vol:.1f}x average — unusual selling pressure")
                except Exception:
                    pass

        # GAIN FOR CONTEXT
        if buy_price > 0:
            gain = (current_price / buy_price - 1)
            gain_str = f"+{gain:.1%}" if gain >= 0 else f"{gain:.1%}"
        else:
            gain_str = "N/A"

        if issues:
            has_critical = any("HARD EXIT" in i or "DEATH CROSS" in i or "collapsed" in i for i in issues)
            has_major = any("DOWN" in i and "below 200" in i.lower() for i in issues)
            severity = "critical" if (has_critical or len(issues) >= 3 or has_major) else "warning"
            alerts.append({
                "ticker": ticker, "issues": issues, "severity": severity,
                "current_price": current_price, "gain": gain_str,
            })
        else:
            all_clear.append({"ticker": ticker, "current_price": current_price, "gain": gain_str})

    # ─── OUTPUT ──────────────────────────────────────────────────────
    if not alerts:
        print("  ALL CLEAR — NO ACTION NEEDED\n")
        print(f"  {'Ticker':<10} {'Price':>10} {'Since Buy':>12}")
        print(f"  {'─' * 34}")
        for stock in all_clear:
            print(f"  {stock['ticker']:<10} ${stock['current_price']:>8.2f} {stock['gain']:>12}")
    else:
        critical = [a for a in alerts if a["severity"] == "critical"]
        warnings = [a for a in alerts if a["severity"] == "warning"]

        if critical:
            print(f"  CRITICAL ALERTS ({len(critical)}):")
            print(f"  {'─' * 65}")
            for alert in critical:
                print(f"\n  {alert['ticker']} (${alert.get('current_price', 0):.2f}, {alert.get('gain', 'N/A')} since buy)")
                for issue in alert["issues"]:
                    print(f"  {issue}")

        if warnings:
            print(f"\n  WARNINGS ({len(warnings)}):")
            print(f"  {'─' * 65}")
            for alert in warnings:
                print(f"\n  {alert['ticker']} (${alert.get('current_price', 0):.2f}, {alert.get('gain', 'N/A')} since buy)")
                for issue in alert["issues"]:
                    print(f"  {issue}")

        if all_clear:
            print(f"\n  ALL CLEAR ({len(all_clear)}):")
            print(f"  {'─' * 34}")
            print(f"  {'Ticker':<10} {'Price':>10} {'Since Buy':>12}")
            print(f"  {'─' * 34}")
            for stock in all_clear:
                print(f"  {stock['ticker']:<10} ${stock['current_price']:>8.2f} {stock['gain']:>12}")

        if critical:
            print(f"\n  {'─' * 65}")
            print(f"  RECOMMENDATION: Run full monthly rescore:")
            print(f"  python sell_engine.py --monthly")
            print(f"  {'─' * 65}")

    print("\n" + "=" * 70)

    report_path = config.OUTPUT_DIR / f"weekly_check_{datetime.now().strftime('%Y%m%d')}.txt"
    with open(report_path, "w") as f:
        f.write(f"Weekly Smoke Alarm — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        f.write(f"Alerts: {len(alerts)} | All Clear: {len(all_clear)}\n\n")
        for alert in alerts:
            f.write(f"{alert['ticker']}: {alert['severity'].upper()}\n")
            for issue in alert["issues"]:
                f.write(f"{issue}\n")
    logger.info(f"Report saved: {report_path}")


# ═══════════════════════════════════════════════════════════════════════
#  MONTHLY FULL 6-FACTOR RESCORE
# ═══════════════════════════════════════════════════════════════════════
def run_monthly(holdings_data: Dict):
    """
    Full 6-factor rescore with deep deterioration analysis.
    Same analytical depth as the buy engine, applied to sell decisions.

    For each stock, scores deterioration across:
      1. Quality (ROE, ROIC, Operating Margin) — is the business getting worse?
      2. Growth (Revenue, EPS, Forward EPS) — is growth stalling?
      3. Momentum (3M/6M/12M returns, relative strength) — has price broken?
      4. Value (P/E, PEG, EV/EBITDA) — has it become a value trap or overvalued?
      5. Risk (Beta, Debt/Equity, Volatility) — has risk profile changed?
      6. Earnings Revision (EPS revisions, surprises, analyst sentiment) — are analysts giving up?

    Produces a SELL SCORE (0-100) for each stock:
      0-25:  HOLD — strong conviction, no deterioration
      25-50: HOLD — minor weakness, monitor
      50-70: WATCH — meaningful deterioration, watch closely
      70-85: SELL — significant deterioration, exit recommended
      85-100: URGENT SELL — multiple factors collapsed, exit immediately
    """
    holdings = holdings_data["holdings"]
    tickers = list(holdings.keys())

    print("\n" + "=" * 70)
    print(f"  MONTHLY FULL RESCORE — {datetime.now().strftime('%d %b %Y')}")
    print("=" * 70)
    print(f"\n  Rescoring {len(tickers)} holdings across 6 factors...\n")

    # ─── 1. LOAD DATA ─────────────────────────────────────────────────
    loader = DataLoader()

    records = []
    for ticker in tickers:
        data = loader.fetch_fundamentals(ticker)
        if data:
            records.append(data)
        time.sleep(0.3)

    if not records:
        print("  Could not fetch data for any holdings.")
        return

    universe = pd.DataFrame(records).reset_index(drop=True)

    # ─── 2. PRICE DATA ────────────────────────────────────────────────
    prices = loader.fetch_price_history(tickers, period="2y")
    benchmark_prices = loader.fetch_benchmark_data(period="2y")
    spy_prices = benchmark_prices[config.BENCHMARK_SPY] if config.BENCHMARK_SPY in benchmark_prices.columns else None

    # ─── 3. EARNINGS REVISION ─────────────────────────────────────────
    er_factor = EarningsRevisionFactor(loader)
    earnings_scores = er_factor.compute(universe)

    # ─── 4. FULL FACTOR SCORING (same model as buy engine) ────────────
    model = FactorModel()
    scored = model.compute_composite(
        universe, prices, benchmark_prices=spy_prices, earnings_scores=earnings_scores
    )

    # ─── 5. REGIME CHECK ──────────────────────────────────────────────
    detector = RegimeDetector(benchmark_prices)
    regime = detector.detect()

    # ─── 6. DEEP DETERIORATION ANALYSIS PER STOCK ─────────────────────
    results = []

    for _, row in scored.iterrows():
        ticker = row["ticker"]
        entry = holdings.get(ticker, {})
        buy_price = entry.get("buy_price", 0)

        current_price = float(prices[ticker].dropna().iloc[-1]) if ticker in prices.columns else 0
        gain = (current_price / buy_price - 1) if buy_price > 0 else 0

        # ── Collect all factor z-scores ────────────────────────────────
        quality_z = row.get("quality_z", 0)
        growth_z = row.get("growth_z", 0)
        momentum_z = row.get("momentum_z", 0)
        value_z = row.get("value_z", 0)
        risk_z = row.get("risk_z", 0)
        earnings_z = row.get("earnings_z", 0)
        composite_score = row.get("composite_score", 50)

        # ── Original scores for comparison ─────────────────────────────
        orig_score = entry.get("original_score")
        orig_quality = entry.get("original_quality_z")
        orig_growth = entry.get("original_growth_z")
        orig_momentum = entry.get("original_momentum_z")
        orig_value = entry.get("original_value_z")
        orig_risk = entry.get("original_risk_z")
        orig_earnings = entry.get("original_earnings_z")

        # ══════════════════════════════════════════════════════════════
        # FACTOR-BY-FACTOR DETERIORATION SCORING
        # Each factor produces a deterioration score 0-100
        # 0 = no deterioration, 100 = complete collapse
        # ══════════════════════════════════════════════════════════════

        factor_flags = {}
        factor_deterioration = {}

        # ── 1. QUALITY DETERIORATION ───────────────────────────────────
        q_flags = []
        q_det = 0
        qt = SELL_THRESHOLDS["quality"]

        roe = row.get("roe") or 0
        roic = row.get("roic") or 0
        op_margin = row.get("operating_margin") or 0

        if roe < qt["roe_min"]:
            q_flags.append(f"ROE {roe:.1%} < {qt['roe_min']:.0%} threshold")
            q_det += 30
        if roic < qt["roic_min"]:
            q_flags.append(f"ROIC {roic:.1%} < {qt['roic_min']:.0%} threshold")
            q_det += 25
        if op_margin < qt["operating_margin_min"]:
            q_flags.append(f"Op Margin {op_margin:.1%} < {qt['operating_margin_min']:.0%} threshold")
            q_det += 25
        if quality_z < qt["z_score_floor"]:
            q_flags.append(f"Quality z-score {quality_z:.2f} (bottom quartile)")
            q_det += 20
        if orig_quality is not None and quality_z < orig_quality - 0.5:
            q_flags.append(f"Quality dropped: {orig_quality:.2f} -> {quality_z:.2f}")
            q_det += 15

        factor_flags["quality"] = q_flags
        factor_deterioration["quality"] = min(q_det, 100)

        # ── 2. GROWTH DETERIORATION ────────────────────────────────────
        g_flags = []
        g_det = 0
        gt = SELL_THRESHOLDS["growth"]

        rev_growth = row.get("revenue_growth") or 0
        eps_growth = row.get("eps_growth") or 0
        fwd_eps = row.get("forward_eps") or 0
        trail_eps = row.get("trailing_eps") or 0

        if rev_growth < gt["revenue_growth_min"]:
            g_flags.append(f"Revenue growth {rev_growth:.1%} — shrinking")
            g_det += 35
        if eps_growth < gt["eps_growth_min"]:
            g_flags.append(f"EPS growth {eps_growth:.1%} — earnings collapsing")
            g_det += 35
        if trail_eps != 0 and fwd_eps != 0:
            fwd_change = (fwd_eps - trail_eps) / abs(trail_eps)
            if fwd_change < gt["forward_eps_decline"]:
                g_flags.append(f"Forward EPS declining {fwd_change:.1%} vs trailing")
                g_det += 20
        if growth_z < gt["z_score_floor"]:
            g_flags.append(f"Growth z-score {growth_z:.2f} (bottom quartile)")
            g_det += 15
        if orig_growth is not None and growth_z < orig_growth - 0.5:
            g_flags.append(f"Growth dropped: {orig_growth:.2f} -> {growth_z:.2f}")
            g_det += 15

        factor_flags["growth"] = g_flags
        factor_deterioration["growth"] = min(g_det, 100)

        # ── 3. MOMENTUM DETERIORATION ──────────────────────────────────
        m_flags = []
        m_det = 0
        mt = SELL_THRESHOLDS["momentum"]

        ret_3m = row.get("ret_3m") or 0
        ret_6m = row.get("ret_6m") or 0
        ret_12m = row.get("ret_12m") or 0

        if ret_3m < mt["ret_3m_min"]:
            m_flags.append(f"3-month return {ret_3m:.1%}")
            m_det += 25
        if ret_6m < mt["ret_6m_min"]:
            m_flags.append(f"6-month return {ret_6m:.1%}")
            m_det += 25
        if ret_12m < mt["ret_12m_min"]:
            m_flags.append(f"12-month return {ret_12m:.1%}")
            m_det += 20

        # Relative strength vs benchmark
        if spy_prices is not None and len(spy_prices) >= 252:
            bench_ret = float(spy_prices.iloc[-1] / spy_prices.iloc[-252] - 1)
            rel_str = (ret_12m if pd.notna(ret_12m) else 0) - bench_ret
            if rel_str < mt["rel_strength_min"]:
                m_flags.append(f"Trailing SPY by {rel_str:.1%} over 12 months")
                m_det += 20

        # Moving averages
        if ticker in prices.columns:
            p = prices[ticker].dropna()
            if len(p) >= 200:
                ma200 = float(p.rolling(200).mean().iloc[-1])
                ma50 = float(p.rolling(50).mean().iloc[-1]) if len(p) >= 50 else ma200
                if current_price < ma200:
                    pct_below = (current_price / ma200 - 1)
                    m_flags.append(f"Below 200-day MA by {pct_below:.1%}")
                    m_det += 15
                if ma50 < ma200:
                    m_flags.append(f"Death cross: 50MA < 200MA")
                    m_det += 10
                if current_price < ma50:
                    m_flags.append(f"Below 50-day MA")
                    m_det += 5

        if momentum_z < mt["z_score_floor"]:
            m_flags.append(f"Momentum z-score {momentum_z:.2f} (bottom quartile)")
            m_det += 10

        factor_flags["momentum"] = m_flags
        factor_deterioration["momentum"] = min(m_det, 100)

        # ── 4. VALUE TRAP / OVERVALUATION ──────────────────────────────
        v_flags = []
        v_det = 0
        vt = SELL_THRESHOLDS["value"]

        fwd_pe = row.get("forward_pe") or 0
        peg = row.get("peg_ratio") or 0
        ev_ebitda = row.get("ev_ebitda") or 0

        if fwd_pe > vt["forward_pe_max"]:
            v_flags.append(f"Forward P/E {fwd_pe:.1f} — extremely expensive")
            v_det += 30
        if peg > vt["peg_ratio_max"]:
            v_flags.append(f"PEG ratio {peg:.2f} — overpaying for growth")
            v_det += 25
        if ev_ebitda > vt["ev_ebitda_max"]:
            v_flags.append(f"EV/EBITDA {ev_ebitda:.1f} — speculative valuation")
            v_det += 25

        # Value trap: cheap but getting cheaper (negative growth + low PE)
        if fwd_pe > 0 and fwd_pe < 10 and rev_growth < 0 and eps_growth < 0:
            v_flags.append(f"VALUE TRAP: P/E {fwd_pe:.1f} but revenue AND earnings declining")
            v_det += 30

        if value_z < vt["z_score_floor"]:
            v_flags.append(f"Value z-score {value_z:.2f} (bottom quartile)")
            v_det += 15

        factor_flags["value"] = v_flags
        factor_deterioration["value"] = min(v_det, 100)

        # ── 5. RISK ESCALATION ────────────────────────────────────��────
        r_flags = []
        r_det = 0
        rt = SELL_THRESHOLDS["risk"]

        beta = row.get("beta") or 1.0
        debt_eq = row.get("debt_equity") or 0
        ann_vol = row.get("ann_volatility") or 0.20

        if beta > rt["beta_max"]:
            r_flags.append(f"Beta {beta:.2f} — extreme market sensitivity")
            r_det += 30
        if debt_eq > rt["debt_equity_max"]:
            r_flags.append(f"Debt/Equity {debt_eq:.0f}% — dangerously leveraged")
            r_det += 35
        if ann_vol > rt["volatility_max"]:
            r_flags.append(f"Volatility {ann_vol:.0%} — casino-level risk")
            r_det += 25

        if risk_z < rt["z_score_floor"]:
            r_flags.append(f"Risk z-score {risk_z:.2f} (high risk quartile)")
            r_det += 15
        if orig_risk is not None and risk_z < orig_risk - 0.5:
            r_flags.append(f"Risk worsened: {orig_risk:.2f} -> {risk_z:.2f}")
            r_det += 10

        factor_flags["risk"] = r_flags
        factor_deterioration["risk"] = min(r_det, 100)

        # ── 6. EARNINGS REVISION COLLAPSE ──────────────────────────────
        e_flags = []
        e_det = 0
        et = SELL_THRESHOLDS["earnings"]

        # Fetch fresh earnings data
        edata = loader.fetch_earnings_data(ticker)
        eps_rev = edata.get("eps_revision_pct") if edata else None
        avg_surprise = edata.get("avg_surprise") if edata else None
        rec_mean = edata.get("recommendation_mean") if edata else None
        analyst_upside = edata.get("analyst_upside") if edata else None

        if eps_rev is not None and eps_rev < et["eps_revision_min"]:
            e_flags.append(f"EPS revised down {eps_rev:.1%} — analysts slashing estimates")
            e_det += 35
        if avg_surprise is not None and avg_surprise / 100.0 < et["surprise_min"]:
            e_flags.append(f"Avg earnings surprise {avg_surprise:.1f}% — consistently missing")
            e_det += 30
        if rec_mean is not None and rec_mean > et["analyst_downgrade"]:
            e_flags.append(f"Analyst rating {rec_mean:.1f}/5 — consensus bearish")
            e_det += 20
        if analyst_upside is not None and analyst_upside < -0.10:
            e_flags.append(f"Analyst target {analyst_upside:.1%} below current price — no upside")
            e_det += 15

        if earnings_z < et["z_score_floor"]:
            e_flags.append(f"Earnings revision z-score {earnings_z:.2f} (bottom quartile)")
            e_det += 15
        if orig_earnings is not None and earnings_z < orig_earnings - 0.5:
            e_flags.append(f"Earnings sentiment dropped: {orig_earnings:.2f} -> {earnings_z:.2f}")
            e_det += 10

        factor_flags["earnings"] = e_flags
        factor_deterioration["earnings"] = min(e_det, 100)

        # ── 7. PRICE ACTION (ABSOLUTE — not weighted, acts as override) ──
        pa_flags = []
        pat = SELL_THRESHOLDS["price_action"]

        if gain <= pat["drawdown_exit"]:
            pa_flags.append(f"HARD EXIT: {gain:.1%} from buy price")
        elif gain <= pat["drawdown_critical"]:
            pa_flags.append(f"Critical drawdown: {gain:.1%} from buy price")
        elif gain <= pat["drawdown_warning"]:
            pa_flags.append(f"Drawdown warning: {gain:.1%} from buy price")

        factor_flags["price_action"] = pa_flags

        # ══════════════════════════════════════════════════════════════
        # WEIGHTED SELL SCORE (0-100)
        # ══════════════════════════════════════════════════════════════
        sell_score = (
            factor_deterioration["quality"] * SELL_WEIGHTS["quality"]
            + factor_deterioration["growth"] * SELL_WEIGHTS["growth"]
            + factor_deterioration["momentum"] * SELL_WEIGHTS["momentum"]
            + factor_deterioration["value"] * SELL_WEIGHTS["value"]
            + factor_deterioration["risk"] * SELL_WEIGHTS["risk"]
            + factor_deterioration["earnings"] * SELL_WEIGHTS["earnings_revision"]
        )

        # Hard exit override: if down -35%+ from buy, force sell score to 90+
        if gain <= pat["drawdown_exit"]:
            sell_score = max(sell_score, 90)

        # Determine signal
        if sell_score >= 85:
            signal = "URGENT SELL"
        elif sell_score >= 70:
            signal = "SELL"
        elif sell_score >= 50:
            signal = "WATCH"
        elif sell_score >= 25:
            signal = "HOLD (minor weakness)"
        else:
            signal = "HOLD"

        # Count total flags across all factors
        total_flags = sum(len(v) for v in factor_flags.values())

        results.append({
            "ticker": ticker,
            "signal": signal,
            "sell_score": sell_score,
            "composite_score": composite_score,
            "original_score": orig_score,
            "current_price": current_price,
            "buy_price": buy_price,
            "gain": gain,
            "quality_z": quality_z,
            "growth_z": growth_z,
            "momentum_z": momentum_z,
            "value_z": value_z,
            "risk_z": risk_z,
            "earnings_z": earnings_z,
            "factor_deterioration": factor_deterioration,
            "factor_flags": factor_flags,
            "total_flags": total_flags,
        })

        # Update original scores if first run
        if orig_score is None:
            holdings[ticker]["original_score"] = float(composite_score)
            holdings[ticker]["original_quality_z"] = float(quality_z)
            holdings[ticker]["original_growth_z"] = float(growth_z)
            holdings[ticker]["original_momentum_z"] = float(momentum_z)
            holdings[ticker]["original_value_z"] = float(value_z)
            holdings[ticker]["original_risk_z"] = float(risk_z)
            holdings[ticker]["original_earnings_z"] = float(earnings_z)

    # Save updated holdings
    holdings_data["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    holdings_data["last_rescore"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    save_holdings(holdings_data)

    # ─── SORT BY SELL SCORE (worst first) ─────────────────────────────
    results.sort(key=lambda x: -x["sell_score"])

    sell_list = [r for r in results if "SELL" in r["signal"]]
    watch_list = [r for r in results if r["signal"] == "WATCH"]
    hold_list = [r for r in results if "HOLD" in r["signal"]]

    # ─── OUTPUT ──────────────────────────────────────────────────────

    print(f"  Regime: {regime['regime'].upper()} | Allocation: {regime['allocation']:.0%}")
    print()

    # ── SELL SIGNALS ──────────────────────────────────────────────────
    if sell_list:
        print(f"  SELL ({len(sell_list)})")
        print(f"  {'═' * 65}")
        for s in sell_list:
            gain_str = f"+{s['gain']:.1%}" if s['gain'] >= 0 else f"{s['gain']:.1%}"
            print(f"\n  {s['ticker']:<8} SELL SCORE: {s['sell_score']:.0f}/100 — {s['signal']}")
            print(f"  Price: ${s['current_price']:.2f} ({gain_str} since buy)")
            print(f"  Buy Score: {s['original_score']:.0f} -> Current: {s['composite_score']:.0f}")
            print()
            print(f"  {'Factor':<22} {'Deterioration':>15} {'Details'}")
            print(f"  {'─' * 65}")
            for factor in ["quality", "growth", "momentum", "value", "risk", "earnings"]:
                det = s["factor_deterioration"][factor]
                flags = s["factor_flags"][factor]
                bar = "█" * int(det / 5) + "░" * (20 - int(det / 5))
                det_label = f"{det:.0f}/100"
                print(f"  {factor.capitalize():<22} {det_label:>8} {bar}")
                for flag in flags:
                    print(f"  {'':>22}          {flag}")
            # Price action (non-weighted override)
            if s["factor_flags"]["price_action"]:
                print(f"  {'Price Action':<22}")
                for flag in s["factor_flags"]["price_action"]:
                    print(f"  {'':>22}          {flag}")
            print()

    # ── WATCH SIGNALS ─────────────────────────────��───────────────────
    if watch_list:
        print(f"  WATCH ({len(watch_list)})")
        print(f"  {'═' * 65}")
        for s in watch_list:
            gain_str = f"+{s['gain']:.1%}" if s['gain'] >= 0 else f"{s['gain']:.1%}"
            print(f"\n  {s['ticker']:<8} SELL SCORE: {s['sell_score']:.0f}/100 — {s['signal']}")
            print(f"  Price: ${s['current_price']:.2f} ({gain_str} since buy)")
            print(f"  {'Factor':<22} {'Deterioration':>15}")
            print(f"  {'─' * 45}")
            for factor in ["quality", "growth", "momentum", "value", "risk", "earnings"]:
                det = s["factor_deterioration"][factor]
                if det > 0:
                    flags = s["factor_flags"][factor]
                    bar = "█" * int(det / 5) + "░" * (20 - int(det / 5))
                    print(f"  {factor.capitalize():<22} {det:.0f}/100 {bar}")
                    for flag in flags:
                        print(f"  {'':>22}       {flag}")
            print()

    # ── HOLD SIGNALS ──────────────────────────────────────────────────
    if hold_list:
        print(f"  HOLD ({len(hold_list)})")
        print(f"  {'═' * 65}")
        print(f"  {'Ticker':<8} {'Sell Score':>11} {'Buy Score':>10} {'Now':>6} {'Price':>10} {'Gain':>10} {'Flags':>6}")
        print(f"  {'─' * 65}")
        for s in sorted(hold_list, key=lambda x: x["sell_score"]):
            gain_str = f"+{s['gain']:.1%}" if s['gain'] >= 0 else f"{s['gain']:.1%}"
            orig = f"{s['original_score']:.0f}" if s['original_score'] else "—"
            print(
                f"  {s['ticker']:<8} {s['sell_score']:>9.0f}/100 {orig:>10} "
                f"{s['composite_score']:>5.0f} ${s['current_price']:>8.2f} {gain_str:>10} {s['total_flags']:>5}"
            )
    print()

    # ── FACTOR HEATMAP ────────────────────────────────────────────────
    print(f"  FACTOR Z-SCORE HEATMAP")
    print(f"  {'─' * 65}")
    print(f"  {'Ticker':<8} {'Quality':>9} {'Growth':>9} {'Momentum':>9} {'Value':>9} {'Risk':>9} {'Earnings':>9}")
    print(f"  {'─' * 65}")
    for r in results:
        def fmt_z(z):
            if z >= 1.0: return f"  {z:>5.2f}+"
            elif z >= 0: return f"  {z:>5.2f} "
            elif z > -1.0: return f" {z:>6.2f} "
            else: return f" {z:>6.2f}-"
        print(
            f"  {r['ticker']:<8}"
            f"{fmt_z(r['quality_z'])}"
            f"{fmt_z(r['growth_z'])}"
            f"{fmt_z(r['momentum_z'])}"
            f"{fmt_z(r['value_z'])}"
            f"{fmt_z(r['risk_z'])}"
            f"{fmt_z(r['earnings_z'])}"
        )
    print()

    # ── SUMMARY ───────────────────────────────────────────────────────
    print(f"  {'═' * 65}")
    print(f"  SUMMARY")
    print(f"  {'─' * 65}")
    print(f"  Total holdings:    {len(tickers)}")
    print(f"  SELL:              {len(sell_list)}")
    print(f"  WATCH:             {len(watch_list)}")
    print(f"  HOLD:              {len(hold_list)}")

    if sell_list:
        sell_tickers = ", ".join(s["ticker"] for s in sell_list)
        print(f"\n  ACTION REQUIRED:")
        print(f"  1. Sell: {sell_tickers}")
        print(f"  2. Run buy engine: python main.py")
        print(f"  3. Replace with top-ranked stocks not already held")
        print(f"  4. Update holdings: edit portfolio_holdings.json")
    elif watch_list:
        watch_tickers = ", ".join(s["ticker"] for s in watch_list)
        print(f"\n  WATCH LIST: {watch_tickers}")
        print(f"  No immediate action. Check weekly smoke alarm.")
    else:
        print(f"\n  Portfolio is healthy. No action needed.")

    print(f"  {'═' * 65}\n")

    # ── SAVE REPORT ───────────────────────────────────────────────────
    report_path = config.OUTPUT_DIR / f"monthly_rescore_{datetime.now().strftime('%Y%m%d')}.csv"
    report_rows = []
    for r in results:
        report_rows.append({
            "ticker": r["ticker"],
            "signal": r["signal"],
            "sell_score": r["sell_score"],
            "composite_score": r["composite_score"],
            "original_score": r["original_score"],
            "current_price": r["current_price"],
            "buy_price": r["buy_price"],
            "gain_pct": r["gain"],
            "quality_z": r["quality_z"],
            "quality_det": r["factor_deterioration"]["quality"],
            "growth_z": r["growth_z"],
            "growth_det": r["factor_deterioration"]["growth"],
            "momentum_z": r["momentum_z"],
            "momentum_det": r["factor_deterioration"]["momentum"],
            "value_z": r["value_z"],
            "value_det": r["factor_deterioration"]["value"],
            "risk_z": r["risk_z"],
            "risk_det": r["factor_deterioration"]["risk"],
            "earnings_z": r["earnings_z"],
            "earnings_det": r["factor_deterioration"]["earnings"],
            "total_flags": r["total_flags"],
        })
    pd.DataFrame(report_rows).to_csv(report_path, index=False)
    logger.info(f"Monthly report saved: {report_path}")


# ─── CLI ──────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description="Mula Sell Engine")
    parser.add_argument("--weekly", action="store_true", help="Weekly smoke alarm")
    parser.add_argument("--monthly", action="store_true", help="Monthly full 6-factor rescore")
    parser.add_argument("--setup", action="store_true", help="Set up portfolio holdings")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.setup:
        setup_holdings()
        return

    if not args.weekly and not args.monthly:
        print("\n  Usage:")
        print("    python sell_engine.py --setup     # First time: enter holdings")
        print("    python sell_engine.py --weekly     # Sunday smoke alarm")
        print("    python sell_engine.py --monthly    # Monthly full rescore")
        print()
        return

    holdings_data = load_holdings()

    if args.weekly:
        run_weekly(holdings_data)

    if args.monthly:
        run_monthly(holdings_data)


if __name__ == "__main__":
    main()
