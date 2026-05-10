"""
reporter_html.py — Rich HTML Dashboard with Factor Breakdown
=============================================================
Standalone module to avoid heredoc/quoting issues. Renders a
professional dark-theme dashboard showing the 6 factor z-scores
as a color-coded heatmap so users can see WHY each stock scored
where it did.
"""

from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd


# ─── FORMATTERS ──────────────────────────────────────────────────────
def _fmt_pct(x, decimals=1):
    if x is None or pd.isna(x):
        return "—"
    return f"{x * 100:+.{decimals}f}%"


def _fmt_score(x):
    if x is None or pd.isna(x):
        return "—"
    return f"{x:.1f}"


def _fmt_billion(x):
    if x is None or pd.isna(x) or x == 0:
        return "—"
    if x >= 1e12:
        return f"${x/1e12:.1f}T"
    if x >= 1e9:
        return f"${x/1e9:.1f}B"
    if x >= 1e6:
        return f"${x/1e6:.0f}M"
    return f"${x:.0f}"


def _z_cell(z):
    """Render a z-score as a colored heatmap cell."""
    if z is None or pd.isna(z):
        return '<td class="z-cell z-na">—</td>'
    z = max(-3, min(3, float(z)))
    if z >= 1.5:
        cls = "z-very-pos"
    elif z >= 0.5:
        cls = "z-pos"
    elif z >= -0.5:
        cls = "z-neutral"
    elif z >= -1.5:
        cls = "z-neg"
    else:
        cls = "z-very-neg"
    return f'<td class="z-cell {cls}">{z:+.2f}</td>'


def _ret_cell(ret):
    if ret is None or pd.isna(ret):
        return '<td class="ret ret-flat">—</td>'
    if ret > 0.50:
        cls = "ret-hot"
    elif ret > 0:
        cls = "ret-pos"
    elif ret < 0:
        cls = "ret-neg"
    else:
        cls = "ret-flat"
    return f'<td class="ret {cls}">{_fmt_pct(ret)}</td>'


def _safe_get(row, key, default=None):
    val = row.get(key, default)
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return default
    return val


# ─── ROW BUILDERS ────────────────────────────────────────────────────
def _build_top_row(row):
    score = row.get("composite_score", 0) or 0
    if score >= 90:
        score_class = "score-high"
    elif score >= 70:
        score_class = "score-mid"
    else:
        score_class = "score-low"

    roe = _safe_get(row, "roe")
    rev_g = _safe_get(row, "revenue_growth")
    fpe = _safe_get(row, "forward_pe")

    fpe_str = f"{fpe:.1f}" if fpe is not None else "—"
    roe_str = _fmt_pct(roe, 0) if roe is not None else "—"
    rev_str = _fmt_pct(rev_g, 0) if rev_g is not None else "—"

    name = (row.get("name") or "")[:32]
    sector = row.get("sector") or ""

    return f"""
    <tr>
        <td class="rank">{int(row.get('rank', 0))}</td>
        <td class="ticker">{row['ticker']}</td>
        <td class="name">{name}</td>
        <td class="sector">{sector}</td>
        <td class="score {score_class}">{_fmt_score(score)}</td>
        {_z_cell(row.get('quality_z'))}
        {_z_cell(row.get('growth_z'))}
        {_z_cell(row.get('momentum_z'))}
        {_z_cell(row.get('value_z'))}
        {_z_cell(row.get('risk_z'))}
        {_z_cell(row.get('earnings_z'))}
        {_ret_cell(row.get('ret_3m'))}
        <td class="num">{_fmt_billion(row.get('market_cap_usd', 0))}</td>
        <td class="num">{fpe_str}</td>
        <td class="num">{roe_str}</td>
        <td class="num">{rev_str}</td>
    </tr>
    """


def _build_portfolio_row(row):
    wt = row.get("weight", 0) or 0
    score = row.get("composite_score", 0) or 0
    name = (row.get("name") or "")[:32]
    sector = row.get("sector") or ""
    bar_width = min(wt * 200, 100)
    return f"""
    <tr>
        <td class="ticker">{row['ticker']}</td>
        <td class="name">{name}</td>
        <td class="sector">{sector}</td>
        <td class="weight">
            <div class="weight-bar">
                <div class="weight-fill" style="width:{bar_width:.0f}%"></div>
                <span>{wt*100:.1f}%</span>
            </div>
        </td>
        <td class="score">{_fmt_score(score)}</td>
        {_ret_cell(row.get('ret_3m'))}
    </tr>
    """


# ─── CSS ─────────────────────────────────────────────────────────────
CSS = """
* { margin: 0; padding: 0; box-sizing: border-box; }
body {
    font-family: -apple-system, 'SF Pro Display', 'Inter', system-ui, sans-serif;
    background: #0a0e1a; color: #e4e6eb; padding: 32px 20px; line-height: 1.5;
}
.container { max-width: 1700px; margin: 0 auto; }
.header {
    background: linear-gradient(135deg, #1a2332 0%, #131822 100%);
    border: 1px solid #2a3548; border-radius: 12px;
    padding: 28px 36px; margin-bottom: 28px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}
.header h1 {
    font-size: 26px; font-weight: 700; letter-spacing: -0.02em;
    background: linear-gradient(90deg, #60a5fa, #a78bfa);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 4px;
}
.header .subtitle { color: #8b94a8; font-size: 14px; }
.header .meta {
    display: flex; gap: 28px; margin-top: 20px; padding-top: 20px;
    border-top: 1px solid #2a3548; flex-wrap: wrap;
}
.meta-item { display: flex; flex-direction: column; gap: 2px; }
.meta-label { font-size: 10px; text-transform: uppercase; letter-spacing: 0.1em; color: #6b7488; }
.meta-value { font-size: 14px; font-weight: 600; color: #e4e6eb; }
.regime-on { color: #4ade80; }
.section { margin-bottom: 32px; }
.section-header {
    display: flex; align-items: center; gap: 12px;
    margin-bottom: 12px; padding-bottom: 10px;
    border-bottom: 1px solid #2a3548;
}
.section-header h2 { font-size: 17px; font-weight: 600; letter-spacing: -0.01em; }
.section-header .badge {
    background: #1e2939; color: #60a5fa; padding: 3px 9px;
    border-radius: 6px; font-size: 11px; font-weight: 500;
}
.factor-legend {
    display: flex; gap: 14px; align-items: center;
    margin-bottom: 12px; font-size: 11px; color: #8b94a8;
    flex-wrap: wrap;
}
.factor-legend .swatch {
    display: inline-block; width: 14px; height: 12px;
    border-radius: 2px; vertical-align: middle; margin: 0 4px;
}
.swatch.s-vp { background: #14532d; }
.swatch.s-p  { background: #166534; }
.swatch.s-n  { background: #1e293b; }
.swatch.s-m  { background: #7f1d1d; }
.swatch.s-vm { background: #991b1b; }
.table-wrap { overflow-x: auto; border-radius: 12px; }
table {
    width: 100%; border-collapse: collapse;
    background: #131822; border-radius: 12px; overflow: hidden;
    border: 1px solid #2a3548; font-size: 13px;
}
th {
    background: #1a2332; padding: 10px 12px; text-align: left;
    font-size: 10px; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.06em; color: #8b94a8;
    border-bottom: 1px solid #2a3548; white-space: nowrap;
}
th.right { text-align: right; }
th.center { text-align: center; }
td { padding: 9px 12px; border-bottom: 1px solid #1e2939; white-space: nowrap; }
tr:last-child td { border-bottom: none; }
tr:hover td { background: #1a2332; }
.rank { color: #6b7488; font-variant-numeric: tabular-nums; }
.ticker { font-weight: 700; color: #60a5fa; font-family: 'SF Mono', monospace; }
.name { color: #d4d6db; }
.sector { color: #8b94a8; font-size: 12px; }
.score, .ret, .num, .weight { text-align: right; font-variant-numeric: tabular-nums; }
.score-high { color: #4ade80; font-weight: 600; }
.score-mid { color: #fbbf24; font-weight: 500; }
.score-low { color: #94a3b8; }
.ret-pos { color: #4ade80; }
.ret-neg { color: #f87171; }
.ret-flat { color: #94a3b8; }
.ret-hot { color: #fb923c; font-weight: 600; }
.ret-hot::before { content: "WARN "; }
.z-cell {
    text-align: center; font-variant-numeric: tabular-nums;
    font-size: 12px; font-weight: 500;
    border-left: 1px solid #1e2939;
}
.z-very-pos { background: #14532d; color: #bbf7d0; }
.z-pos      { background: #166534; color: #d1fae5; }
.z-neutral  { background: #1e293b; color: #94a3b8; }
.z-neg      { background: #7f1d1d; color: #fecaca; }
.z-very-neg { background: #991b1b; color: #fee2e2; }
.z-na       { background: #131822; color: #475569; }
.weight-bar {
    position: relative; background: #1e2939; border-radius: 4px;
    height: 22px; overflow: hidden; min-width: 100px;
}
.weight-fill {
    background: linear-gradient(90deg, #60a5fa, #a78bfa);
    height: 100%; border-radius: 4px;
}
.weight-bar span {
    position: absolute; right: 8px; top: 50%; transform: translateY(-50%);
    font-size: 12px; font-weight: 600; color: white; mix-blend-mode: difference;
}
.summary-row { display: flex; gap: 14px; margin-bottom: 14px; flex-wrap: wrap; }
.summary-card {
    background: #131822; border: 1px solid #2a3548; border-radius: 10px;
    padding: 14px 18px; flex: 1; min-width: 140px;
}
.summary-label { font-size: 10px; text-transform: uppercase; letter-spacing: 0.08em; color: #6b7488; margin-bottom: 4px; }
.summary-value { font-size: 22px; font-weight: 700; color: #e4e6eb; }
.chips-container { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 14px; }
.chip {
    display: inline-flex; align-items: center; gap: 8px;
    background: #1a2332; border: 1px solid #2a3548; border-radius: 20px;
    padding: 5px 13px; font-size: 12px;
}
.chip-label { color: #d4d6db; }
.chip-value { color: #60a5fa; font-weight: 600; }
.footer { text-align: center; color: #6b7488; font-size: 11px; margin-top: 32px; }
"""


# ─── MAIN RENDERER ───────────────────────────────────────────────────
def render_html(
    top: pd.DataFrame,
    portfolio: pd.DataFrame,
    output_path: Path,
    *,
    universe_size: int,
    regime: str,
    allocation: float,
):
    """Render a standalone HTML dashboard with factor breakdown."""
    timestamp = datetime.now().strftime("%A, %d %B %Y at %H:%M")

    top_rows = "\n".join(_build_top_row(r) for _, r in top.iterrows())

    portfolio_html = ""
    if portfolio is not None and not portfolio.empty:
        portfolio_rows = "\n".join(
            _build_portfolio_row(r) for _, r in portfolio.iterrows()
        )

        sector_weights = (
            portfolio.groupby("sector")["weight"].sum().sort_values(ascending=False)
        )
        sector_chips = " ".join(
            f'<span class="chip"><span class="chip-label">{sec}</span>'
            f'<span class="chip-value">{wt*100:.0f}%</span></span>'
            for sec, wt in sector_weights.items()
        )

        total_wt = portfolio["weight"].sum()
        avg_score = (
            (portfolio["composite_score"] * portfolio["weight"]).sum() / total_wt
            if total_wt > 0
            else 0
        )

        portfolio_html = f"""
        <div class="section">
            <div class="section-header">
                <h2>Final Portfolio</h2>
                <span class="badge">{len(portfolio)} positions</span>
            </div>
            <div class="summary-row">
                <div class="summary-card">
                    <div class="summary-label">Positions</div>
                    <div class="summary-value">{len(portfolio)}</div>
                </div>
                <div class="summary-card">
                    <div class="summary-label">Invested</div>
                    <div class="summary-value">{total_wt*100:.1f}%</div>
                </div>
                <div class="summary-card">
                    <div class="summary-label">Avg Score</div>
                    <div class="summary-value">{avg_score:.1f}</div>
                </div>
            </div>
            <div class="chips-container">{sector_chips}</div>
            <div style="height:14px"></div>
            <div class="table-wrap"><table>
                <thead><tr>
                    <th>Ticker</th><th>Name</th><th>Sector</th>
                    <th class="right">Weight</th>
                    <th class="right">Score</th>
                    <th class="right">3M</th>
                </tr></thead>
                <tbody>{portfolio_rows}</tbody>
            </table></div>
        </div>
        """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Alpha Factor Engine — {datetime.now().strftime('%Y-%m-%d')}</title>
<style>{CSS}</style>
</head>
<body>
<div class="container">
    <div class="header">
        <h1>Alpha Factor Engine</h1>
        <div class="subtitle">Resilience-tilted 1-year hold portfolio</div>
        <div class="meta">
            <div class="meta-item">
                <div class="meta-label">Generated</div>
                <div class="meta-value">{timestamp}</div>
            </div>
            <div class="meta-item">
                <div class="meta-label">Universe</div>
                <div class="meta-value">{universe_size} stocks</div>
            </div>
            <div class="meta-item">
                <div class="meta-label">Regime</div>
                <div class="meta-value regime-on">● {regime}</div>
            </div>
            <div class="meta-item">
                <div class="meta-label">Allocation</div>
                <div class="meta-value">{allocation*100:.0f}%</div>
            </div>
        </div>
    </div>

    {portfolio_html}

    <div class="section">
        <div class="section-header">
            <h2>Top Candidates — Factor Breakdown</h2>
            <span class="badge">{len(top)} ranked</span>
        </div>
        <div class="factor-legend">
            <strong style="color:#d4d6db">Factor z-scores:</strong>
            <span><span class="swatch s-vm"></span>≤ −1.5 (very weak)</span>
            <span><span class="swatch s-m"></span>−1.5 to −0.5 (weak)</span>
            <span><span class="swatch s-n"></span>−0.5 to +0.5 (neutral)</span>
            <span><span class="swatch s-p"></span>+0.5 to +1.5 (strong)</span>
            <span><span class="swatch s-vp"></span>≥ +1.5 (very strong)</span>
            <span style="margin-left:auto;color:#6b7488;">Higher = stronger on that factor</span>
        </div>
        <div class="table-wrap"><table>
            <thead><tr>
                <th>#</th><th>Ticker</th><th>Name</th><th>Sector</th>
                <th class="right">Score</th>
                <th class="center" title="Quality: ROE, ROIC, margins, balance sheet">Qual</th>
                <th class="center" title="Growth: revenue and EPS growth rates">Grw</th>
                <th class="center" title="Momentum: price trend, volatility-adjusted">Mom</th>
                <th class="center" title="Value: P/E, P/B, P/S (inverse, cheaper = higher)">Val</th>
                <th class="center" title="Risk: low beta, low volatility = positive">Risk</th>
                <th class="center" title="Earnings revisions: analyst upgrades, surprises">EarRev</th>
                <th class="right">3M</th>
                <th class="right">Mkt Cap</th>
                <th class="right">Fwd P/E</th>
                <th class="right">ROE</th>
                <th class="right">Rev Grw</th>
            </tr></thead>
            <tbody>{top_rows}</tbody>
        </table></div>
    </div>

    <div class="footer">
        Alpha Factor Engine • Quality / Growth / Momentum / Value / Risk / Earnings Revisions • Resilience-tilted composite
    </div>
</div>
</body>
</html>"""

    output_path.write_text(html)
    return output_path
