"""
make_static_report.py - build a standalone index.html for the GitHub Pages option.

    python scripts/make_static_report.py

Writes index.html in the project root with the same charts as the Streamlit app,
rendered for one fixed slice (2011 up to the last complete month, all markets,
all categories, all customers). Plotly is loaded from its CDN, so the file stays
small. Push it to GitHub and enable Pages to publish it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app as dash  # noqa: E402  (path has to be set before the import)


def main() -> None:
    df = dash.read_data()
    end = pd.Timestamp(df["InvoiceDate"].max().date())
    end = (end.to_period("M").to_timestamp() - pd.Timedelta(days=1))
    start = pd.Timestamp("2011-01-01")

    current = dash.filter_data(df, start, end)
    prev_start, prev_end = dash.previous_window(start, end)
    previous = dash.filter_data(df, prev_start, prev_end)

    k = dash.compute_kpis(current)
    pk = dash.compute_kpis(previous)
    notes = dash.build_insights(current, previous, k, pk)

    def kpi_row() -> str:
        cells = []
        for label, value, key in [
            ("Revenue", dash.fmt_gbp(k["revenue"]), "revenue"),
            ("Orders", dash.fmt_int(k["orders"]), "orders"),
            ("Units sold", dash.fmt_int(k["units"]), "units"),
            ("Avg order value", dash.fmt_gbp(k["aov"]), "aov"),
            ("Active customers", dash.fmt_int(k["customers"]), "customers"),
        ]:
            change = dash.pct_change(k[key], pk[key])
            delta = "" if change is None else f"<div class='delta'>{change:+.1f}% vs previous period</div>"
            cells.append(f"<div class='kpi'><div class='label'>{label}</div>"
                         f"<div class='value'>{value}</div>{delta}</div>")
        return "<div class='kpis'>" + "".join(cells) + "</div>"

    insight_html = "".join(
        f"<div class='insight {n['level']}'><b>{n['title']}</b><br>{n['body']}</div>" for n in notes[:4]
    )

    figures = [
        dash.chart_trend(current, previous),
        dash.chart_category_comparison(current, previous),
        dash.chart_markets(current),
        dash.chart_heatmap(current),
        dash.chart_price_vs_volume(current),
    ]
    charts_html = "".join(fig.to_html(full_html=False, include_plotlyjs="cdn") for fig in figures)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Executive BI Dashboard - Online Retail II</title>
<style>
  body {{ font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
         margin: 0; padding: 32px 24px; color: #0F172A; background: #fff; }}
  main {{ max-width: 1100px; margin: 0 auto; }}
  h1 {{ font-size: 28px; margin: 0 0 6px; }}
  .sub {{ color: #475569; font-size: 14px; margin-bottom: 24px; }}
  .kpis {{ display: flex; flex-wrap: wrap; gap: 28px; margin: 18px 0 26px; }}
  .kpi .label {{ font-size: 13px; color: #475569; }}
  .kpi .value {{ font-size: 30px; font-weight: 600; }}
  .kpi .delta {{ font-size: 12px; color: #2563EB; }}
  .insight {{ border-left: 4px solid #2563EB; background: #F1F5F9; padding: 12px 16px;
              margin: 10px 0; font-size: 14px; border-radius: 4px; }}
  .insight.success {{ border-color: #10B981; }}
  .insight.warning {{ border-color: #F59E0B; }}
  footer {{ margin-top: 32px; font-size: 12px; color: #64748B; }}
  footer a {{ color: #2563EB; }}
</style>
</head>
<body>
<main>
  <h1>Executive BI Dashboard: Online Retail II</h1>
  <div class="sub">{start:%d %b %Y} to {end:%d %b %Y} &middot; compared with
    {prev_start:%d %b %Y} to {prev_end:%d %b %Y} &middot; {len(current):,} transactions</div>
  {kpi_row()}
  <h2 style="font-size:19px">Automated insights</h2>
  {insight_html}
  <h2 style="font-size:19px">Visuals</h2>
  {charts_html}
  <footer>
    Data: Online Retail II, UCI Machine Learning Repository, dataset 502
    (<a href="{dash.DATA_SOURCE_URL}">archive.ics.uci.edu</a>), DOI
    <a href="{dash.DATA_DOI}">10.24432/C5CG6D</a>. Static export built by
    <code>scripts/make_static_report.py</code>; the interactive filtered version is the Streamlit app.
  </footer>
</main>
</body>
</html>
"""
    out = ROOT / "index.html"
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
