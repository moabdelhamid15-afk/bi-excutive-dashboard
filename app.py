"""
Executive BI Dashboard - Online Retail II
=========================================
BIDM Section 5, Assignment 3.

Run it:
    pip install -r requirements.txt
    streamlit run app.py

Self-test (no browser, checks the numbers):
    python app.py --selftest

Data: UCI Machine Learning Repository, "Online Retail II" (dataset 502)
https://archive.ics.uci.edu/dataset/502/online+retail+ii
Chen, D. (2012). Online Retail II. DOI: 10.24432/C5CG6D
1,037,022 cleaned transactions, 1 Dec 2009 - 9 Dec 2011, GBP.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR / "data" / "online_retail_clean.csv.gz"

DATA_SOURCE_URL = "https://archive.ics.uci.edu/dataset/502/online+retail+ii"
DATA_DOI = "https://doi.org/10.24432/C5CG6D"

BLUE = "#2563EB"
GREEN = "#10B981"
AMBER = "#F59E0B"
RED = "#EF4444"
GREY = "#94A3B8"

READ_DTYPES = {
    "Invoice": "string",
    "StockCode": "string",
    "Description": "string",
    "Country": "string",
    "Category": "string",
    "CustomerType": "string",
}

WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ---------------------------------------------------------------------------
# Data loading  (relative path + @st.cache_data, as the brief requires)
# ---------------------------------------------------------------------------
def read_data(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Read the cleaned dataset from disk. Plain function so --selftest can use it."""
    df = pd.read_csv(
        path,
        dtype=READ_DTYPES,
        parse_dates=["InvoiceDate"],
    )
    df["CustomerID"] = df["CustomerID"].astype("Int64")
    df["Revenue"] = df["Revenue"].astype("float64")
    df["Quantity"] = df["Quantity"].astype("int32")
    df["UnitPrice"] = df["UnitPrice"].astype("float64")
    return df


@st.cache_data(show_spinner="Loading retail transactions...")
def load_data(path: str = str(DATA_PATH)) -> pd.DataFrame:
    """Cached loader: the CSV is read once per server process, not on every click."""
    return read_data(path)


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------
def filter_data(
    df: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    countries: list[str] | None = None,
    categories: list[str] | None = None,
    customer_type: str = "All customers",
    min_order_value: float = 0.0,
) -> pd.DataFrame:
    """Slice the cube: date window x market x category x customer type x order size.

    `end` is inclusive (the whole end day). Empty selections mean "no filter".
    """
    start = pd.Timestamp(start).normalize()
    end_exclusive = pd.Timestamp(end).normalize() + pd.Timedelta(days=1)

    mask = (df["InvoiceDate"] >= start) & (df["InvoiceDate"] < end_exclusive)
    if countries:
        mask &= df["Country"].isin(countries)
    if categories:
        mask &= df["Category"].isin(categories)
    if customer_type == "Registered only":
        mask &= df["CustomerType"] == "Registered"
    elif customer_type == "Guest only":
        mask &= df["CustomerType"] == "Guest"

    out = df.loc[mask]
    if min_order_value and min_order_value > 0:
        order_value = out.groupby("Invoice")["Revenue"].transform("sum")
        out = out.loc[order_value >= min_order_value]
    return out


def previous_window(start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The equally long window immediately before [start, end]."""
    start = pd.Timestamp(start).normalize()
    end = pd.Timestamp(end).normalize()
    days = (end - start).days + 1
    prev_end = start - pd.Timedelta(days=1)
    prev_start = prev_end - pd.Timedelta(days=days - 1)
    return prev_start, prev_end


# ---------------------------------------------------------------------------
# KPI engine
# ---------------------------------------------------------------------------
def compute_kpis(df: pd.DataFrame) -> dict[str, float]:
    """Headline numbers for one slice of data."""
    if df.empty:
        return {
            "revenue": 0.0, "orders": 0, "units": 0,
            "aov": 0.0, "customers": 0, "products": 0, "countries": 0,
        }
    orders = int(df["Invoice"].nunique())
    revenue = float(df["Revenue"].sum())
    return {
        "revenue": revenue,
        "orders": orders,
        "units": int(df["Quantity"].sum()),
        "aov": revenue / orders if orders else 0.0,
        "customers": int(df.loc[df["CustomerType"] == "Registered", "CustomerID"].nunique()),
        "products": int(df["StockCode"].nunique()),
        "countries": int(df["Country"].nunique()),
    }


def pct_change(current: float, previous: float) -> float | None:
    """Percent change, or None when there is no baseline to compare against."""
    if previous is None or previous == 0 or pd.isna(previous):
        return None
    return (current - previous) / previous * 100.0


def fmt_gbp(value: float) -> str:
    if abs(value) >= 1_000_000:
        return f"£{value / 1_000_000:,.2f}M"
    if abs(value) >= 1_000:
        return f"£{value / 1_000:,.1f}K"
    return f"£{value:,.0f}"


def fmt_int(value: float) -> str:
    return f"{value:,.0f}"


# ---------------------------------------------------------------------------
# Automated insight engine  (Section 3 if/elif/else logic, applied to live KPIs)
# ---------------------------------------------------------------------------
def build_insights(df: pd.DataFrame, prev: pd.DataFrame, kpis: dict, prev_kpis: dict) -> list[dict]:
    """Return a list of {level, title, body} business callouts, worst problem first."""
    notes: list[dict] = []
    if df.empty:
        return notes

    # 1. Category momentum: what is growing, what is slipping.
    cur_cat = df.groupby("Category", observed=True)["Revenue"].sum()
    prev_cat = prev.groupby("Category", observed=True)["Revenue"].sum() if not prev.empty else pd.Series(dtype=float)
    joined = pd.DataFrame({"current": cur_cat, "previous": prev_cat}).fillna(0.0)
    joined["change"] = joined["current"] - joined["previous"]
    joined["pct"] = np.where(joined["previous"] > 0, joined["change"] / joined["previous"] * 100, np.nan)
    joined = joined.sort_values("change", ascending=False)

    if len(joined) > 1 and joined["previous"].sum() > 0:
        best = joined.index[0]
        worst = joined.index[-1]
        b = joined.loc[best]
        w = joined.loc[worst]
        if b["change"] > 0:
            pct_txt = f" ({b['pct']:+.1f}%)" if not pd.isna(b["pct"]) else ""
            notes.append({
                "level": "success",
                "title": f"Fastest-growing category: {best}",
                "body": (f"{best} added {fmt_gbp(b['change'])}{pct_txt} versus the previous "
                         f"period of equal length, the largest gain in the portfolio."),
            })
        if w["change"] < 0:
            pct_txt = f" ({w['pct']:+.1f}%)" if not pd.isna(w["pct"]) else ""
            notes.append({
                "level": "warning",
                "title": f"Losing ground: {worst}",
                "body": (f"{worst} fell {fmt_gbp(abs(w['change']))}{pct_txt} versus the previous "
                         f"period. Check stock availability and pricing on its top SKUs."),
            })

    # 2. Concentration risk: how much rides on a handful of products.
    prod_rev = df.groupby("Description", observed=True)["Revenue"].sum().sort_values(ascending=False)
    if len(prod_rev) >= 10:
        top10_share = prod_rev.head(10).sum() / prod_rev.sum() * 100
        level = "warning" if top10_share > 25 else "info"
        notes.append({
            "level": level,
            "title": f"Top 10 products = {top10_share:.1f}% of revenue",
            "body": (f"{prod_rev.index[0]} alone brings in {fmt_gbp(prod_rev.iloc[0])}. "
                     + ("That is a concentration risk: a stock-out on these lines hits the "
                        "month hard." if top10_share > 25 else
                        "Revenue is spread across many lines, so no single SKU can sink the month.")),
        })

    # 3. Market dependence.
    country_rev = df.groupby("Country", observed=True)["Revenue"].sum().sort_values(ascending=False)
    if len(country_rev) > 1:
        top_country = country_rev.index[0]
        share = country_rev.iloc[0] / country_rev.sum() * 100
        notes.append({
            "level": "info",
            "title": f"{top_country} is {share:.1f}% of revenue",
            "body": (f"{top_country} contributes {fmt_gbp(country_rev.iloc[0])} of "
                     f"{fmt_gbp(country_rev.sum())}. The remaining {len(country_rev) - 1} markets "
                     f"share {fmt_gbp(country_rev.iloc[1:].sum())}."),
        })

    # 4. Seasonality: the single strongest month.
    monthly = df.groupby(df["InvoiceDate"].dt.to_period("M").astype(str))["Revenue"].sum()
    if len(monthly) >= 2:
        peak_month = monthly.idxmax()
        notes.append({
            "level": "info",
            "title": f"Peak month: {peak_month}",
            "body": (f"{peak_month} delivered {fmt_gbp(monthly.max())}, "
                     f"{monthly.max() / monthly.mean():.1f}x the average month in this view. "
                     "Staff and stock up ahead of it next year."),
        })

    # 5. Order value movement, the simplest executive health check.
    aov_delta = pct_change(kpis["aov"], prev_kpis["aov"])
    if aov_delta is not None and abs(aov_delta) >= 5:
        verb = "up" if aov_delta > 0 else "down"
        notes.append({
            "level": "success" if aov_delta > 0 else "warning",
            "title": f"Average order value {verb} {abs(aov_delta):.1f}%",
            "body": (f"Basket size moved from {fmt_gbp(prev_kpis['aov'])} to {fmt_gbp(kpis['aov'])}. "
                     + ("Bundle the top accessories into the best sellers to push it further."
                        if aov_delta > 0 else
                        "Look at discounting and small single-item orders in the biggest category.")),
        })
    return notes


# ---------------------------------------------------------------------------
# Charts  (trend, comparison, relationship, drill-down)
# ---------------------------------------------------------------------------
def monthly_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["Month", "Revenue", "Orders"])
    out = (
        df.assign(Month=df["InvoiceDate"].dt.to_period("M").dt.to_timestamp())
        .groupby("Month")
        .agg(Revenue=("Revenue", "sum"), Orders=("Invoice", "nunique"))
        .reset_index()
    )
    return out


def chart_trend(df: pd.DataFrame, prev: pd.DataFrame) -> go.Figure:
    """Visual 1 - trend: monthly revenue (bars) against order volume (line, right axis)."""
    cur = monthly_frame(df)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=cur["Month"], y=cur["Revenue"], name="Revenue (£)",
            marker_color=BLUE, opacity=0.85,
            hovertemplate="£%{y:,.0f}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=cur["Month"], y=cur["Orders"], name="Orders",
            mode="lines+markers", line=dict(color=GREEN, width=3),
            marker=dict(size=7), hovertemplate="%{y:,.0f} orders<extra></extra>",
        ),
        secondary_y=True,
    )
    if not prev.empty:
        pm = monthly_frame(prev)
        fig.add_trace(
            go.Scatter(
                x=cur["Month"], y=pm["Revenue"].to_numpy()[: len(cur)],
                name="Revenue, previous period", mode="lines",
                line=dict(color=GREY, width=2, dash="dot"),
                hovertemplate="£%{y:,.0f}<extra></extra>",
            ),
            secondary_y=False,
        )
    fig.update_layout(
        hovermode="x unified", template="plotly_white", height=400,
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="top", y=-0.18, x=0),
        title=dict(text="Monthly revenue and order volume", font=dict(size=15), x=0, xanchor="left"),
    )
    fig.update_yaxes(title_text="Revenue (£)", secondary_y=False, tickformat=",.0f")
    fig.update_yaxes(title_text="Orders", secondary_y=True, showgrid=False)
    return fig


def chart_category_comparison(df: pd.DataFrame, prev: pd.DataFrame) -> go.Figure:
    """Visual 2 - comparison: each category this period against the one before."""
    cur = df.groupby("Category", observed=True)["Revenue"].sum()
    pre = prev.groupby("Category", observed=True)["Revenue"].sum() if not prev.empty else pd.Series(dtype=float)
    comp = pd.DataFrame({"This period": cur, "Previous period": pre}).fillna(0.0)
    comp = comp.sort_values("This period")
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=comp.index, x=comp["Previous period"], name="Previous period",
        orientation="h", marker_color=GREY, opacity=0.55,
        hovertemplate="£%{x:,.0f}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        y=comp.index, x=comp["This period"], name="This period",
        orientation="h", marker_color=BLUE,
        hovertemplate="£%{x:,.0f}<extra></extra>",
    ))
    fig.update_layout(
        barmode="group", template="plotly_white", height=430,
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="top", y=-0.16, x=0),
        title=dict(text="Revenue by category: this period vs previous", font=dict(size=15), x=0, xanchor="left"),
        xaxis_title="Revenue (£)", yaxis_title="",
    )
    return fig


def chart_markets(df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Visual 3 - comparison: biggest markets, with revenue share."""
    rev = df.groupby("Country", observed=True)["Revenue"].sum().sort_values(ascending=False)
    if len(rev) > top_n:
        rest = rev.iloc[top_n:].sum()
        rev = pd.concat([rev.head(top_n), pd.Series({f"All other markets ({len(rev) - top_n})": rest})])
    share = rev / rev.sum() * 100
    fig = go.Figure(go.Bar(
        x=rev.to_numpy(), y=rev.index, orientation="h",
        marker_color=[BLUE if i == 0 else "#93C5FD" for i in range(len(rev))],
        text=[f"{s:.1f}%" for s in share], textposition="outside",
        hovertemplate="£%{x:,.0f}<extra></extra>",
    ))
    fig.update_layout(
        template="plotly_white", height=420, margin=dict(l=10, r=10, t=40, b=10),
        title=dict(text="Revenue by market", font=dict(size=15), x=0, xanchor="left"),
        xaxis_title="Revenue (£)", yaxis=dict(autorange="reversed"),
        xaxis=dict(range=[0, float(rev.max()) * 1.22]),
    )
    return fig


def chart_price_vs_volume(df: pd.DataFrame, top_n: int = 60) -> go.Figure:
    """Visual 4 - relationship: price against demand, bubble size = revenue.

    Log-log axes: the fitted line's slope reads as a price elasticity of demand.
    """
    prod = (
        df.groupby(["StockCode", "Description", "Category"], observed=True)
        .agg(Revenue=("Revenue", "sum"), Units=("Quantity", "sum"))
        .reset_index()
    )
    prod = prod[prod["Units"] > 0].copy()
    prod["AvgPrice"] = prod["Revenue"] / prod["Units"]
    prod = prod[prod["AvgPrice"] > 0]
    top = prod.nlargest(min(top_n, len(prod)), "Revenue")
    fig = px.scatter(
        top, x="AvgPrice", y="Units", size="Revenue", color="Category",
        hover_name="Description", log_x=True, log_y=True, size_max=42,
        labels={"AvgPrice": "Average unit price (£, log)", "Units": "Units sold (log)"},
        color_discrete_sequence=px.colors.qualitative.Bold,
    )
    # Trend line fitted in log-log space: the slope is the price elasticity of demand.
    if len(top) > 2 and top["AvgPrice"].nunique() > 1 and top["Units"].nunique() > 1:
        lx = np.log10(top["AvgPrice"].to_numpy())
        ly = np.log10(top["Units"].to_numpy())
        slope, intercept = np.polyfit(lx, ly, 1)
        r = float(np.corrcoef(lx, ly)[0, 1])
        xs = np.linspace(lx.min(), lx.max(), 50)
        fig.add_trace(go.Scatter(
            x=10 ** xs, y=10 ** (intercept + slope * xs), mode="lines",
            name="Overall trend", line=dict(color="#111827", width=2, dash="dash"),
            hovertemplate="trend<extra></extra>",
        ))
        fig.add_annotation(
            x=0.99, y=0.02, xref="paper", yref="paper", xanchor="right", yanchor="bottom",
            showarrow=False, align="right",
            text=(f"Elasticity {slope:+.2f} (R² {r * r:.2f}): a 1% price rise is linked to "
                  f"{abs(slope):.2f}% {'fewer' if slope < 0 else 'more'} units sold"),
            font=dict(size=11, color="#334155"),
            bgcolor="rgba(255,255,255,0.75)",
        )
    fig.update_layout(
        template="plotly_white", height=480, margin=dict(l=10, r=10, t=40, b=100),
        title=dict(text=f"Price vs demand: top {len(top)} products by revenue", font=dict(size=15), x=0, xanchor="left"),
        legend=dict(orientation="h", yanchor="top", y=-0.32, x=0),
    )
    return fig


def chart_heatmap(df: pd.DataFrame) -> go.Figure:
    """Visual 5 - drill-down on time: when in the week does the money arrive?"""
    work = df.assign(Weekday=df["InvoiceDate"].dt.day_name(), Hour=df["InvoiceDate"].dt.hour)
    pivot = work.pivot_table(index="Weekday", columns="Hour", values="Revenue", aggfunc="sum").fillna(0.0)
    pivot = pivot.reindex([d for d in WEEKDAY_ORDER if d in pivot.index])
    fig = go.Figure(go.Heatmap(
        z=pivot.to_numpy(), x=pivot.columns, y=pivot.index,
        colorscale="Blues", hovertemplate="%{y} %{x}:00<br>£%{z:,.0f}<extra></extra>",
        colorbar=dict(title="£"),
    ))
    fig.update_layout(
        template="plotly_white", height=340, margin=dict(l=10, r=10, t=40, b=10),
        title=dict(text="Revenue by weekday and hour (UK local time)", font=dict(size=15), x=0, xanchor="left"),
        xaxis_title="Hour of day", yaxis_title="",
    )
    return fig


def chart_top_products(df: pd.DataFrame, category: str, top_n: int = 15) -> go.Figure:
    """Visual 6 - drill-down: the products that make the chosen category."""
    sub = df[df["Category"] == category]
    rev = sub.groupby("Description", observed=True)["Revenue"].sum().nlargest(top_n).sort_values()
    fig = go.Figure(go.Bar(
        x=rev.to_numpy(), y=rev.index, orientation="h", marker_color=GREEN,
        hovertemplate="£%{x:,.0f}<extra></extra>",
    ))
    fig.update_layout(
        template="plotly_white", height=max(320, 26 * len(rev)),
        margin=dict(l=10, r=10, t=40, b=10),
        title=dict(text=f"Top {len(rev)} products in {category}", font=dict(size=15), x=0, xanchor="left"),
        xaxis_title="Revenue (£)",
    )
    return fig


def product_scorecard(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """Top products with a revenue progress bar and a monthly sparkline array."""
    months = pd.period_range(df["InvoiceDate"].min(), df["InvoiceDate"].max(), freq="M")
    monthly = (
        df.assign(Month=df["InvoiceDate"].dt.to_period("M"))
        .groupby(["Description", "Month"], observed=True)["Revenue"].sum()
        .unstack(fill_value=0.0)
        .reindex(columns=months, fill_value=0.0)
    )
    totals = df.groupby(["Description", "Category"], observed=True).agg(
        Revenue=("Revenue", "sum"), Units=("Quantity", "sum"), Orders=("Invoice", "nunique"),
    ).reset_index()
    totals = totals.nlargest(top_n, "Revenue")
    spark = {desc: monthly.loc[desc].tolist() if desc in monthly.index else [0.0] * len(months)
             for desc in totals["Description"]}
    totals["Monthly trend"] = totals["Description"].map(spark)
    totals["Share"] = totals["Revenue"] / df["Revenue"].sum() * 100
    totals["Avg price"] = totals["Revenue"] / totals["Units"].replace(0, np.nan)
    return totals


# ---------------------------------------------------------------------------
# Empty state
# ---------------------------------------------------------------------------
def render_empty_state(start, end, countries, categories, customer_type) -> None:
    st.error("No transactions match these filters, so there is nothing to chart.")
    st.markdown(
        "**How to get data back**\n\n"
        f"- Widen the date range: it is currently **{pd.Timestamp(start):%d %b %Y} → {pd.Timestamp(end):%d %b %Y}**.\n"
        f"- Markets selected: **{len(countries) or 'all'}**"
        + (f" ({', '.join(countries[:6])}{'...' if len(countries) > 6 else ''})" if countries else "")
        + "\n"
        f"- Categories selected: **{len(categories) or 'all'}**\n"
        f"- Customer type: **{customer_type}**. Guest checkouts carry no customer ID, so the "
        "Registered and Guest views never overlap.\n"
        "- A minimum order value above the largest basket in the window also empties the view."
    )


# ---------------------------------------------------------------------------
# Streamlit app
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="Executive BI Dashboard | Online Retail II",
        page_icon="📊",
        layout="wide",
    )

    df = load_data()

    min_date = df["InvoiceDate"].min().date()
    max_date = df["InvoiceDate"].max().date()

    # ---------------- sidebar: the OLAP slicers ----------------
    st.sidebar.title("Filters")
    st.sidebar.caption("Every chart, KPI and download follows these slicers.")

    last_complete_month_end = (pd.Timestamp(max_date).to_period("M").to_timestamp() - pd.Timedelta(days=1)).date()
    default_start = pd.Timestamp("2011-01-01").date()
    date_range = st.sidebar.date_input(
        "Date range",
        value=(default_start, last_complete_month_end),
        min_value=min_date,
        max_value=max_date,
        help="Inclusive. The comparison period is the equally long window just before it.",
    )
    if isinstance(date_range, (tuple, list)):
        start = date_range[0]
        end = date_range[1] if len(date_range) > 1 else date_range[0]
    else:
        start = end = date_range
    if end < start:
        start, end = end, start

    all_countries = sorted(df["Country"].unique().tolist())
    countries = st.sidebar.multiselect(
        "Markets", options=all_countries, default=[],
        help="Leave empty for every market. United Kingdom is the home market.",
    )

    all_categories = sorted(df["Category"].unique().tolist())
    categories = st.sidebar.multiselect(
        "Product category", options=all_categories, default=[],
        help="Leave empty for every category.",
    )

    customer_type = st.sidebar.radio(
        "Customer type",
        ["All customers", "Registered only", "Guest only"],
        index=0,
        help="Registered = the order carries a customer ID (wholesale accounts). "
             "Guest = checkout without an account.",
    )

    max_basket = 20_000
    min_order_value = st.sidebar.slider(
        "Minimum order value (£)", 0, max_basket, 0, step=100,
        help="Keeps only invoices whose total is at least this much. 0 = keep everything.",
    )

    st.sidebar.divider()
    st.sidebar.caption(
        f"Dataset: {len(df):,} cleaned transactions\n\n"
        f"{min_date:%d %b %Y} to {max_date:%d %b %Y}"
    )
    st.sidebar.markdown(f"[Source: UCI Online Retail II]({DATA_SOURCE_URL})")

    # ---------------- filter ----------------
    filtered = filter_data(df, start, end, countries, categories, customer_type, min_order_value)
    prev_start, prev_end = previous_window(start, end)
    previous = filter_data(df, prev_start, prev_end, countries, categories, customer_type, min_order_value)

    st.title("Executive BI Dashboard: Online Retail II")
    st.caption(
        f"{pd.Timestamp(start):%d %b %Y} → {pd.Timestamp(end):%d %b %Y}  |  "
        f"compared with {prev_start:%d %b %Y} → {prev_end:%d %b %Y}  |  "
        f"{len(filtered):,} transactions in view"
    )

    if filtered.empty:
        render_empty_state(start, end, countries, categories, customer_type)
        st.stop()

    kpis = compute_kpis(filtered)
    prev_kpis = compute_kpis(previous)

    # ---------------- KPI cards ----------------
    def delta(key: str) -> str | None:
        change = pct_change(kpis[key], prev_kpis[key])
        return None if change is None else f"{change:+.1f}% vs previous"

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Revenue", fmt_gbp(kpis["revenue"]), delta("revenue"), delta_color="normal")
    c2.metric("Orders", fmt_int(kpis["orders"]), delta("orders"))
    c3.metric("Units sold", fmt_int(kpis["units"]), delta("units"))
    c4.metric("Avg order value", fmt_gbp(kpis["aov"]), delta("aov"))
    if kpis["customers"]:
        c5.metric("Active customers", fmt_int(kpis["customers"]), delta("customers"))
    else:
        c5.metric("Active customers", "n/a", help="Guest orders carry no customer ID.")
    st.caption(
        f"Deltas compare with the previous {((pd.Timestamp(end) - pd.Timestamp(start)).days + 1):,} days "
        f"({prev_start:%d %b} → {prev_end:%d %b %Y}). "
        f"{kpis['products']:,} products across {kpis['countries']} markets in view."
    )

    # ---------------- automated insights ----------------
    insights = build_insights(filtered, previous, kpis, prev_kpis)
    if insights:
        st.markdown("#### Automated insights")
        for note in insights[:4]:
            box = {"success": st.success, "warning": st.warning, "info": st.info}.get(note["level"], st.info)
            box(f"**{note['title']}**  \n{note['body']}")

    # ---------------- visuals ----------------
    tab_overview, tab_markets, tab_products = st.tabs(
        ["Trend & categories", "Markets & timing", "Products & drill-down"]
    )

    with tab_overview:
        st.plotly_chart(chart_trend(filtered, previous), width="stretch")
        st.caption(
            "Bars: revenue (left axis). Green line: orders (right axis). "
            "Dotted grey: revenue in the equally long previous period, month by month."
        )
        view_end = pd.Timestamp(end)
        if view_end < view_end + pd.offsets.MonthEnd(0):
            st.caption(
                f"Note: {view_end:%B %Y} is a partial month in this view, so the last bar is short. "
                f"The dataset ends {max_date:%d %b %Y}."
            )
        st.plotly_chart(chart_category_comparison(filtered, previous), width="stretch")
        st.caption("Each category in this period against the same length of time before it.")

    with tab_markets:
        hide_uk = st.checkbox(
            "Hide the United Kingdom to compare the export markets", value=False,
            help="The home market is about 84% of revenue, so the other markets are hard to read next to it.",
        )
        market_df = filtered[filtered["Country"] != "United Kingdom"] if hide_uk else filtered
        if market_df.empty:
            st.info("No markets left after that filter. Untick the box to bring the United Kingdom back.")
            market_df = filtered

        left, right = st.columns([3, 2])
        with left:
            st.plotly_chart(chart_markets(market_df), width="stretch")
        with right:
            market_table = (
                market_df.groupby("Country", observed=True)
                .agg(Revenue=("Revenue", "sum"), Orders=("Invoice", "nunique"))
                .sort_values("Revenue", ascending=False).head(10)
            )
            market_table["Share %"] = market_table["Revenue"] / market_df["Revenue"].sum() * 100
            st.markdown("**Top markets**")
            st.dataframe(
                market_table.style.format({"Revenue": "£{:,.0f}", "Orders": "{:,}", "Share %": "{:.1f}%"}),
                width="stretch",
            )
        st.plotly_chart(chart_heatmap(filtered), width="stretch")

    with tab_products:
        st.plotly_chart(chart_price_vs_volume(filtered), width="stretch")

        drill_category = st.selectbox(
            "Drill into a category", sorted(filtered["Category"].unique().tolist()), index=0,
        )
        st.plotly_chart(chart_top_products(filtered, drill_category), width="stretch")

        st.markdown("**Top products: revenue bar and monthly sparkline**")
        scorecard = product_scorecard(filtered, top_n=15)
        st.dataframe(
            scorecard[["Description", "Category", "Revenue", "Share", "Units", "Orders", "Avg price", "Monthly trend"]],
            width="stretch", hide_index=True,
            column_config={
                "Revenue": st.column_config.ProgressColumn(
                    "Revenue", format="£%,.0f",
                    min_value=0.0, max_value=float(scorecard["Revenue"].max()),
                ),
                "Share": st.column_config.NumberColumn("Share", format="%.1f%%"),
                "Units": st.column_config.NumberColumn("Units", format="%d"),
                "Orders": st.column_config.NumberColumn("Orders", format="%d"),
                "Avg price": st.column_config.NumberColumn("Avg price", format="£%.2f"),
                "Monthly trend": st.column_config.LineChartColumn("Monthly revenue"),
            },
        )

    # ---------------- download ----------------
    st.divider()
    st.markdown("#### Export")
    d1, d2 = st.columns(2)
    with d1:
        daily = (
            filtered.assign(Date=filtered["InvoiceDate"].dt.date)
            .groupby(["Date", "Country", "Category", "CustomerType"], observed=True)
            .agg(Revenue=("Revenue", "sum"), Units=("Quantity", "sum"), Orders=("Invoice", "nunique"))
            .reset_index()
        )
        st.download_button(
            "Download filtered summary (CSV)",
            daily.to_csv(index=False).encode("utf-8"),
            file_name=f"retail_summary_{pd.Timestamp(start):%Y%m%d}_{pd.Timestamp(end):%Y%m%d}.csv",
            mime="text/csv",
            help="Daily revenue by market, category and customer type for the current filters.",
        )
        st.caption(f"{len(daily):,} rows, aggregated by day x market x category x customer type.")
    with d2:
        if len(filtered) <= 150_000:
            st.download_button(
                "Download filtered transactions (CSV)",
                filtered.to_csv(index=False).encode("utf-8"),
                file_name=f"retail_transactions_{pd.Timestamp(start):%Y%m%d}_{pd.Timestamp(end):%Y%m%d}.csv",
                mime="text/csv",
                help="Every line item in the current filters.",
            )
            st.caption(f"{len(filtered):,} line items in the current view.")
        else:
            st.info(
                f"{len(filtered):,} line items is too many to download in one click. "
                "Narrow the date range or the filters to under 150,000 rows, or use the summary export."
            )

    # ---------------- data notes ----------------
    with st.expander("Data source, cleaning rules and method"):
        st.markdown(
            f"""
**Dataset.** Online Retail II, UCI Machine Learning Repository (dataset 502).
A UK-based, registered non-store online retailer selling all-occasion giftware,
mostly to wholesalers. [Dataset page]({DATA_SOURCE_URL}) · [DOI]({DATA_DOI})

**Rows.** {len(df):,} cleaned line items, {min_date:%d %b %Y} to {max_date:%d %b %Y}. Revenue is in GBP.

**Cleaning.** Cancellation invoices (prefix "C"), returns and write-offs (quantity <= 0),
zero or negative prices, rows without a product description, and non-merchandise lines
(postage, bank charges, Amazon fees, manual adjustments) are removed. `scripts/prepare_data.py`
rebuilds the CSV from the original workbook.

**Derived fields.** `Category` is assigned from keywords in the product description
(13 giftware categories). `CustomerType` splits orders that carry a customer ID
(registered/wholesale) from guest checkouts. Both are documented in the README.

**Comparison.** Every KPI delta compares the selected window with the equally long
window immediately before it, using the same filters.
            """
        )


# ---------------------------------------------------------------------------
# Self-test: no browser needed.  python app.py --selftest
# ---------------------------------------------------------------------------
def selftest() -> int:
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        checks.append((name, bool(condition), detail))

    df = read_data()
    check("dataset loads", len(df) > 1_000_000, f"{len(df):,} rows")
    check("no null revenue", df["Revenue"].notna().all())
    check("no negative quantity", (df["Quantity"] > 0).all())
    check("no zero prices", (df["UnitPrice"] > 0).all())
    check("revenue = quantity x price",
          np.allclose((df["Quantity"] * df["UnitPrice"]).round(2), df["Revenue"]))
    check("categories assigned", df["Category"].nunique() == 13, f"{df['Category'].nunique()} categories")

    # --- filters ---
    start, end = pd.Timestamp("2011-01-01"), pd.Timestamp("2011-03-31")
    uk_q1 = filter_data(df, start, end, ["United Kingdom"], [], "All customers")
    expected = df[(df["InvoiceDate"] >= start) & (df["InvoiceDate"] < pd.Timestamp("2011-04-01"))
                  & (df["Country"] == "United Kingdom")]
    check("date + market filter", len(uk_q1) == len(expected), f"{len(uk_q1):,} rows")

    only_christmas = filter_data(df, start, end, [], ["Christmas & Seasonal"], "All customers")
    check("category filter", set(only_christmas["Category"].unique()) == {"Christmas & Seasonal"})
    check("category filter row count",
          len(only_christmas) == len(df[(df["InvoiceDate"] >= start) & (df["InvoiceDate"] < pd.Timestamp("2011-04-01"))
                                        & (df["Category"] == "Christmas & Seasonal")]))

    guests = filter_data(df, start, end, [], [], "Guest only")
    check("customer type filter", set(guests["CustomerType"].unique()) == {"Guest"})
    check("guest rows have no customer id", guests["CustomerID"].isna().all())

    big_orders = filter_data(df, start, end, [], [], "All customers", min_order_value=1000)
    check("minimum order value filter", big_orders.groupby("Invoice")["Revenue"].sum().min() >= 1000)

    # --- empty state ---
    empty = filter_data(df, pd.Timestamp("2011-06-01"), pd.Timestamp("2011-06-02"), ["Japan"], [], "Registered only")
    check("empty filter returns empty frame", empty.empty)
    check("empty kpis are zero", compute_kpis(empty)["revenue"] == 0.0)

    # --- KPI arithmetic against an independent hand calculation ---
    k = compute_kpis(uk_q1)
    hand_revenue = float((uk_q1["Quantity"].astype("float64") * uk_q1["UnitPrice"]).sum())
    hand_orders = uk_q1["Invoice"].nunique()
    hand_units = int(uk_q1["Quantity"].sum())
    hand_aov = hand_revenue / hand_orders
    check("KPI revenue", abs(k["revenue"] - hand_revenue) < 1.0, f"£{k['revenue']:,.2f}")
    check("KPI orders", k["orders"] == hand_orders, f"{k['orders']:,}")
    check("KPI units", k["units"] == hand_units, f"{k['units']:,}")
    check("KPI average order value", abs(k["aov"] - hand_aov) < 0.01, f"£{k['aov']:,.2f}")
    check("AOV equals revenue / orders", abs(k["aov"] * k["orders"] - k["revenue"]) < 1.0)

    # --- delta arithmetic ---
    prev_start, prev_end = previous_window(start, end)
    check("previous window is same length",
          (prev_end - prev_start).days + 1 == (end - start).days + 1,
          f"{prev_start:%d %b %Y} -> {prev_end:%d %b %Y}")
    prev_df = filter_data(df, prev_start, prev_end, ["United Kingdom"], [], "All customers")
    pk = compute_kpis(prev_df)
    check("delta percent", abs(pct_change(k["revenue"], pk["revenue"])
                               - (k["revenue"] - pk["revenue"]) / pk["revenue"] * 100) < 1e-9)
    check("delta with no baseline is None", pct_change(100, 0) is None)

    # --- insights ---
    notes = build_insights(uk_q1, prev_df, k, pk)
    check("insights produced", len(notes) >= 3, f"{len(notes)} callouts")
    check("insight text non-empty", all(n["title"] and n["body"] for n in notes))
    check("no insights on empty data", build_insights(empty, empty, compute_kpis(empty), compute_kpis(empty)) == [])

    # --- charts build without error ---
    for name, fig in [
        ("trend", chart_trend(uk_q1, prev_df)),
        ("category comparison", chart_category_comparison(uk_q1, prev_df)),
        ("markets", chart_markets(uk_q1)),
        ("price vs volume", chart_price_vs_volume(uk_q1)),
        ("heatmap", chart_heatmap(uk_q1)),
        ("top products", chart_top_products(uk_q1, "Home Decor")),
    ]:
        check(f"chart builds: {name}", len(fig.data) >= 1, f"{len(fig.data)} traces")

    # --- scorecard & CSV export ---
    sc = product_scorecard(uk_q1, top_n=5)
    check("scorecard rows", len(sc) == 5)
    check("scorecard sparkline length matches months",
          all(len(s) == 3 for s in sc["Monthly trend"]), f"{len(sc['Monthly trend'].iloc[0])} months")
    check("scorecard is sorted by revenue", sc["Revenue"].is_monotonic_decreasing)

    csv = uk_q1.to_csv(index=False)
    check("filtered CSV has a header", csv.splitlines()[0].startswith("Invoice,StockCode,Description"))
    check("filtered CSV row count", len(csv.splitlines()) == len(uk_q1) + 1, f"{len(uk_q1):,} rows")

    daily = (
        uk_q1.assign(Date=uk_q1["InvoiceDate"].dt.date)
        .groupby(["Date", "Country", "Category", "CustomerType"], observed=True)
        .agg(Revenue=("Revenue", "sum"), Units=("Quantity", "sum"), Orders=("Invoice", "nunique"))
        .reset_index()
    )
    check("summary export keeps the same revenue total",
          abs(daily["Revenue"].sum() - k["revenue"]) < 1.0, f"£{daily['Revenue'].sum():,.2f}")

    failed = [c for c in checks if not c[1]]
    for name, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed")
    return 0 if not failed else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("--selftest", action="store_true", help="run the data and KPI checks, then exit")
    args, _ = parser.parse_known_args()
    if args.selftest:
        sys.exit(selftest())
    main()
