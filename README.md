# Executive BI Dashboard — Online Retail II

An interactive executive dashboard for a real UK online retailer, built with **Streamlit** and **Plotly** for BIDM Section 5, Assignment 3.

**Live report (GitHub Pages):** https://moabdelhamid15-afk.github.io/bi-excutive-dashboard/  
**Repository:** https://github.com/moabdelhamid15-afk/bi-excutive-dashboard  
**Interactive app:** Streamlit Community Cloud deploy from branch `main`, main file `app.py`.

![Executive overview](screenshots/01_overview.png)

---

## What it does

- **Four sidebar filters** — date range, market, product category, customer type, plus a minimum-order-value slider. Every KPI, chart and download follows them.
- **Five KPI cards** with period-over-period deltas: revenue, orders, units sold, average order value, active customers. Each delta compares the selected window with the equally long window immediately before it, using the same filters.
- **Six interactive Plotly visuals**: a dual-axis revenue and order-volume trend, a category comparison against the previous period, a market ranking, a price-versus-demand bubble chart with a fitted elasticity line, a weekday-by-hour revenue heatmap, and a category drill-down into the top products.
- **Automated insight callouts** that read the filtered data and state what changed: fastest-growing and declining categories, product concentration, market dependence, the peak month, and average-order-value movement.
- **CSV export** of the filtered data, aggregated by day × market × category × customer type, plus a raw line-item export when the view is under 150,000 rows.
- **Empty-state handling**: if a filter combination returns nothing, the app explains which filter emptied the view and how to get data back, instead of drawing an empty chart.

| | |
|---|---|
| ![Trend](screenshots/02_trend_categories.png) | ![Markets](screenshots/03_markets_timing.png) |
| Trend and category comparison | Market ranking and time-of-week pattern |
| ![Products](screenshots/04_products_drilldown.png) | ![Export markets](screenshots/chart_markets_export.png) |
| Price vs demand and product drill-down | The same markets with the UK hidden |

---

## Dataset

**Online Retail II** — UCI Machine Learning Repository, dataset 502.

- Dataset page: <https://archive.ics.uci.edu/dataset/502/online+retail+ii>
- DOI: <https://doi.org/10.24432/C5CG6D>
- Citation: Chen, D. (2012). *Online Retail II*. UCI Machine Learning Repository.

All transactions of a UK-based, registered, non-store online retailer that sells all-occasion giftware, mostly to wholesalers, between 1 December 2009 and 9 December 2011. The raw workbook holds 1,067,371 line items across two sheets.

**What ships in this repo:** `data/online_retail_clean.csv.gz` — **1,037,022 cleaned line items**, 43 countries, GBP prices. It is gzipped because the plain CSV is 113 MB, above GitHub's comfortable limit. `pandas.read_csv` reads it directly, so no unzip step is needed.

**Cleaning rules** (`scripts/prepare_data.py` rebuilds the file from the raw workbook):

| Rule | Why |
|---|---|
| Drop invoices starting with `C`, and rows with quantity ≤ 0 | Cancellations and returns, not sales |
| Drop rows with price ≤ 0 | Free items and manual write-offs |
| Drop rows without a product description | Cannot be categorised or drilled into |
| Drop non-merchandise stock codes (postage, bank charges, Amazon fees, manual adjustments) | They are fees, not products |
| Add `Revenue = Quantity × UnitPrice` | The measure every chart uses |

**Derived fields** (documented, not invented data):

- `Category` — one of 13 giftware categories, assigned from keywords in the product description (e.g. "T-LIGHT HOLDER" → Lighting & Candles). 86% of line items match a named category; the rest are "Other Giftware".
- `CustomerType` — `Registered` when the order carries a customer ID (wholesale accounts), `Guest` when it does not.

**Known characteristics of the data:** the United Kingdom is about 84% of revenue; there is no trading on Saturdays; and a handful of very large wholesale orders (for example one 80,960-unit order for `PAPER CRAFT , LITTLE BIRDIE`) dominate single-product rankings. The dashboard shows these as they are.

---

## Run it locally

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Open <http://localhost:8501>.

Check the numbers without a browser:

```bash
python app.py --selftest
```

It verifies the dataset, every filter, the empty-state path, the KPI arithmetic against an independent hand calculation, the delta maths, the insight engine, all six charts, the scorecard and the CSV export. 37 checks, all expected to pass.

---

## Project structure

```
.
├── app.py                      # the whole dashboard (data, filters, KPIs, charts, insights)
├── data/
│   └── online_retail_clean.csv.gz
├── scripts/
│   └── prepare_data.py         # rebuilds the CSV from the raw UCI workbook
├── screenshots/
├── .streamlit/
│   └── config.toml             # custom theme
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Deploy it

### Option A — Streamlit Community Cloud (the main route)

1. Create an empty repository on GitHub called `bi-executive-dashboard` (public).
2. In the project folder:

   ```bash
   git init
   git add .
   git commit -m "feat: executive BI dashboard on the UCI Online Retail II dataset"
   git branch -M main
   git remote add origin https://github.com/<your-username>/bi-executive-dashboard.git
   git push -u origin main
   ```

3. Go to <https://share.streamlit.io>, sign in with GitHub, click **Create app**.
4. Repository `<your-username>/bi-executive-dashboard`, branch `main`, main file `app.py`, then **Deploy**.
5. Copy the live URL into the top of this README and commit again. Every later `git push` redeploys automatically.

### Option B — GitHub Pages (static Plotly report)

1. Build a standalone HTML page with the same charts:

   ```bash
   python scripts/make_static_report.py
   ```

   This writes `index.html` with every chart embedded from the Plotly CDN.
2. Commit and push `index.html` to the repository.
3. Repo **Settings → Pages → Source: Deploy from a branch → Branch: `main` / root → Save**.
4. The report appears at `https://<your-username>.github.io/bi-executive-dashboard/` after a minute.

Pages hosts a static file, so only the Streamlit version is interactive with filters. Option A is the one that meets "interactive dashboard" in full.

### Conventional Commits used in this project

```
feat: load the cleaned Online Retail II dataset through a cached relative path
feat: add sidebar filters for date, market, category, customer type and order value
feat: add five KPI cards with period-over-period deltas
feat: add revenue and order-volume trend chart
feat: add category comparison and market ranking charts
feat: add price-versus-demand bubble chart with fitted elasticity line
feat: add weekday-by-hour revenue heatmap and product drill-down
feat: add automated insight callouts
feat: add filtered CSV export
feat: handle empty filter results with a recovery message
style: apply custom Streamlit theme
docs: document dataset, cleaning rules and deployment
chore: add requirements, gitignore and data preparation script
```

---

## Three actionable business recommendations

1. **Protect the Christmas window, and fix what slips after it.** Revenue climbs through September to a November peak, then drops sharply in December. Build stock and staff plans around September–November, and use the January dip to run clearance on seasonal lines instead of discounting full-price giftware.

2. **Grow the export markets, they are barely touched.** The United Kingdom is 84% of revenue while the other 36 markets share £1.41M. Netherlands, EIRE and Germany already buy without local marketing; a small targeted push (localised packaging, EU shipping thresholds) on the top three export markets is the cheapest revenue available.

3. **Raise basket size in the biggest categories rather than chasing new products.** Home Decor and Bags & Gift Wrap are the two largest categories, and average order value moves with how many lines an order carries. Bundling the top gift-wrap and lighting accessories into the best-selling decor lines lifts revenue per existing customer without new stock.

---

## Method notes and limitations

- **Comparison window.** Deltas use the equally long window immediately before the selection, not the same dates last year, so any date range can be compared. The label under the KPI cards always states the exact window used.
- **Month alignment.** The dotted "previous period" line in the trend chart is aligned month by month with the current period, so a partial month at either end is short.
- **Categories are keyword-derived.** They group products usefully but are not the retailer's own taxonomy.
- **No cost data.** The dataset has revenue only, so the dashboard reports revenue, units and order value, not margin or profit.
- **Currency.** All figures are GBP as recorded; there is no FX conversion.
- **Data ends 9 December 2011.** The default view stops at 30 November 2011 so the last month is complete.
