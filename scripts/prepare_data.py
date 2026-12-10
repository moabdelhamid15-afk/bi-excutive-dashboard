"""
prepare_data.py - build data/online_retail_clean.csv from the raw UCI file.

Source dataset
--------------
Online Retail II (UCI Machine Learning Repository, dataset 502)
https://archive.ics.uci.edu/dataset/502/online+retail+ii
Chen, D. (2012). Online Retail II. UCI Machine Learning Repository.
DOI: 10.24432/C5CG6D

The raw file is online_retail_II.xlsx (43.5 MB, two sheets). It is NOT committed
to the repo; only the cleaned CSV is. To rebuild the CSV:

    pip install pandas openpyxl
    python scripts/prepare_data.py --raw /path/to/online_retail_II.xlsx

Cleaning rules (all documented in README.md):
  * keep both sheets: "Year 2009-2010" and "Year 2010-2011"
  * drop cancellation invoices (Invoice starting with "C") and Quantity <= 0
  * drop rows with Price <= 0 (free items, manual write-offs)
  * drop rows with a missing Description
  * drop non-product lines (postage, bank charges, Amazon fees, manual
    adjustments, samples, discounts) - they are not merchandise
  * add Revenue = Quantity * Price
  * add Category (derived from the product description, see rules below)
  * add CustomerType: Registered (has a Customer ID) / Guest (no ID)
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

# Non-merchandise stock codes: postage, fees, adjustments, samples, discounts.
NON_PRODUCT_CODES = {
    "POST", "DOT", "D", "M", "BANK CHARGES", "S", "AMAZONFEE", "PAD",
    "CRUK", "B", "GIFT", "C2", "C3", "SP1002", "DCGSSGIRL", "DCGSSBOY",
    "DCGS0003", "DCGS0004", "DCGS0005", "DCGS0006", "DCGS0007", "DCGS0008",
    "DCGS0010", "DCGS0011", "DCGS0012", "DCGS0013", "DCGS0014", "DCGS0015",
    "DCGS0016", "DCGS0017", "DCGS0018", "DCGS0019", "DCGS0020", "DCGS0021",
    "DCGS0022", "DCGS0023", "DCGS0024", "DCGS0025", "DCGS0026", "DCGS0027",
    "DCGS0028", "DCGS0029", "DCGS0030", "DCGS0031", "DCGS0032", "DCGS0033",
    "DCGS0034", "DCGS0035", "DCGS0036", "DCGS0037", "DCGS0038", "DCGS0039",
    "DCGS0040", "DCGS0041", "DCGS0042", "DCGS0043", "DCGS0044", "DCGS0045",
    "DCGS0046", "DCGS0047", "DCGS0048", "DCGS0049", "DCGS0050", "DCGS0051",
    "DCGS0052", "DCGS0053", "DCGS0054", "DCGS0055", "DCGS0056", "DCGS0057",
    "DCGS0058", "DCGS0059", "DCGS0060", "DCGS0061", "DCGS0062", "DCGS0063",
    "DCGS0064", "DCGS0065", "DCGS0066", "DCGS0067", "DCGS0068", "DCGS0069",
    "DCGS0070", "DCGS0071", "DCGS0072", "DCGS0073", "DCGS0074", "DCGS0075",
    "DCGS0076", "DCGS0077", "DCGS0078", "DCGS0079", "DCGS0080", "DCGS0081",
    "DCGS0082", "DCGS0083", "DCGS0084", "DCGS0085", "DCGS0086", "DCGS0087",
    "DCGS0088", "DCGS0089", "DCGS0090", "DCGS0091", "DCGS0092", "DCGS0093",
    "DCGS0094", "DCGS0095", "DCGS0096", "DCGS0097", "DCGS0098", "DCGS0099",
    "DCGS0100",
}

# Category rules: first match wins, so order matters (seasonal before the rest).
CATEGORY_RULES: list[tuple[str, str]] = [
    ("Christmas & Seasonal",
     r"christmas|xmas|advent|santa|snowman|snowflake|reindeer|holly|mistletoe|"
     r"stocking|nativity|festive|halloween|easter|valentine|hannukah|hanukkah"),
    ("Bags & Gift Wrap",
     r"\bbag\b|\bbags\b|jumbo|shopper|tote|gift ?wrap|wrapping|ribbon|\bbow\b|"
     r"tissue|packaging|carrier|drawstring|backpack|\bbox\b|\bboxes\b"),
    ("Kitchen & Dining",
     r"cake ?stand|teapot|\bmug\b|\bcup\b|bowl|plate|\bjug\b|jar|bottle|"
     r"cutlery|spoon|fork|knife|tray|coaster|napkin|table|kitchen|teaspoon|"
     r"cakestand|cake ?tier|serving|baking|apron|hot water bottle|egg ?cup"),
    ("Home Decor",
     r"holder|hanger|frame|ornament|mirror|clock|cushion|heart|wicker|"
     r"decoupage|sign|plaque|hook|shelf|vase|figurine|door ?stop|"
     r"chalkboard|memoboard|board|bunting|garland|drawer|storage|trinket"),
    ("Lighting & Candles",
     r"t-?light|tealight|candle|lantern|night ?light|\blamp\b|\blight\b|"
     r"lights\b|led\b|bulb|chandelier|nightlight"),
    ("Stationery & Craft",
     r"\bcard\b|cards\b|paper|notebook|journal|\bpen\b|pencil|sticker|"
     r"tape|stamp|envelope|note|book|stencil|craft|sewing|knitting|"
     r"paint|crayon|ruler|folder|diary|calendar|postcard"),
    ("Textiles & Soft Furnishing",
     r"towel|blanket|pillow|fabric|quilt|duvet|napkin|tablecloth|"
     r"curtain|tea ?towel|flannel|bath ?mat|rug|throw|linen|bedding"),
    ("Jewellery & Accessories",
     r"necklace|bracelet|earring|\bring\b|brooch|hair ?clip|hair|scarf|"
     r"purse|wallet|keyring|key ?fob|sunglass|jewellery|jewelry|bead|"
     r"umbrella|parasol|glove|hat\b|comb|mirror compact"),
    ("Toys & Games",
     r"\btoy\b|toys|game|doll|playhouse|jigsaw|puzzle|skipping|"
     r"bubble|balloon|kid|child|baby|teddy|bear|rabbit|wooden toy"),
    ("Garden & Outdoor",
     r"garden|plant|flower|bird|outdoor|seed|watering|herb|pot\b|"
     r"grow|butterfly|dragonfly|bee\b|hedgehog|gnome"),
    ("Party & Celebration",
     r"party|banner|cake|candle ?set|invitation|confetti|pi(n|ñ)ata|"
     r"celebration|birthday|wedding"),
    ("Glassware & Ceramics",
     r"glass|ceramic|porcelain|stoneware|earthenware|milk ?jug|"
     r"decanter|tumbler|wine ?glass"),
]

COMPILED_RULES = [(name, re.compile(pat, re.IGNORECASE)) for name, pat in CATEGORY_RULES]


def categorise(description: str) -> str:
    """Map a product description to one business category."""
    text = description.upper()
    for name, pattern in COMPILED_RULES:
        if pattern.search(text):
            return name
    return "Other Giftware"


def load_raw(path: Path) -> pd.DataFrame:
    book = pd.ExcelFile(path)
    frames = []
    for sheet in book.sheet_names:
        part = book.parse(sheet)
        part["SourceSheet"] = sheet
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={"Customer ID": "CustomerID", "Price": "UnitPrice"})
    df["Invoice"] = df["Invoice"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
    df["Description"] = df["Description"].astype("string").str.upper().str.strip()
    df["Country"] = df["Country"].astype(str).str.strip()

    before = len(df)
    df = df[~df["Invoice"].str.upper().str.startswith("C")]          # cancellations
    df = df[df["Quantity"] > 0]                                       # returns / write-offs
    df = df[df["UnitPrice"] > 0]                                      # free items
    df = df[df["Description"].notna() & (df["Description"] != "")]    # missing names
    df = df[~df["StockCode"].isin(NON_PRODUCT_CODES)]                 # postage & fees
    df = df[~df["StockCode"].str.startswith("BANK")]

    df["Revenue"] = (df["Quantity"] * df["UnitPrice"]).round(2)
    df["Category"] = df["Description"].map(categorise)
    df["CustomerID"] = df["CustomerID"].astype("Int64")
    df["CustomerType"] = df["CustomerID"].notna().map({True: "Registered", False: "Guest"})
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    out = df[[
        "Invoice", "StockCode", "Description", "Quantity", "InvoiceDate",
        "UnitPrice", "Revenue", "CustomerID", "Country", "Category", "CustomerType",
    ]].sort_values(["InvoiceDate", "Invoice"]).reset_index(drop=True)

    print(f"raw rows {before:,} -> clean rows {len(out):,} "
          f"({len(out) / before:.1%} kept)")
    print("date range:", out["InvoiceDate"].min(), "->", out["InvoiceDate"].max())
    print("categories:\n", out["Category"].value_counts().to_string())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="path to online_retail_II.xlsx")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data" / "online_retail_clean.csv.gz"))
    args = ap.parse_args()

    raw = load_raw(Path(args.raw))
    clean_df = clean(raw)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(out_path, index=False, date_format="%Y-%m-%d %H:%M")
    size_mb = out_path.stat().st_size / 1024 / 1024
    print(f"wrote {out_path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
