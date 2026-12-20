"""
Expense Data Cleaning & Exploratory Analysis
Week 1 Mini-Lab - Data Preprocessing

Pipeline:
    data/expenses.csv  ->  clean  ->  output/clean.csv
                                  ->  output/category_totals.csv
                                  ->  output/category_totals.png

Run:
    python expense_analysis.py
    python expense_analysis.py --input data/expenses.csv --output output
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")  # render to file, no display window needed
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["date", "category", "description", "amount", "payment_method"]


# --------------------------------------------------------------------------- #
# 1. Load
# --------------------------------------------------------------------------- #
def load_data(path):
    """Read the raw CSV. Everything is read as text so that cleaning decides
    how bad values (e.g. 'abc' in amount) are handled, not the CSV parser."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Input file not found: {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=True)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")
    return df


# --------------------------------------------------------------------------- #
# 2. Inspect
# --------------------------------------------------------------------------- #
def data_quality_report(df):
    """Return a dict describing problems in the raw data."""
    amounts = pd.to_numeric(df["amount"], errors="coerce")
    return {
        "rows": len(df),
        "missing_per_column": df.isna().sum().to_dict(),
        "exact_duplicates": int(df.duplicated().sum()),
        "non_numeric_amounts": int((amounts.isna() & df["amount"].notna()).sum()),
        "negative_amounts": int((amounts < 0).sum()),
    }


# --------------------------------------------------------------------------- #
# 3. Clean
# --------------------------------------------------------------------------- #
def clean_data(df):
    """Clean the raw expense data.

    Steps (order matters):
      1. Trim whitespace in all text columns; treat empty strings as missing.
      2. Standardise category case ('food', ' FOOD ' -> 'Food').
      3. Parse dates; drop rows whose date is missing or invalid
         (an expense that cannot be placed in time cannot be verified).
      4. Convert amount to a number. Non-numeric text and negative values are
         treated as invalid (set to NaN).
      5. Remove duplicate rows (done AFTER standardising, so 'food' and 'Food'
         versions of the same entry are recognised as duplicates).
      6. Fill missing category with 'Uncategorized' and missing payment method
         with 'Unknown'.
      7. Impute missing/invalid amounts with the median of the same category
         (NumPy median); if the whole category has no valid amount, use the
         overall median. If nothing is valid at all, the row is dropped.
    """
    df = df.copy()
    if df.empty:
        return pd.DataFrame(columns=REQUIRED_COLUMNS + ["amount_imputed"])

    # 1. whitespace + empty strings
    for col in REQUIRED_COLUMNS:
        df[col] = df[col].astype("string").str.strip()
        df[col] = df[col].replace("", pd.NA)

    # 2. category case
    df["category"] = df["category"].str.title()

    # 3. dates
    df["date"] = pd.to_datetime(df["date"], errors="coerce", format="%Y-%m-%d")
    df = df[df["date"].notna()]

    # 4. amounts
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").astype("float64")
    df.loc[df["amount"] < 0, "amount"] = np.nan

    # 5. duplicates
    df = df.drop_duplicates()

    # 6. categorical gaps
    df["category"] = df["category"].fillna("Uncategorized")
    df["payment_method"] = df["payment_method"].fillna("Unknown")

    # 7. impute amounts
    df["amount_imputed"] = df["amount"].isna()
    valid = df["amount"].to_numpy()
    valid = valid[~np.isnan(valid)]
    overall_median = float(np.median(valid)) if valid.size else np.nan

    def fill_group(series):
        vals = series.to_numpy()
        good = vals[~np.isnan(vals)]
        fill = float(np.median(good)) if good.size else overall_median
        return series.fillna(fill)

    df["amount"] = df.groupby("category", group_keys=False)["amount"].transform(fill_group)
    df = df[df["amount"].notna()]
    df["amount"] = df["amount"].round(2)

    df = df.sort_values("date").reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- #
# 4. Analyse
# --------------------------------------------------------------------------- #
def category_totals(df):
    """Total, count and mean spend per category, largest total first."""
    if df.empty:
        return pd.DataFrame(columns=["category", "total", "count", "mean"])
    out = (
        df.groupby("category")["amount"]
        .agg(total="sum", count="count", mean="mean")
        .round(2)
        .sort_values("total", ascending=False)
        .reset_index()
    )
    return out


def summary_stats(df):
    """Overall descriptive statistics computed with NumPy."""
    a = df["amount"].to_numpy(dtype=float)
    if a.size == 0:
        return {"count": 0, "total": 0.0, "mean": 0.0, "median": 0.0,
                "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "count": int(a.size),
        "total": round(float(np.sum(a)), 2),
        "mean": round(float(np.mean(a)), 2),
        "median": round(float(np.median(a)), 2),
        "std": round(float(np.std(a, ddof=1)) if a.size > 1 else 0.0, 2),
        "min": round(float(np.min(a)), 2),
        "max": round(float(np.max(a)), 2),
    }


# --------------------------------------------------------------------------- #
# 5. Visualise
# --------------------------------------------------------------------------- #
def plot_category_totals(totals, path):
    """Horizontal bar chart of category totals, largest at the top."""
    fig, ax = plt.subplots(figsize=(9, 5), dpi=120)
    if totals.empty:
        ax.text(0.5, 0.5, "No data to plot", ha="center", va="center",
                transform=ax.transAxes, color="#666666")
        ax.set_axis_off()
    else:
        data = totals.sort_values("total")  # ascending -> largest bar on top
        bars = ax.barh(data["category"], data["total"], color="#257de0", height=0.6)
        xmax = float(data["total"].max())
        for bar, value in zip(bars, data["total"]):
            ax.text(bar.get_width() + xmax * 0.01, bar.get_y() + bar.get_height() / 2,
                    f"₹{value:,.0f}", va="center", fontsize=9, color="#191919")
        ax.set_xlim(0, xmax * 1.15)
        ax.set_xlabel("Total spent (₹)", color="#666666")
        ax.set_ylabel("Category", color="#666666")
        ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
        ax.xaxis.grid(True, color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
        ax.tick_params(colors="#666666", length=0)
    ax.set_title("Total Expenses by Category (January 2026)", loc="left",
                 fontsize=12, color="#191919", pad=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def run(input_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    raw = load_data(input_path)
    report = data_quality_report(raw)
    clean = clean_data(raw)
    totals = category_totals(clean)
    stats = summary_stats(clean)

    clean_path = os.path.join(output_dir, "clean.csv")
    clean.to_csv(clean_path, index=False, date_format="%Y-%m-%d")
    totals.to_csv(os.path.join(output_dir, "category_totals.csv"), index=False)
    chart_path = plot_category_totals(totals, os.path.join(output_dir, "category_totals.png"))

    print("=" * 60)
    print("RAW DATA QUALITY REPORT")
    print("=" * 60)
    print(f"Rows in raw file        : {report['rows']}")
    print(f"Exact duplicate rows    : {report['exact_duplicates']}")
    print(f"Non-numeric amounts     : {report['non_numeric_amounts']}")
    print(f"Negative amounts        : {report['negative_amounts']}")
    print("Missing values per column:")
    for col, n in report["missing_per_column"].items():
        print(f"  {col:<16}: {n}")

    print("\n" + "=" * 60)
    print("CLEANING RESULT")
    print("=" * 60)
    print(f"Rows after cleaning     : {len(clean)}  (removed {report['rows'] - len(clean)})")
    print(f"Amounts imputed         : {int(clean['amount_imputed'].sum()) if len(clean) else 0}")

    print("\n" + "=" * 60)
    print("CATEGORY-WISE TOTALS")
    print("=" * 60)
    print(totals.to_string(index=False))

    print("\n" + "=" * 60)
    print("OVERALL STATISTICS (NumPy)")
    print("=" * 60)
    for k, v in stats.items():
        print(f"  {k:<7}: {v}")

    print(f"\nSaved: {clean_path}")
    print(f"Saved: {os.path.join(output_dir, 'category_totals.csv')}")
    print(f"Saved: {chart_path}")
    return clean, totals, stats


def main():
    parser = argparse.ArgumentParser(description="Clean and analyse expense data.")
    parser.add_argument("--input", default=os.path.join("data", "expenses.csv"))
    parser.add_argument("--output", default="output")
    args = parser.parse_args()
    run(args.input, args.output)


if __name__ == "__main__":
    main()
