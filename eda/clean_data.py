"""Reusable data-cleaning pipeline for ecommerce_data.csv.

Applies the validated EDA fixes and saves a cleaned CSV ready for
feature engineering, segmentation, and CLV modeling:
  1. Drops exact duplicate rows (if any).
  2. Drops rows with missing CustomerID (cannot be mapped to a customer).
  3. Fills missing Country values with "Unknown" (none recoverable by CustomerID).
  4. Converts InvoiceDate to datetime.
  5. Converts negative Quantity values to positive (all have positive TotalAmount).
  6. Recovers UnitPrice == 0 rows from TotalAmount / Quantity while preserving
     original list UnitPrice on all other rows.
  7. Preserves discount signals (IsDiscounted, DiscountAmount, DiscountPct)
     instead of overwriting UnitPrice and wiping out discounts.

Usage:
    python eda/clean_data.py
    python eda/clean_data.py --input path/to/raw.csv --output path/to/clean.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

EDA_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = EDA_DIR / "ecommerce_data.csv"
DEFAULT_OUTPUT = EDA_DIR / "ecommerce_cleaned.csv"

# Max observed rounding drift from 2-decimal UnitPrice * Quantity vs TotalAmount
# is 0.03 (at Quantity 6-8), while real discounts start at > 10% (> 0.50).
DISCOUNT_TOLERANCE = 0.05


def clean_ecommerce_data(
    df: pd.DataFrame,
    *,
    discount_tolerance: float = DISCOUNT_TOLERANCE,
) -> pd.DataFrame:
    """Return a cleaned copy of the raw e-commerce transactions DataFrame."""
    clean = df.copy()

    # 1. Remove exact duplicate rows
    dup_count = int(clean.duplicated().sum())
    if dup_count:
        clean = clean.drop_duplicates()

    # 2. Drop rows missing CustomerID (unusable for customer-level RFM / CLV)
    missing_cid = int(clean["CustomerID"].isna().sum())
    clean = clean.dropna(subset=["CustomerID"]).copy()

    # 3. Fill missing Country with "Unknown" (0 recoverable via CustomerID lookup)
    missing_country = int(clean["Country"].isna().sum())
    clean["Country"] = clean["Country"].fillna("Unknown")

    # 4. Parse InvoiceDate as proper datetime
    clean["InvoiceDate"] = pd.to_datetime(clean["InvoiceDate"], errors="raise")

    # 5. Fix stray negative Quantity signs (TotalAmount is positive on all rows)
    neg_qty_count = int((clean["Quantity"] < 0).sum())
    clean["Quantity"] = clean["Quantity"].abs()

    # 6. Recover zero/negative UnitPrice rows without overwriting valid list prices
    bad_price_mask = clean["UnitPrice"] <= 0
    bad_price_count = int(bad_price_mask.sum())
    clean.loc[bad_price_mask, "UnitPrice"] = (
        clean.loc[bad_price_mask, "TotalAmount"]
        / clean.loc[bad_price_mask, "Quantity"]
    ).round(2)

    # 7. Preserve discount signal instead of overwriting UnitPrice
    expected_total = (clean["Quantity"] * clean["UnitPrice"]).round(2)
    price_diff = (expected_total - clean["TotalAmount"]).round(2)
    is_discounted = price_diff > discount_tolerance

    clean["IsDiscounted"] = is_discounted
    clean["DiscountAmount"] = np.where(is_discounted, price_diff, 0.0).round(2)
    clean["DiscountPct"] = np.where(
        is_discounted,
        (price_diff / expected_total) * 100,
        0.0,
    ).round(2)

    clean = clean.reset_index(drop=True)

    # Store summary metadata on DataFrame attrs for reporting
    disc_mask = clean["IsDiscounted"]
    clean.attrs["cleaning_summary"] = {
        "input_rows": len(df),
        "output_rows": len(clean),
        "duplicates_dropped": dup_count,
        "missing_customer_id_dropped": missing_cid,
        "missing_country_filled": missing_country,
        "negative_quantity_fixed": neg_qty_count,
        "zero_unit_price_recovered": bad_price_count,
        "discounted_rows_flagged": int(disc_mask.sum()),
        "discount_pct_min": float(clean.loc[disc_mask, "DiscountPct"].min())
        if disc_mask.any()
        else 0.0,
        "discount_pct_max": float(clean.loc[disc_mask, "DiscountPct"].max())
        if disc_mask.any()
        else 0.0,
    }

    _validate_cleaned_data(clean)
    return clean


def _validate_cleaned_data(df: pd.DataFrame) -> None:
    """Assert core data-quality invariants on the cleaned DataFrame."""
    nulls = df.isna().sum()
    if nulls.any():
        raise ValueError(f"Unexpected nulls remain:\n{nulls[nulls > 0]}")
    if (df["Quantity"] <= 0).any():
        raise ValueError("Non-positive Quantity values remain.")
    if (df["UnitPrice"] <= 0).any():
        raise ValueError("Non-positive UnitPrice values remain.")
    if (df["TotalAmount"] <= 0).any():
        raise ValueError("Non-positive TotalAmount values remain.")
    if (df["DiscountAmount"] < 0).any():
        raise ValueError("Negative DiscountAmount values found.")
    if not pd.api.types.is_datetime64_any_dtype(df["InvoiceDate"]):
        raise TypeError("InvoiceDate was not converted to datetime.")


def run_pipeline(
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
) -> pd.DataFrame:
    """Load raw CSV, clean it, save output CSV, and print a summary report."""
    raw = pd.read_csv(input_path)
    clean = clean_ecommerce_data(raw)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(output_path, index=False)

    s = clean.attrs["cleaning_summary"]
    print(f"Input:  {input_path} ({s['input_rows']:,} rows)")
    print(f"Output: {output_path} ({s['output_rows']:,} rows, {clean.shape[1]} cols)")
    print("-" * 55)
    print(f"Exact duplicates dropped:      {s['duplicates_dropped']:,}")
    print(f"Missing CustomerID dropped:    {s['missing_customer_id_dropped']:,}")
    print(f"Missing Country -> 'Unknown':  {s['missing_country_filled']:,}")
    print(f"Negative Quantity -> positive: {s['negative_quantity_fixed']:,}")
    print(f"Zero UnitPrice recovered:      {s['zero_unit_price_recovered']:,}")
    print(
        f"Discounted rows preserved:     {s['discounted_rows_flagged']:,} "
        f"({s['discount_pct_min']:.1f}% - {s['discount_pct_max']:.1f}% off)"
    )
    print("-" * 55)
    print(f"Unique customers: {clean['CustomerID'].nunique():,}")
    print(
        f"Date range:       {clean['InvoiceDate'].min().date()} "
        f"to {clean['InvoiceDate'].max().date()}"
    )
    print(f"Total revenue:    {clean['TotalAmount'].sum():,.2f}")
    return clean


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean ecommerce_data.csv and write a cleaned CSV."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to raw ecommerce_data.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path to write cleaned CSV",
    )
    args = parser.parse_args()
    run_pipeline(input_path=args.input, output_path=args.output)


if __name__ == "__main__":
    main()
