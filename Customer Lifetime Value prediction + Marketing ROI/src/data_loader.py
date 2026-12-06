"""
data_loader.py

WHY THIS MODULE EXISTS
-----------------------
CLV modeling starts from raw, per-transaction data -- not a pre-aggregated
customer table. This module owns parsing the raw file and validating it,
so every other module can trust it's working with clean transaction
records: one customer, one date, one dollar amount per row.

Concepts used here: data validation (Python Mastery Handbook, Chapter 14).

Data: CDNOW_master.txt -- 69,659 real transactions from CDNOW (an online
CD retailer), covering Jan 1997-June 1998. This is THE benchmark dataset
in customer lifetime value research (Fader, Hardie & Lee, 2005, "RFM and
CLV: Using Iso-Value Curves for Customer Base Analysis") and the dataset
the `lifetimes` package itself ships as its canonical example.
"""

from pathlib import Path
import pandas as pd


class DataValidationError(Exception):
    """Raised when the raw transaction data doesn't match expectations."""
    pass


def load_raw_transactions(path: str | Path) -> pd.DataFrame:
    """Parse the raw CDNOW_master.txt file into a clean transactions DataFrame.

    The raw file is whitespace-delimited and includes a header row:
    customer_id, date, number_of_cds, dollar_value.
    The loader assigns stable internal column names and parses YYYYMMDD dates.

    Returns:
        DataFrame with columns [customer_id, date, quantity, dollar_value],
        one row per transaction, sorted by customer then date.
    """
    path = Path(path)
    if not path.exists():
        raise DataValidationError(f"Transaction file not found: {path}")

    df = pd.read_csv(
        path, sep=r"\s+", header=0,
        names=["customer_id", "date", "quantity", "dollar_value"],
    )

    if df.empty:
        raise DataValidationError("Loaded transaction file is empty")

    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
    if df["date"].isnull().any():
        raise DataValidationError("Some transaction dates failed to parse")

    if (df["dollar_value"] < 0).any():
        raise DataValidationError("Found negative dollar_value -- data quality issue")

    df["customer_id"] = df["customer_id"].astype(str).str.strip()
    df = df.sort_values(["customer_id", "date"]).reset_index(drop=True)

    return df[["customer_id", "date", "quantity", "dollar_value"]]


if __name__ == "__main__":
    df = load_raw_transactions("data/raw/CDNOW_master.txt")
    print(f"Loaded {len(df):,} transactions, {df['customer_id'].nunique():,} unique customers")
    print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"Total revenue: ${df['dollar_value'].sum():,.2f}")
    print(f"Average order value: ${df['dollar_value'].mean():.2f}")
