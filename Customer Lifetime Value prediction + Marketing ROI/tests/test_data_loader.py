"""
test_data_loader.py

Data validation tests -- confirm the raw transaction file parses into the
shape/quality every downstream module assumes.
"""

import pytest

from src.data_loader import load_raw_transactions, DataValidationError


def test_load_raw_transactions_succeeds():
    df = load_raw_transactions("data/raw/CDNOW_master.txt")
    assert len(df) > 0


def test_expected_columns_present():
    df = load_raw_transactions("data/raw/CDNOW_master.txt")
    assert set(df.columns) == {"customer_id", "date", "quantity", "dollar_value"}


def test_dates_are_parsed_as_datetime():
    df = load_raw_transactions("data/raw/CDNOW_master.txt")
    assert str(df["date"].dtype).startswith("datetime64")


def test_no_negative_dollar_values():
    df = load_raw_transactions("data/raw/CDNOW_master.txt")
    assert (df["dollar_value"] >= 0).all()


def test_raises_on_missing_file():
    with pytest.raises(DataValidationError):
        load_raw_transactions("data/raw/does_not_exist.txt")


def test_raises_on_negative_dollar_value(tmp_path):
    bad_file = tmp_path / "bad.txt"
    bad_file.write_text("customer_id date number_of_cds dollar_value\n00001 19970101 1 -5.00\n")
    with pytest.raises(DataValidationError):
        load_raw_transactions(bad_file)


def test_transactions_sorted_by_customer_then_date():
    df = load_raw_transactions("data/raw/CDNOW_master.txt")
    grouped = df.groupby("customer_id")["date"]
    for _, dates in grouped:
        assert dates.is_monotonic_increasing


def test_known_customer_count():
    """This dataset's customer count is a well-known, published fact in
    the CLV literature (23,570 customers) -- if this ever changes, either
    the source file changed or the parsing logic broke."""
    df = load_raw_transactions("data/raw/CDNOW_master.txt")
    assert df["customer_id"].nunique() == 23_570
