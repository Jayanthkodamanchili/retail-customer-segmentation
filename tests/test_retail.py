from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from analyze import repeat_last_week, segment, wape
from cleaning import clean, customer_summary, daily_revenue, start_spark

COLUMNS = ["InvoiceNo", "StockCode", "CustomerID", "Quantity", "UnitPrice", "InvoiceDate"]


def day(n):
    return datetime(2011, 3, n, 12)


@pytest.fixture(scope="module")
def spark():
    session = start_spark()
    yield session
    session.stop()


@pytest.fixture(scope="module")
def sales(spark):
    return clean(spark.createDataFrame([
        ("1", "10001", "A", 2, 5.0, day(1)),
        ("1", "10001", "A", 2, 5.0, day(1)),  # duplicate
        ("1", "POST", "A", 1, 9.0, day(1)),  # postage, not a product
        ("2", "10002B", "A", 1, 3.0, day(4)),
        ("3", "10003", "B", 500, 1.0, day(2)),  # cancelled in full by C4
        ("C4", "10003", "B", -500, 1.0, day(3)),
        ("5", "10003", "B", 500, 1.0, day(4)),  # bought again after the cancellation, so it stays
        ("6", "10001", None, 1, 5.0, day(4)),  # no customer recorded
        ("7", "10001", "A", 1, 0.0, day(4)),  # no price
    ], COLUMNS))


def test_clean(sales):
    assert sorted(row.InvoiceNo for row in sales.collect()) == ["1", "2", "5", "6"]


def test_daily_revenue_fills_missing_days(sales):
    assert daily_revenue(sales).tolist() == [10.0, 0.0, 0.0, 508.0]


def test_customer_summary(sales):
    table = customer_summary(sales).set_index("CustomerID")
    assert table.loc["A"].tolist() == [0, 2, 13.0]
    assert table.loc["B"].tolist() == [0, 1, 500.0]


def test_segment_shares_add_up():
    rng = np.random.default_rng(0)
    customers = pd.DataFrame({"CustomerID": range(300), "recency": rng.integers(0, 300, 300),
                              "frequency": rng.integers(1, 20, 300), "monetary": rng.uniform(5, 5000, 300)})
    quality, table = segment(customers)
    assert len(table) == max(quality, key=quality.get)
    assert table["customers"].sum() == 300
    assert table["share_of_revenue"].sum() == pytest.approx(1, abs=0.01)
    assert table["revenue"].is_monotonic_decreasing


def test_repeat_last_week():
    train = pd.Series(range(10))
    assert repeat_last_week(train, 9).tolist() == [3, 4, 5, 6, 7, 8, 9, 3, 4]


def test_wape():
    assert wape(np.array([10, 30]), np.array([12, 26])) == 0.15
