"""Segment customers and forecast daily sales.

Usage: python analyze.py
Reads "data/Online Retail.xlsx". Writes results.json and images/*.png.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from cleaning import clean, customer_summary, daily_revenue, read_sales, start_spark

HERE = Path(__file__).parent
HORIZON, WINDOWS = 28, 4  # test on four 28-day windows
BLUE, INK, MUTED, GRID = "#257de0", "#0b0b0b", "#898781", "#e1e0d9"


def segment(customers):
    """Group customers with k-means, choosing the number of groups by silhouette score."""
    X = StandardScaler().fit_transform(np.log1p(customers[["recency", "frequency", "monetary"]]))
    labels = {k: KMeans(k, n_init=10, random_state=42).fit_predict(X) for k in range(3, 7)}
    quality = {k: round(float(silhouette_score(X, v)), 3) for k, v in labels.items()}
    best = max(quality, key=quality.get)
    table = customers.assign(segment=labels[best]).groupby("segment").agg(
        customers=("CustomerID", "size"), median_days_since_order=("recency", "median"),
        median_orders=("frequency", "median"), revenue=("monetary", "sum"))
    table["share_of_customers"] = (table["customers"] / table["customers"].sum()).round(3)
    table["share_of_revenue"] = (table["revenue"] / table["revenue"].sum()).round(3)
    table["revenue"] = table["revenue"].round()
    return quality, table.sort_values("revenue", ascending=False).reset_index(drop=True)


def repeat_last_week(train, days):
    """Baseline: assume every coming week looks like the last one."""
    return np.resize(train.iloc[-7:].to_numpy(), days)


def prophet_forecast(train, days):
    model = Prophet(weekly_seasonality=True, yearly_seasonality=False, daily_seasonality=False)
    model.fit(pd.DataFrame({"ds": train.index, "y": train.to_numpy()}))
    future = pd.DataFrame({"ds": pd.date_range(train.index[-1] + pd.Timedelta(days=1), periods=days)})
    return model.predict(future)["yhat"].clip(lower=0).to_numpy()


def backtest(series):
    """Forecast each window using only the days before it."""
    parts = []
    for window in range(WINDOWS, 0, -1):
        start = len(series) - window * HORIZON
        train, actual = series.iloc[:start], series.iloc[start:start + HORIZON]
        parts.append(pd.DataFrame({"actual": actual, "prophet": prophet_forecast(train, HORIZON),
                                   "repeat_last_week": repeat_last_week(train, HORIZON)}))
    return pd.concat(parts)


def wape(actual, forecast):
    """Total absolute error as a share of total sales."""
    return round(float(np.abs(actual - forecast).sum() / actual.sum()), 3)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, length=0)
    ax.set_axisbelow(True)


def plot_segments(table, path):
    names = [f"Segment {i + 1}\n{r.median_orders:.0f} order{'s' * (r.median_orders != 1)}, last one\n"
             f"{r.median_days_since_order:.0f} days ago" for i, r in enumerate(table.itertuples())]
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for offset, column, color, label in ((-0.19, "share_of_customers", "#b9b8b0", "Share of customers"),
                                         (0.19, "share_of_revenue", BLUE, "Share of revenue")):
        bars = ax.bar(x + offset, table[column] * 100, 0.36, color=color, label=label)
        ax.bar_label(bars, fmt="%.0f%%", padding=3, color=INK)
    ax.set_xticks(x, names)
    ax.set_yticks([])
    ax.set_title("A small group of customers brings in most of the revenue", loc="left", color=INK, pad=14)
    ax.legend(frameon=False)
    style(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", colors=INK)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_forecast(result, path):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(result.index, result["actual"] / 1000, color="#a5a49c", lw=1.5, label="Actual sales")
    ax.plot(result.index, result["prophet"] / 1000, color=BLUE, lw=2, label="Prophet forecast")
    for start in result.index[HORIZON::HORIZON]:
        ax.axvline(start, color=GRID, lw=1)
    ax.set_ylabel("Daily revenue (£ thousand)")
    ax.set_ylim(bottom=0)
    ax.set_title("Forecasts for four 28-day test windows", loc="left", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, loc="upper left", ncols=2)
    style(ax)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("1 %b %Y"))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    spark = start_spark()
    raw = read_sales(spark, HERE / "data" / "Online Retail.xlsx")
    sales = clean(raw).cache()
    raw_rows, clean_rows = raw.count(), sales.count()
    customers = customer_summary(sales)
    series = daily_revenue(sales).iloc[:-1]  # the last day in the data is incomplete
    spark.stop()

    quality, table = segment(customers)
    result = backtest(series)
    results = {
        "raw_rows": raw_rows,
        "clean_rows": clean_rows,
        "customers": len(customers),
        "silhouette_by_number_of_segments": quality,
        "segments": table.to_dict("records"),
        "forecast_error_wape": {name: wape(result["actual"], result[name])
                                for name in ("prophet", "repeat_last_week")},
    }
    (HERE / "images").mkdir(exist_ok=True)
    plot_segments(table, HERE / "images" / "segments.png")
    plot_forecast(result, HERE / "images" / "forecast.png")
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
