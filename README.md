# Retail customer segmentation and sales forecasting

[![tests](https://github.com/Jayanthkodamanchili/retail-customer-segmentation/actions/workflows/tests.yml/badge.svg)](https://github.com/Jayanthkodamanchili/retail-customer-segmentation/actions/workflows/tests.yml)

Finds the most valuable customers of a UK online store and forecasts its daily sales, using 541,909 real sales records from December 2010 to December 2011.

**16% of customers bring in 65% of the revenue.**

![Bar chart comparing each segment's share of customers and share of revenue](images/segments.png)

## Results

### Customer segments

Customers are grouped by how recently they ordered, how often they order and how much they spend (RFM analysis with k-means).

| Segment | Customers | Typical orders | Typical days since last order | Share of revenue |
|---|---|---|---|---|
| 1. Regular buyers | 712 (16%) | 10 | 8 | 65% |
| 2. Occasional buyers | 1,688 (39%) | 3 | 31 | 27% |
| 3. Mostly one-time buyers | 1,924 (44%) | 1 | 153 | 8% |

Three segments had the best silhouette score (0.341), only just ahead of four (0.339). Customers vary gradually, so the borders between segments are not sharp.

### Sales forecast

| Method | Error (WAPE) |
|---|---|
| Repeat last week | 35.8% |
| **Prophet** | **32.7%** |

Prophet's error is about 9% lower than the baseline's. Both were tested on four 28-day windows, each forecast using only earlier data. Prophet captures the weekly pattern but misses sudden peaks and tends to forecast too low as sales rise in autumn.

![Line chart of actual and forecast daily sales](images/forecast.png)

## Run it

You need Python 3.13 and Java 17 or 21 (for Spark).

```bash
pip install -r requirements.txt
python download_data.py
python analyze.py
```

This takes about a minute and writes `results.json` and the charts. To run the tests, use `pip install pytest`, then `pytest`.

## How it works

1. **Clean with PySpark:** remove duplicates, postage, fees and manual corrections. Orders that were later cancelled in full are also removed. One of these was for 74,215 items, so keeping them would distort both results.
2. **Segment:** put recency, frequency and revenue on a log scale, then compare three to six k-means groups by silhouette score.
3. **Forecast:** fit Prophet to daily revenue and compare it with repeating the last week.

| File | Purpose |
|---|---|
| `cleaning.py` | PySpark cleaning, daily and customer summaries |
| `analyze.py` | Segmentation, forecasting and charts |
| `tests/` | Tests, run on every push by GitHub Actions |

## Limitations

- One year of data is too short to learn yearly patterns such as the build-up to Christmas.
- Partial returns are not subtracted from revenue.
- Sales without a customer ID count toward the forecast but not the segments.

## Data

[Online Retail](https://archive.ics.uci.edu/dataset/352), UCI Machine Learning Repository, [doi.org/10.24432/C5BW33](https://doi.org/10.24432/C5BW33), licensed under CC BY 4.0. The code is under the [MIT License](LICENSE).
