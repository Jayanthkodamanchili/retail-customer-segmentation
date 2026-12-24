"""Clean the raw sales data with PySpark and summarize it by day and by customer."""
import tempfile
from pathlib import Path

import pandas as pd
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F


def start_spark():
    spark = (SparkSession.builder.master("local[*]").appName("retail")
             .config("spark.sql.shuffle.partitions", "8")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.ui.enabled", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def read_sales(spark, path):
    """Read the Excel file into Spark, by way of a temporary CSV file."""
    text = {"InvoiceNo": str, "StockCode": str, "Description": str, "CustomerID": str}
    raw = pd.read_excel(path, dtype=text)
    with tempfile.TemporaryDirectory() as folder:
        csv = Path(folder) / "sales.csv"
        raw.to_csv(csv, index=False)
        sales = (spark.read.csv(csv.as_posix(), header=True, multiLine=True, escape='"')
                 .select("InvoiceNo", "StockCode", "CustomerID",
                         F.col("Quantity").cast("int").alias("Quantity"),
                         F.col("UnitPrice").cast("double").alias("UnitPrice"),
                         F.to_timestamp("InvoiceDate").alias("InvoiceDate")).cache())
        sales.count()  # load everything into memory before the temporary file is deleted
    return sales


def clean(sales):
    """Keep real product sales: no duplicates, fees, cancellations or orders cancelled in full."""
    # Products have a five-digit code. Others are postage, fees, gift cards and manual corrections.
    products = sales.dropDuplicates().filter(F.col("StockCode").rlike(r"^\d{5}") & (F.col("UnitPrice") > 0))
    cancelled = F.col("InvoiceNo").startswith("C")
    bought = products.filter(~cancelled & (F.col("Quantity") > 0))
    returned = products.filter(cancelled & (F.col("Quantity") < 0))

    # Pair each cancellation with one earlier purchase of the same item, quantity and price.
    key = ["CustomerID", "StockCode", "Quantity", "UnitPrice"]
    order = Window.partitionBy(*key).orderBy("InvoiceDate", "InvoiceNo")
    bought = bought.withColumn("n", F.row_number().over(order)).alias("b")
    returned = (returned.withColumn("Quantity", -F.col("Quantity"))
                .withColumn("n", F.row_number().over(order)).alias("r"))
    match = F.col("b.InvoiceDate") <= F.col("r.InvoiceDate")
    for name in key + ["n"]:
        match = match & (F.col(f"b.{name}") == F.col(f"r.{name}"))
    return (bought.join(returned, match, "left_anti").drop("n")
            .withColumn("revenue", F.col("Quantity") * F.col("UnitPrice")))


def daily_revenue(sales):
    """Revenue for every calendar day, with 0 on days without sales."""
    days = (sales.groupBy(F.to_date("InvoiceDate").alias("day"))
            .agg(F.sum("revenue").alias("revenue")).orderBy("day").toPandas())
    days["day"] = pd.to_datetime(days["day"])
    return days.set_index("day")["revenue"].asfreq("D", fill_value=0.0)


def customer_summary(sales):
    """Recency (days since last order), frequency (orders) and monetary value (revenue) per customer."""
    last_day = sales.agg(F.max("InvoiceDate")).first()[0]
    return (sales.filter(F.col("CustomerID").isNotNull()).groupBy("CustomerID").agg(
        F.datediff(F.lit(last_day), F.max("InvoiceDate")).alias("recency"),
        F.countDistinct("InvoiceNo").alias("frequency"),
        F.sum("revenue").alias("monetary")).orderBy("CustomerID").toPandas())
