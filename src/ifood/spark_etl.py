"""PySpark ETL pipeline for the iFood marketing dataset."""

from __future__ import annotations

from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, StringType, StructField, StructType

from ifood.config import EVENT_COMPLETED, EVENT_RECEIVED, EVENT_TRANSACTION, EVENT_VIEWED, ProjectPaths


def create_spark(app_name: str = "ifood-data-processing") -> SparkSession:
    return (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )


def _read_json(spark: SparkSession, path: Path) -> DataFrame:
    return spark.read.option("multiline", True).json(str(path))


def _normalize_transactions(df: DataFrame) -> DataFrame:
    """Canonicalize inconsistent offer_id field naming across event types."""
    return (
        df.withColumn("offer_id", F.coalesce(F.col("value.`offer_id`"), F.col("value.`offer id`")))
        .withColumn("amount", F.col("value.amount").cast(DoubleType()))
        .withColumn("reward", F.col("value.reward").cast(DoubleType()))
        .select("event", "account_id", "time_since_test_start", "offer_id", "amount", "reward")
    )


def build_customer_features_spark(
    profiles: DataFrame,
    transactions: DataFrame,
    reference_day: int = 0,
) -> DataFrame:
    tx = transactions.filter(F.col("time_since_test_start") <= reference_day)

    spend = (
        tx.filter(F.col("event") == EVENT_TRANSACTION)
        .groupBy("account_id")
        .agg(
            F.count("*").alias("txn_count"),
            F.sum("amount").alias("txn_total"),
            F.avg("amount").alias("txn_mean"),
            F.stddev("amount").alias("txn_std"),
        )
    )

    prof = (
        profiles.withColumn("registered_on", F.to_date(F.col("registered_on"), "yyyyMMdd"))
        .withColumn("account_age_days", F.datediff(F.lit("2018-01-01").cast("date"), F.col("registered_on")))
        .withColumn("age", F.least(F.greatest(F.col("age"), F.lit(18)), F.lit(100)))
        .withColumn(
            "credit_card_limit",
            F.coalesce(F.col("credit_card_limit"), F.expr("percentile_approx(credit_card_limit, 0.5)")),
        )
        .withColumn("gender", F.coalesce(F.col("gender"), F.lit("U")))
    )

    return (
        prof.join(spend, prof.id == spend.account_id, "left")
        .drop(spend.account_id)
        .fillna({"txn_count": 0, "txn_total": 0, "txn_mean": 0, "txn_std": 0})
        .withColumnRenamed("id", "account_id")
    )


def build_interaction_panel_spark(
    transactions: DataFrame,
    offers: DataFrame,
    customer_features: DataFrame,
) -> DataFrame:
    offers = offers.withColumnRenamed("id", "offer_id").withColumn(
        "is_control",
        F.when(F.col("offer_type") == "informational", 1).otherwise(0),
    )

    received = (
        transactions.filter(F.col("event") == EVENT_RECEIVED)
        .groupBy("account_id", "offer_id")
        .agg(F.min("time_since_test_start").alias("received_day"))
    )
    viewed = (
        transactions.filter(F.col("event") == EVENT_VIEWED)
        .groupBy("account_id", "offer_id")
        .agg(F.count("*").alias("viewed"))
    )
    completed = (
        transactions.filter(F.col("event") == EVENT_COMPLETED)
        .groupBy("account_id", "offer_id")
        .agg(
            F.count("*").alias("completed"),
            F.sum("reward").alias("reward"),
        )
    )

    panel = (
        received.join(viewed, ["account_id", "offer_id"], "left")
        .join(completed, ["account_id", "offer_id"], "left")
        .join(offers, "offer_id", "left")
        .join(customer_features, "account_id", "left")
        .fillna({"viewed": 0, "completed": 0, "reward": 0.0})
        .withColumn("viewed", F.least(F.col("viewed"), F.lit(1)))
        .withColumn("completed", F.least(F.col("completed"), F.lit(1)))
        .withColumn("converted", F.col("completed"))
    )

    avg_ticket = (
        customer_features.select(F.expr("percentile_approx(txn_mean, 0.5)")).collect()[0][0] or 12.77
    )
    return panel.withColumn(
        "net_value",
        F.col("converted") * F.lit(avg_ticket) - F.col("reward"),
    )


def run_etl(paths: ProjectPaths | None = None, spark: SparkSession | None = None) -> None:
    paths = paths or ProjectPaths.from_repo_root()
    own_spark = spark is None
    spark = spark or create_spark()

    try:
        offers = _read_json(spark, paths.offers)
        profiles = _read_json(spark, paths.profile)
        transactions = _normalize_transactions(_read_json(spark, paths.transactions))

        customer_features = build_customer_features_spark(profiles, transactions)
        panel = build_interaction_panel_spark(transactions, offers, customer_features)

        paths.data_processed.mkdir(parents=True, exist_ok=True)
        panel.write.mode("overwrite").parquet(str(paths.unified_dataset))
        customer_features.write.mode("overwrite").parquet(str(paths.customer_features))

        print(f"Wrote {panel.count():,} interactions -> {paths.unified_dataset}")
        print(f"Wrote customer features -> {paths.customer_features}")
    except Exception as exc:
        print(f"Spark ETL failed ({exc!r}). Falling back to pandas...")
        _run_etl_pandas(paths)
    finally:
        if own_spark:
            spark.stop()


def _run_etl_pandas(paths: ProjectPaths) -> None:
    """Pandas fallback when Spark is unavailable (e.g. Windows + Java 21)."""
    import json

    import pandas as pd

    from ifood.features import build_customer_features, build_interaction_dataset

    with open(paths.offers) as f:
        offers = pd.DataFrame(json.load(f))
    with open(paths.profile) as f:
        profiles = pd.DataFrame(json.load(f))
    with open(paths.transactions) as f:
        tx_raw = json.load(f)

    transactions = pd.DataFrame([
        {
            "event": r["event"],
            "account_id": r["account_id"],
            "time_since_test_start": r["time_since_test_start"],
            "value": r["value"],
            "amount": r["value"].get("amount"),
        }
        for r in tx_raw
    ])

    customer_features = build_customer_features(profiles, transactions)
    panel = build_interaction_dataset(transactions, offers, customer_features)

    paths.data_processed.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(paths.unified_dataset, index=False)
    customer_features.to_parquet(paths.customer_features, index=False)
    print(f"Pandas fallback: wrote {len(panel):,} interactions")


if __name__ == "__main__":
    run_etl()
