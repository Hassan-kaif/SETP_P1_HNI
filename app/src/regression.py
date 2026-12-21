"""
regression.py
Linear Regression forecast of next_month_enrolled + site status classification.
Modular layout: each function does one thing; main() orchestrates.
"""

from typing import Dict, List, Tuple

import pandas as pd
from data_loader import load_table
from databricks.connect import DatabricksSession

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator


# Configuration
SITE_MONTH_TABLE = "SETP_catalog.gold.site_month_features"
STUDY_INFO_TABLE = "SETP_catalog.silver.validated_study_info"
SITES_TABLE      = "SETP_catalog.silver.validated_sites"
OUTPUT_TABLE     = "SETP_catalog.gold.site_enrollment_forecast"   # None -> skip write

TRAIN_START, TRAIN_END = "2025-01", "2025-10"
TEST_START,  TEST_END  = "2025-11", "2026-03"
DYNAMIC_SPLIT = True          # True -> test = last TEST_MONTHS months with a known target
TEST_MONTHS   = 4

NUMERIC_FEATURES: List[str] = [
    "lag_1", "lag_2", "lag_3", "rolling_avg_3", "month_of_year",
    "months_since_activation", "screened", "screen_failures", "dropouts",
]
LAG_COLS = ["lag_1", "lag_2", "lag_3"]
CATEGORICAL_FEATURE = "country"
TARGET = "next_month_enrolled"

SITE_STATUS_COL     = "status"      
SITE_STATUS_VALUE   = "Active"
PREDICT_ONLY_ACTIVE = True         # False -> forecast every site in site_month_features

METRICS = ["mae", "rmse", "r2"]


# 1. Session & loading & serverless as compute
def get_spark_obj() -> SparkSession:
    return DatabricksSession.builder.serverless(True).getOrCreate()


def load_site_month(spark: SparkSession) -> DataFrame:
    """Load gold site_month_features; accept pandas or Spark from load_table()."""
    df = load_table(SITE_MONTH_TABLE)
    if isinstance(df, pd.DataFrame):
        df = spark.createDataFrame(df)
    print(f"[load] site_month rows: {df.count()}")
    return df


def load_study_end_date(spark: SparkSession) -> DataFrame:
    """Single-row DataFrame with planned_end_date (study-level)."""
    return (
        spark.table(STUDY_INFO_TABLE)
        .select(F.to_date("planned_end_date").alias("planned_end_date"))
        .limit(1)
    )


def load_site_status(spark: SparkSession) -> DataFrame:
    """site_id -> site_status from validated_sites (site_id is the PK)."""
    sites = spark.table(SITES_TABLE)
    if SITE_STATUS_COL not in sites.columns:
        raise ValueError(f"'{SITE_STATUS_COL}' not found in {SITES_TABLE}: {sites.columns}")
    return sites.select("site_id", F.col(SITE_STATUS_COL).alias("site_status")).dropDuplicates(["site_id"])


# 2. Cleaning / typing
def normalise_types(df: DataFrame) -> DataFrame:
    """Cast numerics to double, convert NaN->NULL, build month_date, cast gap flag."""
    for c in set(NUMERIC_FEATURES + [TARGET]):
        df = df.withColumn(c, F.col(c).cast(DoubleType()))
        df = df.withColumn(c, F.when(F.isnan(F.col(c)), F.lit(None)).otherwise(F.col(c)))
    return (
        df.withColumn("month_date", F.to_date(F.concat(F.col("month"), F.lit("-01")), "yyyy-MM-dd"))
          .withColumn("is_gap_filled", F.col("is_gap_filled").cast("boolean"))
    )


# 3. Modelling frame & time split
def build_model_frame(df: DataFrame) -> DataFrame:
    """Rows eligible for training/testing: known target, all lags present, not gap-filled."""
    cond = F.col(TARGET).isNotNull() & (F.col("is_gap_filled") == F.lit(False))
    for lag in LAG_COLS:
        cond = cond & F.col(lag).isNotNull()
    return df.filter(cond)


def split_fixed(df: DataFrame) -> Tuple[DataFrame, DataFrame]:
    train = df.filter((F.col("month") >= TRAIN_START) & (F.col("month") <= TRAIN_END))
    test  = df.filter((F.col("month") >= TEST_START)  & (F.col("month") <= TEST_END))
    print(f"[split] fixed -> train {TRAIN_START}..{TRAIN_END} | test {TEST_START}..{TEST_END}")
    return train, test


def split_dynamic(df: DataFrame) -> Tuple[DataFrame, DataFrame]:
    months = sorted(r["month"] for r in df.select("month").distinct().collect())
    train_m, test_m = months[:-TEST_MONTHS], months[-TEST_MONTHS:]
    print(f"[split] dynamic -> train {train_m[0]}..{train_m[-1]} | test {test_m}")
    return df.filter(F.col("month").isin(train_m)), df.filter(F.col("month").isin(test_m))


def split_by_time(df: DataFrame) -> Tuple[DataFrame, DataFrame]:
    train, test = split_dynamic(df) if DYNAMIC_SPLIT else split_fixed(df)
    print(f"[split] train rows: {train.count()} | test rows: {test.count()}")
    return train, test


# =========================================================================== #
# 4. Model
# =========================================================================== #
def build_pipeline() -> Pipeline:
    indexer   = StringIndexer(inputCol=CATEGORICAL_FEATURE, outputCol="country_idx", handleInvalid="keep")
    encoder   = OneHotEncoder(inputCols=["country_idx"], outputCols=["country_ohe"])
    assembler = VectorAssembler(inputCols=NUMERIC_FEATURES + ["country_ohe"],
                                outputCol="features", handleInvalid="keep")
    lr        = LinearRegression(featuresCol="features", labelCol=TARGET, predictionCol="prediction")
    return Pipeline(stages=[indexer, encoder, assembler, lr])


def train_model(train_df: DataFrame) -> PipelineModel:
    model = build_pipeline().fit(train_df)
    lr_model = model.stages[-1]
    print("\n[model] intercept :", round(lr_model.intercept, 4))
    print("[model] coeffs    :", lr_model.coefficients)
    return model


def clip_non_negative(df: DataFrame, col: str) -> DataFrame:
    return df.withColumn(col, F.greatest(F.col(col), F.lit(0.0)))


# 5. Evaluation vs. baseline
def score_test_set(model: PipelineModel, test_df: DataFrame) -> DataFrame:
    """Add model prediction and naive baseline (next month == this month)."""
    scored = clip_non_negative(model.transform(test_df), "prediction")
    return scored.withColumn("baseline_prediction", F.col("enrolled").cast(DoubleType()))


def compute_metrics(df: DataFrame, pred_col: str) -> Dict[str, float]:
    return {
        m: RegressionEvaluator(labelCol=TARGET, predictionCol=pred_col, metricName=m).evaluate(df)
        for m in METRICS
    }


def print_metric_table(model_m: Dict[str, float], base_m: Dict[str, float]) -> None:
    print("\n--- Test-set metrics ---")
    print(f"{'Metric':<8}{'LinearRegression':>20}{'Baseline (t = t-1)':>22}")
    for m in METRICS:
        print(f"{m.upper():<8}{model_m[m]:>20.4f}{base_m[m]:>22.4f}")


def evaluate_against_baseline(model: PipelineModel, test_df: DataFrame) -> Dict[str, Dict[str, float]]:
    scored = score_test_set(model, test_df)
    model_m, base_m = compute_metrics(scored, "prediction"), compute_metrics(scored, "baseline_prediction")
    print_metric_table(model_m, base_m)
    return {"model": model_m, "baseline": base_m}


# 6. Prediction rows
def get_latest_row_per_site(df: DataFrame) -> DataFrame:
    """Most recent month for every site (this is where the target is null)."""
    w = Window.partitionBy("site_id").orderBy(F.col("month_date").desc())
    return df.withColumn("rn", F.row_number().over(w)).filter(F.col("rn") == 1).drop("rn")


def attach_site_status(latest: DataFrame, status: DataFrame) -> DataFrame:
    """Left join so every site is retained; unknown sites get 'Unknown'."""
    out = latest.join(status, on="site_id", how="left") \
                .withColumn("site_status", F.coalesce(F.col("site_status"), F.lit("Unknown")))
    if PREDICT_ONLY_ACTIVE:
        out = out.filter(F.col("site_status") == SITE_STATUS_VALUE)
    return out


def attach_planned_end_date(df: DataFrame, study_end: DataFrame) -> DataFrame:
    return df.crossJoin(study_end)


def backfill_missing_lags(df: DataFrame) -> DataFrame:
    """LR cannot score NULL lags -> fall back to rolling_avg_3 (then to enrolled)."""
    for lag in LAG_COLS:
        df = df.withColumn(lag, F.coalesce(F.col(lag), F.col("rolling_avg_3"), F.col("enrolled")))
    return df


def build_prediction_rows(site_month: DataFrame, status: DataFrame, study_end: DataFrame) -> DataFrame:
    rows = get_latest_row_per_site(site_month)
    rows = attach_site_status(rows, status)
    rows = attach_planned_end_date(rows, study_end)
    rows = backfill_missing_lags(rows)
    print(f"\n[predict] sites to forecast: {rows.count()}")
    return rows


def predict_next_month(model: PipelineModel, pred_rows: DataFrame) -> DataFrame:
    scored = clip_non_negative(model.transform(pred_rows), "prediction")
    return scored.withColumn("predicted_next_month_enrolled", F.round(F.col("prediction"), 2))


# 7. Site status rule
def get_latest_data_month(site_month: DataFrame):
    latest = site_month.agg(F.max("month_date")).collect()[0][0]
    print(f"[status] latest data month: {latest}")
    return latest


def add_months_left(df: DataFrame, latest_month) -> DataFrame:
    return (
        df.withColumn("latest_data_month", F.lit(latest_month).cast("date"))
          .withColumn("months_left",
                      F.round(F.months_between(F.col("planned_end_date"), F.col("latest_data_month")), 2))
    )


def add_projected_months(df: DataFrame) -> DataFrame:
    return df.withColumn(
        "projected_months",
        F.when(F.col("predicted_next_month_enrolled") > 0,
               F.round(F.col("remaining_to_target") / F.col("predicted_next_month_enrolled"), 2))
    )


def add_status_label(df: DataFrame) -> DataFrame:
    return df.withColumn(
        "site_status_forecast",
        F.when(F.col("remaining_to_target") <= 0, "Target met")
         .when((F.col("predicted_next_month_enrolled") <= 0) | F.col("projected_months").isNull(), "Behind")
         .when(F.col("projected_months") <= F.col("months_left"), "On track")
         .when(F.col("projected_months") <= 1.5 * F.col("months_left"), "At risk")
         .otherwise("Behind")
    )


def select_output_columns(df: DataFrame) -> DataFrame:
    return df.select(
        "site_id", "country", "site_status", "month", "target_enrollment", "cumulative_enrolled",
        "remaining_to_target", "enrolled", "predicted_next_month_enrolled",
        "planned_end_date", "latest_data_month", "months_left", "projected_months",
        "site_status_forecast",
    ).orderBy("site_id")


def apply_status_rule(scored: DataFrame, latest_month) -> DataFrame:
    df = add_months_left(scored, latest_month)
    df = add_projected_months(df)
    df = add_status_label(df)
    return select_output_columns(df)


# 8. Output
def show_forecast(forecast: DataFrame) -> None:
    print("\n--- Site forecast & status ---")
    forecast.show(100, truncate=False)
    print("\n--- Status distribution ---")
    forecast.groupBy("site_status_forecast").count().orderBy("site_status_forecast").show()


def write_forecast(forecast: DataFrame) -> None:
    if not OUTPUT_TABLE:
        return
    forecast.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(OUTPUT_TABLE)
    print(f"[write] forecast written to {OUTPUT_TABLE}")

# 9. diagnose
def diagnose(model, train_df, test_df):
    print("\n=== DIAGNOSTICS ===")
    print("train rows:", train_df.count(), "| test rows:", test_df.count())

    # 1. Target & feature distribution in train
    train_df.select(TARGET, "enrolled", *NUMERIC_FEATURES).describe().show()

    # 2. Nulls per feature in train (anything > 0 is a problem)
    train_df.select([F.sum(F.col(c).isNull().cast("int")).alias(c)
                     for c in NUMERIC_FEATURES + [TARGET, CATEGORICAL_FEATURE]]).show()

    # 3. Raw predictions on test – are they NaN / constant / negative?
    scored = model.transform(test_df)
    scored.select("site_id", "month", "enrolled", TARGET, "prediction").show(20)
    scored.select(
        F.count("*").alias("n"),
        F.sum(F.isnan("prediction").cast("int")).alias("nan_preds"),
        F.sum((F.col("prediction") < 0).cast("int")).alias("negative_preds"),
        F.countDistinct(F.round("prediction", 3)).alias("distinct_preds"),
        F.min("prediction"), F.max("prediction"),
    ).show()

    # 4. Training summary
    s = model.stages[-1].summary
    print(f"train R2={s.r2:.3f}  RMSE={s.rootMeanSquaredError:.3f}  iters={s.totalIterations}")

# =========================================================================== #
# main
# =========================================================================== #
def main() -> None:
    spark = get_spark_obj()

    # Load & clean
    site_month = normalise_types(load_site_month(spark))
    study_end  = load_study_end_date(spark)
    status     = load_site_status(spark)

    # Train / test
    model_df = build_model_frame(site_month)
    train_df, test_df = split_by_time(model_df)
    model = train_model(train_df)
    evaluate_against_baseline(model, test_df)
    diagnose(model, train_df, test_df)
    
    # Forecast every site
    pred_rows = build_prediction_rows(site_month, status, study_end)
    scored    = predict_next_month(model, pred_rows)
    forecast  = apply_status_rule(scored, get_latest_data_month(site_month))

    show_forecast(forecast)
    write_forecast(forecast)
    
if __name__ == "__main__":
    main()