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
from pyspark.ml import PipelineModel

# Configuration
SITE_MONTH_TABLE = "SETP_catalog.gold.site_month_features"
STUDY_INFO_TABLE = "SETP_catalog.silver.validated_study_info"
SITES_TABLE      = "SETP_catalog.silver.validated_sites"
OUTPUT_TABLE     = "SETP_catalog.gold.site_enrollment_forecast"   # None -> skip write

#sites that completed its target enrollment (no pred req)
COMPLETED_TABLE = "SETP_catalog.gold.site_target_completed"

# Training and testing based on TARGET month
TRAIN_TARGET_END = "2025-10"
TEST_TARGET_START = "2025-11"
TEST_TARGET_END = "2026-02"


# Month encoding True  -> One-Hot Encoding,  False -> Cyclical Encoding
USE_ONE_HOT_MONTH = True
# Month to forecast for Streamlit
FORECAST_MONTH = "2026-03"

NUMERIC_FEATURES: List[str] = [
    "lag_1", "lag_2", "lag_3", "rolling_avg_3",
    "months_since_activation", "screened", "screen_failures", "dropouts",
]
LAG_COLS = ["lag_1", "lag_2", "lag_3"]
CATEGORICAL_FEATURE = "country"
TARGET = "next_month_enrolled"

SITE_STATUS_COL     = "status"      
SITE_STATUS_VALUE   = "Active"
PREDICT_ONLY_ACTIVE = True         # False -> forecast every site in site_month_features

METRICS = ["mae", "rmse", "r2"]
SAVE_TRAINED_MODEL = False  # True  -> Save trained model after training
MODEL_SAVE_PATH = "/Volumes/SETP_catalog/<volume_schema>/<volume_name>/site_enrollment_lr"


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
        df = df.withColumn(c, F.col(c).cast(DoubleType())) #num features to double
        df = df.withColumn(c, F.when(F.isnan(F.col(c)), F.lit(None)).otherwise(F.col(c))) #nan value as None
        df = df.withColumn("month_date", F.to_date( F.concat(F.col("month"), F.lit("-01")), "yyyy-MM-dd")) #previous month , so -1
        df = df.withColumn("target_month", F.date_format(
            F.add_months(F.col("month_date"), 1), "yyyy-MM")) # forcasting month , so 1
        df = df.withColumn("is_gap_filled",F.col("is_gap_filled").cast("boolean")) #typecast stuf
    return df



# 3. Modelling frame & time split
def build_model_frame(df: DataFrame) -> DataFrame:
    """Rows eligible for training/testing: known target, all lags present, not gap-filled."""
    cond = (
        (F.col("is_gap_filled") == F.lit(False))
        & F.col(TARGET).isNotNull()
        & F.col(CATEGORICAL_FEATURE).isNotNull()
        )
    for c in NUMERIC_FEATURES + [TARGET]:
        cond = (
            cond
            & F.col(c).isNotNull()
            & (~F.isnan(F.col(c)))
            & (F.abs(F.col(c)) != float("inf"))
        )
    return df.filter(cond)


def split_by_time(df: DataFrame):
    train = df.filter(
        F.col("target_month") <= TRAIN_TARGET_END)

    test = df.filter(
        (F.col("target_month") >= TEST_TARGET_START)
        & (F.col("target_month") <= TEST_TARGET_END))

    train_count = train.count()
    test_count = test.count()

    print(f"[split] train rows: {train_count} "
          f"| test rows: {test_count}")

    if train_count == 0:
        raise ValueError("Training dataset is empty")
    if test_count == 0:
        raise ValueError("Testing dataset is empty")

    return train, test

# 4 .cyclic month col logic (if one-hot coding didnt work then...)
def add_cyclical_month_features(df: DataFrame) -> DataFrame:
    month = F.col("month_of_year").cast("double")
    return (
        df.withColumn("month_sin",F.sin(2 * F.pi() * month / 12))
        .withColumn("month_cos",F.cos(2 * F.pi() * month / 12))
    )

def prepare_month_features(df: DataFrame) -> DataFrame:

    df = df.withColumn(
        "month_of_year",
        F.col("month_of_year").cast("double"))

    invalid_month = (
        F.col("month_of_year").isNull()
        | F.isnan("month_of_year")
        | (F.col("month_of_year") < 1)
        | (F.col("month_of_year") > 12)
        | (F.col("month_of_year") != F.floor("month_of_year"))
    )

    if df.filter(invalid_month).limit(1).count() > 0:
        raise ValueError("month_of_year must contain integers from 1 to 12")

    if not USE_ONE_HOT_MONTH:
        df = add_cyclical_month_features(df)

    return df


# 5. logic for separating records between completed and pending enrollment
def separate_completed_sites(site_month: DataFrame) -> Tuple[DataFrame, DataFrame]:

    """
    Identify completed sites from their latest records.
    Returns:
        completed_sites: Latest records of sites meeting their targets.
        pending_sites: All historical rows belonging to incomplete sites.
    """

    latest = get_latest_row_per_site(site_month)

    completed_condition = ( F.col("target_enrollment").isNotNull() & F.col("cumulative_enrolled").isNotNull() & (F.col("target_enrollment") > 0)
        & ( F.col("cumulative_enrolled") >= F.col("target_enrollment") ))

    completed_sites = latest.filter(completed_condition)
    completed_ids = completed_sites.select("site_id").distinct()

    pending_sites = site_month.join(
        completed_ids,
        on="site_id",
        how="left_anti"
    )
    print(f"[completed] sites: {completed_sites.count()}")
    print(f"[pending] historical rows: {pending_sites.count()}")

    return completed_sites, pending_sites


def write_completed_sites(completed: DataFrame) -> None:

    output = (completed
        .withColumn("site_status_forecast",F.lit("Target met"))
        .withColumn("completion_recorded_at",F.current_timestamp()))
    
    output.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(COMPLETED_TABLE)
    print(f"[write] Completed sites saved to {COMPLETED_TABLE}")

def get_latest_row_per_site(df: DataFrame) -> DataFrame:
    """Most recent month for every site (this is where the target is null)."""
    w = Window.partitionBy("site_id").orderBy(F.col("month_date").desc())
    return df.withColumn("rn", F.row_number().over(w)).filter(F.col("rn") == 1).drop("rn")

# 7. Model
def build_pipeline() -> Pipeline:
    # Country encoding
    stages = []
    country_indexer = StringIndexer(inputCol="country",outputCol="country_idx",handleInvalid="keep")
    stages.append(country_indexer)
    feature_cols = NUMERIC_FEATURES.copy()

    if USE_ONE_HOT_MONTH:

        print("[encoding] Using One-Hot Encoding for month col in gold_1")
        month_indexer = StringIndexer(inputCol="month_of_year",outputCol="month_idx",handleInvalid="keep")
        encoder = OneHotEncoder(inputCols=["country_idx", "month_idx"],outputCols=["country_ohe", "month_ohe"])
        stages.extend([month_indexer, encoder])
        feature_cols.extend(["country_ohe", "month_ohe"])

    else:
        print("[encoding] Using Cyclical Encoding for month")
        encoder = OneHotEncoder(inputCols=["country_idx"], outputCols=["country_ohe"])
        stages.append(encoder)
        feature_cols.extend(["country_ohe","month_sin","month_cos"])

    assembler = VectorAssembler(inputCols=feature_cols,outputCol="features",handleInvalid="keep")
    lr = LinearRegression(featuresCol="features",labelCol=TARGET,predictionCol="prediction")
    stages.extend([assembler, lr])

    return Pipeline(stages=stages)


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


def build_final_training_frame(model_df: DataFrame):
    final_train = model_df.filter(F.col("target_month") < FORECAST_MONTH)
    count = final_train.count()
    print(f"[final train] rows: {count}")
    if count == 0:
        raise ValueError("Final training dataset is empty")
    return final_train


# 6. Prediction rows
def get_forecast_rows(df: DataFrame, forecast_month: str):
    forecast_date = F.to_date(F.lit(f"{forecast_month}-01"), "yyyy-MM-dd")
    input_month = F.date_format(F.add_months(forecast_date, -1),"yyyy-MM")
    rows = df.filter(F.col("month") == input_month)
    return rows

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
    rows = get_forecast_rows(site_month, FORECAST_MONTH)
    rows = attach_site_status(rows, status)
    rows = attach_planned_end_date(rows, study_end)
    rows = backfill_missing_lags(rows)
    countt= rows.count()
    print(f"\n[predict] sites to forecast: {countt}")
    if countt == 0:
        raise ValueError(f"No eligible site records for {FORECAST_MONTH}")
    return rows


def predict_next_month(model: PipelineModel, pred_rows: DataFrame):
    scored = clip_non_negative(model.transform(pred_rows), "prediction")
    return (scored.withColumn("forecast_month", F.lit(FORECAST_MONTH)).withColumn("predicted_next_month_enrolled", F.round(F.col("prediction"), 2)))


# 7. Site status rule
def get_latest_data_month(site_month: DataFrame):
    latest = site_month.agg(F.max("month_date")).collect()[0][0]
    print(f"[status] latest data month: {latest}")
    return latest


def add_months_left(df: DataFrame):
    return (
        df.withColumn("latest_data_month",
            F.col("month_date"))
        .withColumn("months_left",
            F.round(F.months_between(F.col("planned_end_date"),F.last_day(F.col("latest_data_month"))),2)
        )
    )


def add_projected_months(df: DataFrame) -> DataFrame:
    return df.withColumn(
        "projected_months",
        F.when(F.col("predicted_next_month_enrolled") > 0,
               F.round(F.col("remaining_to_target") / F.col("predicted_next_month_enrolled"), 2))
    )


def add_status_label(df: DataFrame):
    return df.withColumn(
        "site_status_forecast",
        F.when(F.col("remaining_to_target") <= 0, "Target met")
         .when(F.col("months_left") <= 0,"Behind")
         .when((F.col("predicted_next_month_enrolled") <= 0) | F.col("projected_months").isNull(), "Behind")
         .when(F.col("projected_months") <= F.col("months_left"), "On track")
         .when(F.col("projected_months") <= 1.5 * F.col("months_left"), "At risk")
         .otherwise("Behind")
    )


def select_output_columns(df: DataFrame) -> DataFrame:
    return df.select(
        "site_id", "country", "site_status", "month", "forecast_month", "target_enrollment", "cumulative_enrolled",
        "remaining_to_target", "enrolled", "predicted_next_month_enrolled",
        "planned_end_date", "latest_data_month", "months_left", "projected_months",
        "site_status_forecast",
    ).orderBy("site_id")


def apply_status_rule(scored: DataFrame):
    df = add_months_left(scored)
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


def save_trained_model(model: PipelineModel) -> None:
    if not SAVE_TRAINED_MODEL:
        print("[model] Model saving disabled")
        return

    model.write().overwrite().save(MODEL_SAVE_PATH)
    print(f"[model] Saved trained model to {MODEL_SAVE_PATH}")


def load_trained_model() -> PipelineModel:
    model = PipelineModel.load(MODEL_SAVE_PATH)
    print(f"[model] Loaded model from {MODEL_SAVE_PATH}")
    return model


# main
def main() -> None:
    spark = get_spark_obj()

    # Load & clean
    site_month = normalise_types(load_site_month(spark))
    study_end  = load_study_end_date(spark)
    status     = load_site_status(spark)

    # separate complete/pending sites before predi...
    completed_sites, pending_sites = separate_completed_sites(site_month)
    write_completed_sites(completed_sites)
    pending_sites = prepare_month_features(pending_sites)

    # Train / test
    model_df = build_model_frame(pending_sites)
    train_df, test_df = split_by_time(model_df)
    model = train_model(train_df)
    evaluate_against_baseline(model, test_df)
    diagnose(model, train_df, test_df)
    save_trained_model(model)

    # # Final retraining
    # print("\n=== TRAINING FINAL MODEL ===")
    # final_train_df = build_final_training_frame(model_df)
    # final_model = train_model(final_train_df)

    # Forecast every site
    pred_rows = build_prediction_rows(pending_sites, status, study_end)
    if pred_rows.limit(1).count() > 0:
        scored    = predict_next_month(model, pred_rows)
        forecast  = apply_status_rule(scored, get_latest_data_month(site_month))
        show_forecast(forecast)
        write_forecast(forecast)

    else:
        print("[predict] No pending active sites to forecast.")
        # Prevent stale predictions from remaining in the
        # output table when no sites require forecasting.
        empty_forecast = select_output_columns(
            pending_sites
            .limit(0)
            .withColumn("site_status", F.lit(None).cast("string"))
            .withColumn("predicted_next_month_enrolled", F.lit(None).cast("double"))
            .withColumn("planned_end_date", F.lit(None).cast("date"))
            .withColumn("latest_data_month", F.lit(None).cast("date"))
            .withColumn("months_left", F.lit(None).cast("double"))
            .withColumn("projected_months", F.lit(None).cast("double"))
            .withColumn("site_status_forecast", F.lit(None).cast("string"))
        )
        write_forecast(empty_forecast)        
    

if __name__ == "__main__":
    main()