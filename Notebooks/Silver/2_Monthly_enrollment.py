# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
import pyspark.sql.functions as f


# COMMAND ----------

def apply_transformation(df, rules):

    rule_flag_cols, reason_flag_cols = [], []

    for i, r in enumerate(rules):
        rule_col = f"_failed_{i}_{r['rule_name']}"
        reason_col = f"_failed_reason_{i}_{r['rule_name']}"
        
        df = (df.withColumn(rule_col, f.when(r["condition"], f.lit(None)).otherwise(f.lit(r["rule_name"])))
              .withColumn(reason_col, f.when(r["condition"], f.lit(None)).otherwise(f.lit(r["rule_reason"]))))
        
        rule_flag_cols.append(rule_col)
        reason_flag_cols.append(reason_col)

    df = (df.withColumn("Reject_rule", f.concat_ws(",", f.array_distinct(f.array(*rule_flag_cols))))
          .withColumn("Reject_reason", f.concat_ws(" ; ", *reason_flag_cols))
          .withColumn("Rejected_at", f.when(f.col("Reject_rule") != "", f.current_timestamp()))
          .drop(*rule_flag_cols, *reason_flag_cols))

    rejected_df = df.filter(f.col("Reject_rule") != "")
    valid_df = (df.filter(f.col("Reject_rule") == "")
                .drop("Reject_rule", "Reject_reason", "Rejected_at"))

    return valid_df, rejected_df


# COMMAND ----------

# MAGIC %md
# MAGIC Load Bronze table for Validation

# COMMAND ----------

bronze_monthly_enrollment= spark.table("SETP_catalog.bronze.monthly_enrollment")

# COMMAND ----------

# MAGIC %md
# MAGIC Load Validated sites table to verify site related details

# COMMAND ----------

valid_sites=spark.table("setp_catalog.silver.validated_sites")

# COMMAND ----------

current_df= bronze_monthly_enrollment
validation_rules=[]

# COMMAND ----------

# MAGIC %md
# MAGIC E-01 monthly_enrollment table's site_id exists in the valid_sites table otherwise Reject (orphan)

# COMMAND ----------

valid_site_ids= [r.site_id for r in valid_sites.select('site_id').distinct().collect()]
E01_condition= f.col('site_id').isin(valid_site_ids)

validation_rules.append({
    "rule_name": "E-01",
    "rule_reason": "Site ID is not in the valid sites list",
    "condition": E01_condition
})

# COMMAND ----------

# MAGIC %md
# MAGIC E-02 monthly_enrollment month matches YYYY-MM and is a real month otherwise Reject the row
# MAGIC

# COMMAND ----------

E02_condition= (f.col('month').rlike(r'^\d{4}-\d{2}$') & f.try_to_date(f.col('month'), 'yyyy-MM').isNotNull())

validation_rules.append({
    "rule_name": "E-02",
    "rule_reason": "Month is not in the format YYYY-MM",
    "condition": E02_condition
})

# COMMAND ----------

# MAGIC %md
# MAGIC E03: monthly_enrollment (site_id, month) is unique otherwise Reject; keep first

# COMMAND ----------

from pyspark.sql import window

def apply_duplicates_validation(df, partition_cols, order_col, rule_name, rule_reason):

    window_spec = window.Window.partitionBy(*partition_cols).orderBy(order_col)
    ranked_df = df.withColumn("_row_num", f.row_number().over(window_spec))

    valid_df = (ranked_df.filter(f.col("_row_num") == 1).drop("_row_num"))
    rejected_df = (ranked_df.filter(f.col("_row_num") > 1).drop("_row_num")
    .withColumn("Reject_rule", f.lit(rule_name))
    .withColumn("Reject_reason", f.lit(rule_reason))
    .withColumn("Rejected_at", f.current_timestamp())
    )
    return valid_df, rejected_df

# COMMAND ----------

# DBTITLE 1,E-03 missing keys and deterministic duplicates
E03_condition= (f.col('site_id').isNotNull() & f.col('month').isNotNull())

validation_rules.append({
    "rule_name": "E-03",
    "rule_reason": "Missing value in one of the columns",
    "condition": E03_condition
})

# E-03: duplicate (site_id, month) - keep the earliest ingested record per (site_id, month).
# Stable source values break equal-timestamp ties; fully identical rows have interchangeable winners.
window_spec = (window.Window.partitionBy('site_id', 'month')
               .orderBy(f.col('ingested_at').asc(), f.col('source_file').asc(),
                        f.col('screened').asc(), f.col('screen_failures').asc(),
                        f.col('enrolled').asc(), f.col('dropouts').asc()))
current_df = current_df.withColumn("_row_num", f.row_number().over(window_spec))

validation_rules.append({
    "rule_name": "E-03",
    "rule_reason": "Duplicate records for site_id and month. Keeping earliest ingested record.",
    "condition": f.col("_row_num") == 1
})

# COMMAND ----------

# MAGIC %md
# MAGIC E-04 monthly_enrollment( screened, screen_failures, enrolled, dropouts )are whole numbers of 0 or more
# MAGIC
# MAGIC Else : Reject the row

# COMMAND ----------

E04_condition= (f.col('screened') >= 0) & (f.col('screen_failures') >= 0) & (f.col('enrolled') >= 0) & (f.col('dropouts') >= 0)
validation_rules.append({
    "rule_name": "E-04",
    "rule_reason": "Negative value in one of the columns",
    "condition": E04_condition
})

# COMMAND ----------

# MAGIC %md
# MAGIC E05: screen_failures + enrolled is not above screened 

# COMMAND ----------

E05_condition= (f.col('screened') >= (f.col('enrolled') + f.col('screen_failures')))

validation_rules.append({
    "rule_name": "E-05",
    "rule_reason": "Screened is less than screen_failures or enrolled",
    "condition": E05_condition
})

# COMMAND ----------

# E-06 monthly_enrollment month is not before the site activation month and not after 2026-10
current_df = current_df.join(valid_sites.select('site_id', 'activation_date'), on='site_id', how='left')

E06_condition= (f.col('month') >= f.date_format('activation_date', 'yyyy-MM')) & (f.col('month') <= '2026-10')

validation_rules.append({
    "rule_name": "E-06",
    "rule_reason": "Month is not after the site activation date",
    "condition": E06_condition
})

# COMMAND ----------

# MAGIC %md
# MAGIC E07: Fill missing months with zeros and mark them with is_gap_filled = true.
# MAGIC  
# MAGIC new silver_enrollment table with no gaps
# MAGIC
# MAGIC monthly_enrollment No missing months between a site first and last month
# MAGIC
# MAGIC
# MAGIC Fill with zeros, flag; do not reject

# COMMAND ----------

# Validate every rule before filling gaps; malformed months must not reach date parsing.
current_df, rejected_df = apply_transformation(current_df, validation_rules)

# COMMAND ----------

# Fill missing months in VALID rows only. Flag them; do not add them to quarantine.
sites_bound= current_df.groupBy('site_id').agg(f.min('month').alias('min_month'), f.max('month').alias('max_month'))

expected_months = sites_bound.withColumn('Expected_month_date', f.explode(f.sequence(f.to_date('min_month', 'yyyy-MM'), f.to_date('max_month', 'yyyy-MM'), f.expr("interval 1 month")))) .select('site_id', f.date_format('Expected_month_date', 'yyyy-MM').alias('month'))

current_df= expected_months.join(current_df, on=['site_id', 'month'], how='left').withColumn('is_gap_filled', f.col('screened').isNull()).fillna({'screened': 0, 'screen_failures': 0, 'enrolled': 0, 'dropouts': 0, 'is_gap_filled': False})

# Remove internal validation columns before exporting the Silver tables.
current_df= current_df.drop('_row_num', 'activation_date')
rejected_df= rejected_df.drop('_row_num', 'activation_date', 'is_gap_filled')

# COMMAND ----------

current_df.write.mode('overwrite').format('delta').option('mergeSchema', 'true').saveAsTable('SETP_catalog.silver.validated_monthly_enrollment')

rejected_df.write.mode('overwrite').format('delta').option('mergeSchema', 'true').saveAsTable('SETP_catalog.silver.quarantine_monthly_enrollment')

# COMMAND ----------

current_df.display()

# COMMAND ----------

rejected_df.display()

# COMMAND ----------

dbutils.notebook.exit("Monthly Enrollment Validated successfully")
