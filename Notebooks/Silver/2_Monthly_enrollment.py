# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
import pyspark.sql.functions as f


# COMMAND ----------

def apply_transformation(df, condition,reject_rule, reject_reason, reject_condition= None):
    valid_df= df.filter(condition)
    if reject_condition is not None:
        rejected_df= df.filter(reject_condition)
    else:
        rejected_df= (~condition)
        
    rejected_df= df.filter(~condition).withColumns(
        {
        "Reject_rule": f.lit(reject_rule),
        "Reject_reason": f.lit(reject_reason),
        "Rejected_at": f.lit(f.current_timestamp())
        }
    )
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
all_rejected_df= []

# COMMAND ----------

# MAGIC %md
# MAGIC E-01 monthly_enrollment table's site_id exists in the valid_sites table otherwise Reject (orphan)

# COMMAND ----------

valid_site_ids= [r.site_id for r in valid_sites.select('site_id').distinct().collect()]

E01_condition= f.col('site_id').isin(valid_site_ids)

current_df, E01_rejected_df= apply_transformation(current_df, E01_condition, "E01", "Site ID is not in the valid sites list")

all_rejected_df.append(E01_rejected_df)

# COMMAND ----------

# MAGIC %md
# MAGIC E-02 monthly_enrollment month matches YYYY-MM and is a real month otherwise Reject the row
# MAGIC

# COMMAND ----------

E02_condition= f.col('month').rlike(r'^\d{4}-\d{2}$')

current_df, E02_rejected_df= apply_transformation(current_df, E02_condition, "E02", "Month is not in the format YYYY-MM")
all_rejected_df.append(E02_rejected_df)

# COMMAND ----------

display(current_df)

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

E03_condition= (f.col('site_id').isNotNull() & f.col('month').isNotNull())

current_df, E03_rejected_df= apply_transformation(current_df, E03_condition, "E03", 'Missing value in one of the columns')
all_rejected_df.append(E03_rejected_df)

current_df, E03_duplicate_rejected_df = apply_duplicates_validation(current_df, ['site_id', 'month'], 'ingested_at', "E03", "Duplicate records for site_id and month")
all_rejected_df.append(E03_duplicate_rejected_df)

# COMMAND ----------

# MAGIC %md
# MAGIC E-04 monthly_enrollment( screened, screen_failures, enrolled, dropouts )are whole numbers of 0 or more
# MAGIC
# MAGIC Else : Reject the row

# COMMAND ----------

E04_condition= (f.col('screened') >= 0) & (f.col('screen_failures') >= 0) & (f.col('enrolled') >= 0) & (f.col('dropouts') >= 0)

current_df, E04_rejected_df= apply_transformation(current_df, E04_condition, "E04", 'Negative value in one of the columns')

all_rejected_df.append(E04_rejected_df)


# COMMAND ----------

# MAGIC %md
# MAGIC E05: screen_failures + enrolled is not above screened 

# COMMAND ----------

E05_condition=  (f.col('screened') >= f.lit(f.col('enrolled') + f.col('screen_failures')))

current_df, E05_rejected_df= apply_transformation(current_df, E05_condition, "E05", 'Screened is greater than screen_failures or enrolled')

all_rejected_df.append(E05_rejected_df)

# COMMAND ----------

# E-06 monthly_enrollment month is not before the site activation month and not after 2026-10

# E06_condition= (f.col('month') >= f.col('activation_date')) & (f.col('month') <= '2026-10')

current_df = current_df.join(valid_sites.select('site_id', 'activation_date'), on='site_id', how='left')

E06_condition= (f.col('month') >= f.date_format('activation_date', 'yyyy-MM')) & (f.col('month') <= '2026-10')

current_df, E06_rejected_df= apply_transformation(current_df, E06_condition, "E06", 'Month is not after the site activation date')

all_rejected_df.append(E06_rejected_df)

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

sites_bound= current_df.groupBy('site_id').agg(f.min('month').alias('min_month'), f.max('month').alias('max_month'))

expected_months = sites_bound.withColumn('Expected_month_date', f.explode(f.sequence(f.to_date('min_month', 'yyyy-MM'), f.to_date('max_month', 'yyyy-MM'), f.expr("interval 1 month")))) .select('site_id', f.date_format('Expected_month_date', 'yyyy-MM').alias('month'))

current_df= expected_months.join(current_df, on=['site_id', 'month'], how='left').withColumn('is_gap_filled', f.col('screened').isNull()).fillna({'screened': 0, 'screen_failures': 0, 'enrolled': 0, 'dropouts': 0, 'screened': 0, 'enrolled': 0, 'dropouts': 0, 'is_gap_filled': False})

current_df= current_df.withColumns({'Reject_rule': f.lit("E07"), 'Reject_reason': f.lit("Missing value in one of the columns"), 'Rejected_at': f.current_timestamp()})

current_df.drop('activation_date')

# COMMAND ----------

from pyspark.sql import DataFrame
from functools import reduce

all_rejected = reduce(lambda df1, df2 : df1.unionByName(df2, allowMissingColumns= True), all_rejected_df)
all_rejected = all_rejected.drop('activation_date')
all_rejected.orderBy("site_id").display()

# COMMAND ----------

current_df.write.mode('overwrite').format('delta').saveAsTable('SETP_catalog.silver.validated_monthly_enrollment')

all_rejected.write.mode('overwrite').format('delta').saveAsTable('SETP_catalog.silver.quarantine_monthly_enrollment')

# COMMAND ----------

current_df.display()

# COMMAND ----------

dbutils.notebook.exit("Monthly Enrollment Validated successfully")