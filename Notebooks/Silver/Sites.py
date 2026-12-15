# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC #### Silver Layer: Data Cleaning, Processing and Exporting

# COMMAND ----------

# MAGIC %md
# MAGIC Load data from Bronze layer

# COMMAND ----------

from pyspark.sql import  window
import pyspark.sql.functions as f
from functools import reduce

# COMMAND ----------

bronze_sites= spark.table("SETP_catalog.bronze.sites")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Validate Sites Delta Table

# COMMAND ----------

def apply_validation(df, condition, rule_name, rule_reason):
    valid_df= df.filter(condition)
    rejected_df= df.filter(~condition).withColumns({
        "Reject_reason": f.lit(rule_reason),
        "Reject_rule": f.lit(rule_name),
        "Rejected_at": f.lit(f.current_timestamp())
    })
    return valid_df, rejected_df 


# COMMAND ----------

from pyspark.sql import window

current_df= bronze_sites
all_rejected_df = []

def apply_duplicates_validation(df, partition_cols, order_col, rule_name, rule_reason):

    # Rank duplicates by the order column (ascending): _row_num == 1 is the first occurrence (earliest ingested)
    window_spec = (window.Window.partitionBy(*partition_cols)
                   .orderBy(f.col(order_col).asc(), f.monotonically_increasing_id().asc()))
    ranked_df = df.withColumn("_row_num", f.row_number().over(window_spec))

    # Keep the first occurrence of each duplicate group in current_df
    valid_df = ranked_df.filter(f.col("_row_num") == 1).drop("_row_num")

    # Send all following occurrences of the duplicated key to rejected_df
    rejected_df = (ranked_df.filter(f.col("_row_num") > 1).drop("_row_num")
        .withColumn("Reject_rule", f.lit(rule_name))
        .withColumn("Reject_reason", f.lit(rule_reason))
        .withColumn("Rejected_at", f.current_timestamp())
    )

    return valid_df, rejected_df

# COMMAND ----------

# MAGIC %md
# MAGIC 1. Validate: Duplicate Site_id

# COMMAND ----------

current_df, rejected_duplicate_sites_df = (
    apply_duplicates_validation(
        df=current_df,
        partition_cols=["site_id"],
        order_col="ingested_at",
        rule_name="S01",
        rule_reason="Duplicate site_id found. Keeping earliest ingested record."
    )
)
all_rejected_df.append(rejected_duplicate_sites_df)


# COMMAND ----------

current_df.display()

# COMMAND ----------

# MAGIC %md
# MAGIC S01: Validated Site_id (unique, required and pattern like S001...)

# COMMAND ----------

condition= (
    f.col("site_id").isNotNull() &
    f.col("site_id").cast("string").rlike("^S[0-9]{3}$")
    )
rule_name= "S01"
rule_reason= "site_id must be non-null and match pattern S###"

current_df, rejected_not_null_df= apply_validation(current_df, condition, rule_name, rule_reason)
all_rejected_df.append(rejected_not_null_df)

# COMMAND ----------

# MAGIC %md
# MAGIC %md
# MAGIC S03: Validated country is in given List
# MAGIC

# COMMAND ----------

country_list=[ 'India', 'Germany', 'United States', 'UK', 'Brazil', 'Spain', 'Poland', 'Japan']
country_condition =(f.col("country").cast("string").isin(country_list))
country_rule_name= "S03"
country_rule_reason= "country must be one of India, Germany, United States, UK, Brazil, Spain, Poland, Japan"

current_df, rejected_country_df= apply_validation(current_df, country_condition, country_rule_name, country_rule_reason)
current_df.display()
all_rejected_df.append(rejected_country_df)

# COMMAND ----------

# MAGIC %md
# MAGIC S02: Validated Sitename and city is Not Null

# COMMAND ----------

city_and_site_name_condition= (f.col("city").isNotNull()) & (f.col("site_name").isNotNull())
city_and_site_name_rule_name= "S02"
city_and_site_name_rule_reason= "Site_name or city value is null"

current_df, rejected_city_and_sitename_df= apply_validation(current_df, city_and_site_name_condition, city_and_site_name_rule_name, city_and_site_name_rule_reason)

all_rejected_df.append(rejected_city_and_sitename_df)
rejected_city_and_sitename_df.display()

# COMMAND ----------

# MAGIC %md
# MAGIC S04: Validated Site Type from the given list ["Clinic", "Hospital", "Academic Center"]

# COMMAND ----------

site_type_condition= f.col("site_type").isin(["Clinic", "Hospital", "Academic Center"])
site_type_rule_name= "S04"
site_type_rule_reason= "site_type must be one of the following: Clinic, Hospital, University"

current_df, rejected_site_type_df= apply_validation(current_df, site_type_condition, site_type_rule_name, site_type_rule_reason)

all_rejected_df.append(rejected_site_type_df)
rejected_site_type_df.display()

# COMMAND ----------

# MAGIC %md
# MAGIC S05: validated Activation_date column

# COMMAND ----------

activation_date_parsed = f.try_to_date(f.col("activation_date"), "yyyy-MM-dd")

activation_condition = ( f.col("activation_date").isNotNull() & activation_date_parsed.isNotNull() & (activation_date_parsed >= f.lit("2025-01-01").cast("date")) & (activation_date_parsed <= f.lit("2026-03-31").cast("date")))                   

activation_rule_name= "S05"
activation_rule_reason= "activation_date must be non-null and greater than 2025-01-01 and less than 2026-03-01"

current_df, rejected_activation_df= apply_validation(current_df, activation_condition, activation_rule_name, activation_rule_reason)

all_rejected_df.append(rejected_activation_df)
rejected_activation_df.display()

# COMMAND ----------

# MAGIC %md
# MAGIC S06: target_enrollment is a whole number from 20 to 300 

# COMMAND ----------

target_enrollment_condition = (f.col("target_enrollment").cast("long") >= 20) & (f.col("target_enrollment").cast("long") <= 300) & (f.col("target_enrollment").isNotNull())

target_enrollment_rule_name= "S06"
target_enrollment_rule_reason= "target_enrollment must be non-null and between 20 and 300"

current_df, rejected_target_enrollment_df= apply_validation(current_df, target_enrollment_condition, target_enrollment_rule_name, target_enrollment_rule_reason)

all_rejected_df.append(rejected_target_enrollment_df)
rejected_target_enrollment_df.display()


# COMMAND ----------

# MAGIC %md
# MAGIC S07: status is Active or Closed

# COMMAND ----------

status_condition = f.col("status").isin(["Active", "Closed"]) & (f.col("status").isNotNull())
status_rule_name= "S07"
status_rule_reason= "status must be one of the following: active, closed"

current_df, rejected_status_df= apply_validation(current_df, status_condition, status_rule_name, status_rule_reason)

all_rejected_df.append(rejected_status_df)
rejected_status_df.display()

# COMMAND ----------

current_df.display()

# COMMAND ----------

current_df.write.format("delta").mode("overwrite").saveAsTable("SETP_catalog.silver.validated_sites")

# COMMAND ----------

rejected_df = reduce(
    lambda left_df, right_df: left_df.unionByName(
        right_df,
        allowMissingColumns=True
    ),
    all_rejected_df
)

rejected_df.write.format("delta").mode("overwrite").option("mergeSchema", "true").saveAsTable("SETP_catalog.silver.quarantine_sites")



# COMMAND ----------

rejected_df.orderBy('site_id').display()

# COMMAND ----------

current_df.display()

# COMMAND ----------

dbutils.notebook.exit("Success: All Validation for Sites-Delta-Table passed")