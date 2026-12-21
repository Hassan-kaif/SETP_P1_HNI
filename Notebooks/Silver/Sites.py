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

def apply_validation(df, rules):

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

current_df = bronze_sites
validation_rules = []   

# COMMAND ----------

# MAGIC %md
# MAGIC 1. Validate: Duplicate Site_id

# COMMAND ----------

# S01: duplicate site_id - keep the earliest ingested record per site_id & every later occurrence of the same site_id fails this rule.
window_spec = (window.Window.partitionBy("site_id")
               .orderBy(f.col("ingested_at").asc(), f.monotonically_increasing_id().asc()))
current_df = current_df.withColumn("_row_num", f.row_number().over(window_spec))

validation_rules.append({
    "rule_name": "S-01",
    "rule_reason": "Duplicate site_id found. Keeping earliest ingested record.",
    "condition": f.col("_row_num") == 1
})


# COMMAND ----------

current_df.display()

# COMMAND ----------

# MAGIC %md
# MAGIC S01: Validated Site_id (unique, required and pattern like S001...)

# COMMAND ----------

# S01: site_id is non-null and matches the pattern S###
validation_rules.append({
    "rule_name": "S-01",
    "rule_reason": "site_id must be non-null and match pattern S###",
    "condition": (f.col("site_id").isNotNull() &
                  f.col("site_id").cast("string").rlike("^S[0-9]{3}$"))
})

# COMMAND ----------

# MAGIC %md
# MAGIC %md
# MAGIC S03: Validated country is in given List
# MAGIC

# COMMAND ----------

# S03: country is in the allowed list
country_list = ['India', 'Germany', 'United States', 'UK', 'Brazil', 'Spain', 'Poland', 'Japan']

validation_rules.append({
    "rule_name": "S-03",
    "rule_reason": "country must be one of India, Germany, United States, UK, Brazil, Spain, Poland, Japan",
    "condition": f.col("country").cast("string").isin(country_list)
})

# COMMAND ----------

# MAGIC %md
# MAGIC S02: Validated Sitename and city is Not Null

# COMMAND ----------

# S02: site_name and city are not null
validation_rules.append({
    "rule_name": "S-02",
    "rule_reason": "Site_name or city value is null",
    "condition": f.col("city").isNotNull() & f.col("site_name").isNotNull()
})

# COMMAND ----------

# MAGIC %md
# MAGIC S04: Validated Site Type from the given list ["Clinic", "Hospital", "Academic Center"]

# COMMAND ----------

# S04: site_type is in the allowed list
validation_rules.append({
    "rule_name": "S-04",
    "rule_reason": "site_type must be one of the following: Clinic, Hospital, Academic Center",
    "condition": f.col("site_type").isin(["Clinic", "Hospital", "Academic Center"])
})

# COMMAND ----------

# MAGIC %md
# MAGIC S05: validated Activation_date column

# COMMAND ----------

# S05: activation_date parses as yyyy-MM-dd and falls between 2025-01-01 and 2026-03-31
activation_date_parsed = f.try_to_date(f.col("activation_date"), "yyyy-MM-dd")

validation_rules.append({
    "rule_name": "S-05",
    "rule_reason": "activation_date must be non-null, a valid yyyy-MM-dd date and between 2025-01-01 and 2026-03-31",
    "condition": (f.col("activation_date").isNotNull() &
                  activation_date_parsed.isNotNull() &
                  (activation_date_parsed >= f.lit("2025-01-01").cast("date")) &
                  (activation_date_parsed <= f.lit("2026-03-31").cast("date")))
})

# COMMAND ----------

# MAGIC %md
# MAGIC S06: target_enrollment is a whole number from 20 to 300 

# COMMAND ----------

# S06: target_enrollment is a whole number between 20 and 300
validation_rules.append({
    "rule_name": "S-06",
    "rule_reason": "target_enrollment must be non-null and between 20 and 300",
    "condition": (f.col("target_enrollment").isNotNull() &
                  (f.col("target_enrollment").cast("long") >= 20) &
                  (f.col("target_enrollment").cast("long") <= 300))
})


# COMMAND ----------

# MAGIC %md
# MAGIC S07: status is Active or Closed

# COMMAND ----------

# S07: status is Active or Closed
validation_rules.append({
    "rule_name": "S-07",
    "rule_reason": "status must be one of the following: Active, Closed",
    "condition": f.col("status").isNotNull() & f.col("status").isin(["Active", "Closed"])
})

# COMMAND ----------

# Evaluate ALL rules against EVERY row in ONE pass:
# a row failing several rules gets all of them in Reject_rule, e.g. "S01,S03,S06"
current_df, rejected_df = apply_validation(current_df, validation_rules)

current_df = current_df.drop("_row_num")
rejected_df = rejected_df.drop("_row_num")

current_df.display()

# COMMAND ----------

current_df.write.format("delta").mode("overwrite").saveAsTable("SETP_catalog.silver.validated_sites")

# COMMAND ----------

rejected_df.write.format("delta").mode("overwrite").option("mergeSchema", "true").saveAsTable("SETP_catalog.silver.quarantine_sites")



# COMMAND ----------

rejected_df.orderBy('site_id').display()

# COMMAND ----------

current_df.display()

# COMMAND ----------

dbutils.notebook.exit("Success: All Validation for Sites-Delta-Table passed")
