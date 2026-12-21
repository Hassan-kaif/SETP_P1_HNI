# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
bronze_study_info= spark.table("SETP_catalog.bronze.study_info")

# COMMAND ----------

bronze_study_info.display()

# COMMAND ----------

# MAGIC %md
# MAGIC T01: Exactly one row and no null columns otherwise Stop the job with an error

# COMMAND ----------

#Exactly one row and no null columns or Stop the job with an error
current_df= bronze_study_info

null_condition = current_df.filter(current_df.study_id.isNull() | current_df.study_name.isNull() | current_df.phase.isNull() | current_df.start_date.isNull() | current_df.planned_end_date.isNull() | current_df.total_target_enrollment.isNull())

if null_condition.count() > 0:
  raise Exception("Null values found in the dataframe")
elif current_df.count() != 1:
    raise Exception("More than one row found in the dataframe")
else:
  print("No null values found in the dataframe")


# COMMAND ----------

# MAGIC %md
# MAGIC T02: planned_end_date is after start_date

# COMMAND ----------

planned_date_condition = current_df.filter(current_df.start_date > current_df.planned_end_date)

if planned_date_condition.count() > 0:
  raise ValueError("planned_end_date is after start_date")
else:
  print("planned_end_date is after start_date")

# COMMAND ----------

# MAGIC %md
# MAGIC T-03 study_info total_target_enrollment equals the sum of valid site targets
# MAGIC
# MAGIC Log a warning; do not reject
# MAGIC

# COMMAND ----------

#total_target_enrollment equals the sum of valid site targets otherwise Log a warning; do not reject
import logging
import pyspark.sql.functions as f

valid_sites = spark.table("SETP_catalog.silver.validated_sites")
valid_sites_target = valid_sites.agg(f.sum("target_enrollment").alias("sum_targets")).collect()[0]["sum_targets"] or 0
total_enrollment= current_df.select("total_target_enrollment").first()[0] or 0

if total_enrollment != valid_sites_target:
  logging.warning("total_target_enrollment does not equal the sum of valid site targets")
else:
  print("Total target enrollment is validated and matches the sum of valid site ")

# COMMAND ----------

current_df.write.mode("overwrite").format('delta').saveAsTable("SETP_catalog.silver.validated_study_info")

# COMMAND ----------

current_df.display()

# COMMAND ----------

dbutils.notebook.exit("Study_info Validated Successfully")
