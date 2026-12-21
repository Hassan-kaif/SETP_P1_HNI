# Databricks notebook source
# MAGIC %sql
# MAGIC use catalog setp_catalog;
# MAGIC use schema bronze;

# COMMAND ----------

import base64
import requests
import os
import pandas as pd 
from pyspark.sql import functions as F

# COMMAND ----------

dbutils.widgets.text("Sites_FileName", "sites.csv")
sites_path=dbutils.widgets.get("Sites_FileName")

dbutils.widgets.text("monthly_enrollment_FileName", "monthly_enrollment.csv")
monthly_enrollment_path=dbutils.widgets.get("monthly_enrollment_FileName")

dbutils.widgets.text("site_interventions_FileName", "site_interventions.csv")
site_interventions_path=dbutils.widgets.get("site_interventions_FileName")

dbutils.widgets.text("study_info_FileName", "study_info.csv")
study_info_path=dbutils.widgets.get("study_info_FileName")

# COMMAND ----------

# file_paths=["sites.csv",'monthly_enrollment.csv', "site_interventions.csv", "study_info.csv"]

base_url="https://raw.githubusercontent.com/Hassan-kaif/SETP_P1_HNI/main/data/"

headers={ 'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_10_1) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/39.0.2171.95 Safari/537.36'}

# COMMAND ----------

def load_files_from_github(filename):
    file_path= base_url+filename
    response= requests.get(file_path, headers=headers)
    response.raise_for_status()
    file_contents= response.text
    return file_contents        

# COMMAND ----------

df_sites=load_files_from_github(sites_path)
df_monthly_enrollment=load_files_from_github(monthly_enrollment_path)
df_site_intervention=load_files_from_github(site_interventions_path)
df_study_info=load_files_from_github(study_info_path)


# COMMAND ----------

from io import StringIO

log_errors= []

def log_row_as_error(row):
    log_errors.append(row)
    return None

# COMMAND ----------

# MAGIC %md
# MAGIC Pandas dataframe - Runs on single machine RAM - so, OOM Errors may occur 

# COMMAND ----------

df_sites=pd.read_csv(StringIO(df_sites), sep=",", on_bad_lines=log_row_as_error, engine="python")

df_monthly_enrollment=pd.read_csv(StringIO(df_monthly_enrollment), sep=",", on_bad_lines=log_row_as_error, engine="python")

df_site_intervention=pd.read_csv(StringIO(df_site_intervention), sep=",", on_bad_lines=log_row_as_error, engine="python")

df_study_info=pd.read_csv(StringIO(df_study_info), sep=",", on_bad_lines=log_row_as_error, engine="python")

# COMMAND ----------

# MAGIC %md
# MAGIC Spark Distributed Dataframe

# COMMAND ----------

df_sites= spark.createDataFrame(df_sites)
df_monthly_enrollment= spark.createDataFrame(df_monthly_enrollment)
df_site_intervention= spark.createDataFrame(df_site_intervention)
df_study_info= spark.createDataFrame(df_study_info)

# COMMAND ----------

def add_timestamp_sourcefile(df, source_file):
    return df.select("*", 
                     F.lit(source_file).alias("source_file"), 
                     F.current_timestamp().alias("ingested_at"))


# COMMAND ----------

df_sites=add_timestamp_sourcefile(df_sites, sites_path)
df_monthly_enrollment=add_timestamp_sourcefile(df_monthly_enrollment, monthly_enrollment_path)
df_site_intervention=add_timestamp_sourcefile(df_site_intervention, site_interventions_path)
df_study_info=add_timestamp_sourcefile(df_study_info, study_info_path)

# COMMAND ----------

df_sites.head()

# COMMAND ----------

df_monthly_enrollment.head()

# COMMAND ----------

df_site_intervention.head()

# COMMAND ----------

df_study_info.head()

# COMMAND ----------

print(df_sites.columns)
print(df_monthly_enrollment.columns)
print(df_site_intervention.columns)
print(df_study_info.columns)

# COMMAND ----------

# MAGIC %md
# MAGIC ###  Logged Errors during Ingestion from github repo

# COMMAND ----------

print(log_errors)

# COMMAND ----------

# MAGIC %md
# MAGIC Export Bronze layer tables

# COMMAND ----------

df_sites.write.format("delta").mode("overwrite").option("mergeSchema", "true").saveAsTable("setp_catalog.bronze.sites")

df_monthly_enrollment.write.format("delta").mode("overwrite").option("mergeSchema", "true").saveAsTable("setp_catalog.bronze.monthly_enrollment")

df_site_intervention.write.format("delta").mode("overwrite").option("mergeSchema", "true").saveAsTable("setp_catalog.bronze.site_intervention")

df_study_info.write.format("delta").mode("overwrite").option("mergeSchema", "true").saveAsTable("setp_catalog.bronze.study_info")

# COMMAND ----------

import pandas as pd


def profile_dataframe(df: pd.DataFrame) -> pd.DataFrame:
  total_rows = len(df)
  rows = []

  for col in df.columns:
    s = df[col]
    null_count = int(s.isna().sum())
    distinct_count = int(s.nunique(dropna=True))

    try:
      min_val = s.min(skipna=True)
    except TypeError:
      min_val = None

    try:
      max_val = s.max(skipna=True)
    except TypeError:
      max_val = None

    rows.append({
        "column": col,
        "dtype": str(s.dtype),
        "row_count": total_rows,
        "null_count": null_count,
        "null_pct": round((null_count / total_rows) * 100, 2) if total_rows else 0.0,
        "distinct_count": distinct_count,
        "min": min_val,
        "max": max_val,
    })

  return pd.DataFrame(rows)

# COMMAND ----------

sites_summary= profile_dataframe(df_sites.toPandas())
display(sites_summary)

# COMMAND ----------

monthly_enrollment_summary= profile_dataframe(df_monthly_enrollment.toPandas())
display(monthly_enrollment_summary)

# COMMAND ----------

site_intervention_summary= profile_dataframe(df_site_intervention.toPandas())
display(site_intervention_summary)

# COMMAND ----------

study_info_summary= profile_dataframe(df_study_info.toPandas())
display(study_info_summary)

# COMMAND ----------

dbutils.notebook.exit("Bronze Layer Proccessed Successfully")

# COMMAND ----------

# MAGIC %md
# MAGIC Rough **executions**

# COMMAND ----------

# try:
#     res= requests.get("https://raw.githubusercontent.com/Hassan-kaif/SETP_P1_HNI/main/data/sites.csv", headers={ 'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_10_1) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/39.0.2171.95 Safari/537.36'})
#     res.raise_for_status()
#     print(res.text)
# except requests.exceptions.ConnectionError as e:
#     print(f"Connection failed: {e}")


# COMMAND ----------

dbutils.fs.ls("/Volumes/workspace/default/bronze_container")