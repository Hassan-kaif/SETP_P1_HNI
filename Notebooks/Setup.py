# Databricks notebook source
# MAGIC %sql
# MAGIC CREATE CATALOG IF NOT EXISTS SETP_catalog;
# MAGIC USE CATALOG SETP_catalog;
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC create schema if not exists SETP_catalog.bronze;
# MAGIC create schema if not exists SETP_catalog.silver;
# MAGIC create schema if not exists SETP_catalog.gold;
# MAGIC use schema bronze;

# COMMAND ----------

