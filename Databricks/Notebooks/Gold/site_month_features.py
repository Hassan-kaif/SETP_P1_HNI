# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC ### Gold table: site_month_features

# COMMAND ----------

from pyspark.sql import functions as f
from pyspark.sql.window import Window

# COMMAND ----------

# MAGIC %md
# MAGIC Load Tables from Silver Layer 

# COMMAND ----------

silver_sites=spark.read.table("setp_catalog.silver.validated_sites")
silver_enrollment=spark.read.table("setp_catalog.silver.validated_monthly_enrollment")
silver_interventions=spark.read.table("setp_catalog.silver.validated_site_interventions")
silver_study_info=spark.read.table("setp_catalog.silver.validated_study_info")

# COMMAND ----------

silver_sites.printSchema()
silver_enrollment.printSchema()
silver_interventions.printSchema()
silver_study_info.printSchema()

# COMMAND ----------

temp1=silver_sites.select('site_id', 'country', f.col('target_enrollment').cast('int').alias('target_enrollment'), f.col('activation_date').cast('date').alias('activation_date'))
temp2=silver_enrollment.select('site_id', 'month', 'screened', 'screen_failures', 'enrolled', 'dropouts', 'is_gap_filled')
site_month_features=temp1.join(temp2, on='site_id', how='left')
site_month_features.printSchema()

# COMMAND ----------

site_month_features= site_month_features.withColumns({
    'months_since_activation': f.months_between(f.to_date(f.col('month'), 'yyyy-MM'), f.to_date(f.col('activation_date'), 'yyyy-MM')).cast('int'),

    'lag_1': f.lag('enrolled').over(Window.partitionBy('site_id').orderBy('month')).cast('int'),
    'lag_2': f.lag('enrolled', 2).over(Window.partitionBy('site_id').orderBy('month')).cast('int'),
    'lag_3': f.lag('enrolled', 3).over(Window.partitionBy('site_id').orderBy('month')).cast('int'),

    'rolling_avg_3' : f.round(f.avg(f.col('enrolled')).over(Window.partitionBy('site_id').orderBy('month').rowsBetween(-2, 0)).cast('decimal(10,2)')),

    'month_of_year': f.month(f.to_date(f.col('month'), 'yyyy-MM')).cast('int'),

    'cumulative_enrolled': f.sum('enrolled').over(Window.partitionBy('site_id').orderBy('month').rowsBetween(Window.unboundedPreceding, Window.currentRow)).cast('int'),

    'remaining_to_target':  f.expr('case when target_enrollment is null then null else target_enrollment - cumulative_enrolled end').cast('int'),

    'next_month_enrolled': f.lead('enrolled').over(Window.partitionBy('site_id').orderBy('month')).cast('int')
})

# COMMAND ----------

site_month_features.drop('activation_date').display()

# COMMAND ----------

site_month_features.write.mode('overwrite').saveAsTable('setp_catalog.gold.site_month_features')

# COMMAND ----------

dbutils.notebook.exit("site_month_features table saved Successfully.")