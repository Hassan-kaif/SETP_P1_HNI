# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC ## Silver: Validate site_interventions_table 

# COMMAND ----------

import pyspark.sql.functions as f
from pyspark.sql.window import Window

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

bronze_site_interventions= spark.table("SETP_catalog.bronze.site_intervention")
curren_df= bronze_site_interventions
rejected_df= spark.createDataFrame([], schema=curren_df.schema).withColumns(
        {
        "Reject_rule": f.lit(""),
        "Reject_reason": f.lit(""),
        "Rejected_at": f.lit(f.current_timestamp())
        }
    )

# COMMAND ----------

# MAGIC %md
# MAGIC I01- intervention_id not null, matches I plus 4 digits,
# MAGIC unique
# MAGIC
# MAGIC Reject; keep first

# COMMAND ----------

#unique logic - keep first occurrence (earliest ingested), reject following duplicates
w_i01= Window.partitionBy("intervention_id").orderBy(f.col("ingested_at").asc_nulls_last())
df_with_rank= curren_df.withColumn("_rank", f.row_number().over(w_i01))

#other logic
i01_condition= (f.col("intervention_id").isNotNull()) & ( f.col("intervention_id").rlike("^I[0-9]{4}$")) & (f.col("_rank")==1)

#pass df_with_rank
curren_df, i01_rejected= apply_transformation(df_with_rank, i01_condition, "I01", "Invalid intervention_id (Null or duplicate id or invalid format)")

#drop rank before union
curren_df= curren_df.drop("_rank")
i01_rejected= i01_rejected.drop("_rank")

rejected_df= rejected_df.unionByName(i01_rejected)
rejected_df.display()

# COMMAND ----------

# MAGIC %md
# MAGIC I02- site_id exists in the valid sites 
# MAGIC
# MAGIC Reject (orphan)

# COMMAND ----------

valid_sites= spark.table("SETP_catalog.silver.validated_sites")
valid_ids= [row.site_id for row in valid_sites.select("site_id").collect()]

i02_condition= f.col('site_id').isin(valid_ids)
curren_df, i02_rejected= apply_transformation(curren_df, i02_condition, "I02", "Invalid site_id (doesn't exists in sites-table)")

rejected_df= rejected_df.unionByName(i02_rejected)
rejected_df.orderBy("site_id").display()

# COMMAND ----------

# MAGIC %md
# MAGIC I03- action_type in the allowed list 
# MAGIC
# MAGIC Reject the row

# COMMAND ----------

allowed_list=['Patient Outreach', 'CRA Visit', 'Protocol Training']
i03_condition= f.col('action_type').isin(allowed_list)
curren_df, i03_rejected= apply_transformation(curren_df, i03_condition, "I03", "Invalid action_type (not in the given list).")
rejected_df=rejected_df.unionByName(i03_rejected)
rejected_df.display()

# COMMAND ----------

# MAGIC %md
# MAGIC I04- cost_usd is a whole number from 500 to 5000 
# MAGIC
# MAGIC Reject the row

# COMMAND ----------

i04_condition= (f.col('cost_usd')>=500 ) & (f.col('cost_usd')<5001) & (f.col('cost_usd').cast("int")==f.col('cost_usd'))
curren_df, i04_rejected= apply_transformation(curren_df, i04_condition, "I04", "Invalid cost_usd (not between 500 and 5000 or not an integer).")
rejected_df=rejected_df.unionByName(i04_rejected)
rejected_df.display()

# COMMAND ----------

# MAGIC %md
# MAGIC I05: duration_days is a whole number from 1 to 30 
# MAGIC
# MAGIC Reject the row
# MAGIC

# COMMAND ----------

i05_condition= (f.col('duration_days')>=1) & (f.col('duration_days')<=30) & (f.col('duration_days').cast("int")==f.col('duration_days'))
curren_df, i05_rejected= apply_transformation(curren_df, i05_condition, "I05", "Invalid duration_days (not between 1 and 30 or not an integer).")
rejected_df=rejected_df.unionByName(i05_rejected)
rejected_df.display()

# COMMAND ----------

# MAGIC %md
# MAGIC I06- month is valid and not before the site activation
# MAGIC month
# MAGIC
# MAGIC Reject the row
# MAGIC

# COMMAND ----------

curren_df= curren_df.drop("activation_date").join(valid_sites.select("site_id", "activation_date"), on='site_id', how='left')

i06_condition= (f.try_to_date(f.col('month'), f.lit('yyyy-MM')) >= f.trunc(f.try_to_date(f.col("activation_date"), f.lit('yyyy-MM-dd')), 'MM')) & (f.col('month').rlike(r"^\d{4}-(0[1-9]|1[0-2])$"))

curren_df, i06_rejected= apply_transformation(curren_df, i06_condition, "I06", "Invalid month (before activation_date).")

curren_df= curren_df.drop("activation_date")
i06_rejected= i06_rejected.drop("activation_date")
rejected_df=rejected_df.unionByName(i06_rejected)
rejected_df.display()

# COMMAND ----------

# MAGIC %md
# MAGIC I07- (site_id, month) is unique 
# MAGIC
# MAGIC Reject; keep first

# COMMAND ----------

#unique (site_id, month) logic - keep first (earliest ingested, then lowest intervention_id)
w_i07= Window.partitionBy("site_id", "month").orderBy(f.col("ingested_at").asc_nulls_last(), f.col("intervention_id").asc_nulls_last())
df_with_rank= curren_df.withColumn("_rank", f.row_number().over(w_i07))

i07_condition= (f.col("_rank")==1)

curren_df, i07_rejected= apply_transformation(df_with_rank, i07_condition, "I07", "Duplicate (site_id, month) combination.")

#drop rank before union
curren_df= curren_df.drop("_rank")
i07_rejected= i07_rejected.drop("_rank")

rejected_df= rejected_df.unionByName(i07_rejected)
rejected_df.display()

# COMMAND ----------

# MAGIC %md
# MAGIC Export Tables to Silver container

# COMMAND ----------

rejected_df.drop('ingested_at', 'source_file')
rejected_df.write.mode('overwrite').format('delta').saveAsTable('SETP_catalog.silver.quarantine_site_interventions')


curren_df.write.mode('overwrite').format('delta').saveAsTable('SETP_catalog.silver.validated_site_interventions')

# COMMAND ----------

curren_df.orderBy('site_id').display()

# COMMAND ----------

rejected_df.orderBy('site_id').display()

# COMMAND ----------

dbutils.notebook.exit("Site intervention table is validated successfully")

# COMMAND ----------

