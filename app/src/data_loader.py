"""
setup guide 

pip install databricks-connect 
winget install databricks.databricksCLI 

databricks auth login https://dbc-b1d18403-ddc1.cloud.databricks.com --profile DEFAULT

python src/data_loader.py
"""

from databricks.connect import DatabricksSession

def load_table(table_path):
    spark_obj= DatabricksSession.builder.serverless(True).getOrCreate()

    df= spark_obj.read.table(table_path)
    pd_df= df.toPandas()
    pd_df.to_csv("../gold_table/site_month_features.csv")
    return df 
    # pd_df.to_parquet("site_month_features.parquet", index=False)

site_month_df = load_table("SETP_catalog.gold.site_month_features")