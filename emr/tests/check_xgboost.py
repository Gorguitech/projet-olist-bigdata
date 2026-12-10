import sys

print("========== ENVIRONNEMENT DU DRIVER ==========")
print("Python :", sys.executable)

import pyspark
print("PySpark :", pyspark.__version__)

import xgboost
print("XGBoost :", xgboost.__version__)

from xgboost.spark import SparkXGBClassifier

print("SparkXGBClassifier : disponible")

from pyspark.sql import SparkSession


def check_worker(_):
    import sys
    import xgboost

    yield {
        "python": sys.executable,
        "xgboost": xgboost.__version__,
    }


spark = (
    SparkSession.builder
    .appName("OlistXGBoostCompatibilityCheck")
    .master("spark://spark-master:7077")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

print("\n========== VERIFICATION DES WORKERS ==========")

results = (
    spark.sparkContext
    .parallelize([1, 2], 2)
    .mapPartitions(check_worker)
    .collect()
)

for result in results:
    print("Python worker :", result["python"])
    print("XGBoost worker :", result["xgboost"])

print("\nSUCCÈS : XGBoost est accessible depuis Spark.")

spark.stop()