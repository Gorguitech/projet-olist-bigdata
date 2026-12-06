import sys

sys.path.insert(0, "/workspace/emr")

from pyspark.sql import SparkSession
from src.data_preparation import build_delivery_target


def main():
    spark = (
        SparkSession.builder
        .appName("Test-Data-Preparation")
        .master("spark://spark-master:7077")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    sample_data = [
        (
            "order_001", "delivered",
            "2017-01-01 10:00:00",
            "2017-01-10 12:00:00",
            "2017-01-08 00:00:00"
        ),
        (
            "order_002", "delivered",
            "2017-01-02 10:00:00",
            "2017-01-08 12:00:00",
            "2017-01-08 00:00:00"
        ),
        (
            "order_003", "delivered",
            "2017-01-03 10:00:00",
            "2017-01-07 12:00:00",
            "2017-01-08 00:00:00"
        ),
        (
            "order_004", "canceled",
            "2017-01-04 10:00:00",
            None,
            "2017-01-08 00:00:00"
        )
    ]

    columns = [
        "order_id",
        "order_status",
        "order_approved_at",
        "order_delivered_customer_date",
        "order_estimated_delivery_date"
    ]

    orders = spark.createDataFrame(sample_data, columns)

    result = build_delivery_target(orders)

    result.select(
        "order_id",
        "actual_delivery_date",
        "estimated_delivery_date",
        "is_delayed"
    ).show()

    actual = {
        row["order_id"]: row["is_delayed"]
        for row in result.select("order_id", "is_delayed").collect()
    }

    expected = {
        "order_001": 1,
        "order_002": 0,
        "order_003": 0
    }

    assert actual == expected, (
        f"Résultat incorrect : {actual}"
    )

    print("SUCCÈS : les tests de construction de la cible sont validés.")

    spark.stop()


if __name__ == "__main__":
    main()