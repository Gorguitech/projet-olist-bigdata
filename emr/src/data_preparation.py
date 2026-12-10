from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F


def load_olist_data(
    spark: SparkSession,
    input_path: str
) -> dict[str, DataFrame]:
    """
    Charge les fichiers CSV du dataset Olist depuis S3.
    """

    files = {
        "orders": "olist_orders_dataset.csv",
        "customers": "olist_customers_dataset.csv",
        "items": "olist_order_items_dataset.csv",
        "payments": "olist_order_payments_dataset.csv",
        "reviews": "olist_order_reviews_dataset.csv",
        "products": "olist_products_dataset.csv",
        "sellers": "olist_sellers_dataset.csv",
        "geolocation": "olist_geolocation_dataset.csv",
        "categories": "product_category_name_translation.csv",
    }

    data = {}

    for name, filename in files.items():
        path = f"{input_path.rstrip('/')}/{filename}"

        data[name] = (
            spark.read
            .option("header", True)
            .option("inferSchema", True)
            .option("mode", "PERMISSIVE")
            .csv(path)
        )

        print(f"{name}: {data[name].count()} lignes")

    return data


def build_delivery_target(
    orders: DataFrame
) -> DataFrame:
    """
    Construit is_delayed pour les commandes livrées
    disposant des deux dates nécessaires.

    Une livraison est en retard si son jour calendaire
    est strictement postérieur au jour estimé.
    """

    required_columns = [
        "order_id",
        "order_status",
        "order_approved_at",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]

    missing = [
        column for column in required_columns
        if column not in orders.columns
    ]

    if missing:
        raise ValueError(
            f"Colonnes manquantes dans orders : {missing}"
        )

    labeled_orders = (
        orders
        .filter(F.col("order_status") == "delivered")
        .filter(F.col("order_approved_at").isNotNull())
        .filter(F.col("order_delivered_customer_date").isNotNull())
        .filter(F.col("order_estimated_delivery_date").isNotNull())
        .withColumn(
            "approval_timestamp",
            F.to_timestamp("order_approved_at")
        )
        .withColumn(
            "actual_delivery_date",
            F.to_date("order_delivered_customer_date")
        )
        .withColumn(
            "estimated_delivery_date",
            F.to_date("order_estimated_delivery_date")
        )
        .filter(F.col("approval_timestamp").isNotNull())
        .filter(F.col("actual_delivery_date").isNotNull())
        .filter(F.col("estimated_delivery_date").isNotNull())
        .withColumn(
            "is_delayed",
            (
                F.col("actual_delivery_date")
                > F.col("estimated_delivery_date")
            ).cast("integer")
        )
    )

    return labeled_orders


def prepare_olist_dataset(
    spark: SparkSession,
    input_path: str
) -> DataFrame:
    """
    Charge les données Olist et prépare le dataset
    de commandes étiquetées.
    """

    data = load_olist_data(spark, input_path)

    orders = data["orders"]

    dataset = build_delivery_target(orders)

    print("Nombre de commandes étiquetées :", dataset.count())

    print("Répartition de la cible :")

    (
        dataset
        .groupBy("is_delayed")
        .count()
        .orderBy("is_delayed")
        .show()
    )

    return dataset