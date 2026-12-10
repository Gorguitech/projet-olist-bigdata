import sys

# Permet à Python de trouver le package src
sys.path.insert(0, "/workspace/emr")

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from src.feature_engineering import build_order_features


def main():

    # --------------------------------------------------
    # 1. Initialisation de Spark
    # --------------------------------------------------

    spark = (
        SparkSession.builder
        .appName("OlistFeatureEngineeringTest")
        .master("spark://spark-master:7077")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    print("\n========== TEST FEATURE ENGINEERING ==========\n")

    # --------------------------------------------------
    # 2. Création des commandes de test
    # --------------------------------------------------

    labeled_orders = spark.createDataFrame(
        [
            (
                "order_001",
                "customer_001",
                "2026-01-01 09:00:00",
                "2026-01-01 10:30:00",
                1
            ),
            (
                "order_002",
                "customer_002",
                "2026-01-02 13:00:00",
                "2026-01-02 14:00:00",
                0
            ),
        ],
        [
            "order_id",
            "customer_id",
            "order_purchase_timestamp",
            "approval_timestamp",
            "is_delayed"
        ]
    )

    labeled_orders = (
        labeled_orders
        .withColumn(
            "approval_timestamp",
            F.to_timestamp("approval_timestamp")
        )
        .withColumn(
            "order_purchase_timestamp",
            F.to_timestamp("order_purchase_timestamp")
        )
    )

    # --------------------------------------------------
    # 3. Création des données associées
    # --------------------------------------------------

    data = {

        "items": spark.createDataFrame(
            [
                ("order_001", "product_001", "seller_001", 100.0, 10.0),
                ("order_001", "product_002", "seller_002", 50.0, 5.0),
                ("order_002", "product_003", "seller_001", 80.0, 8.0),
            ],
            [
                "order_id",
                "product_id",
                "seller_id",
                "price",
                "freight_value"
            ]
        ),

        "products": spark.createDataFrame(
            [
                ("product_001", "electronics"),
                ("product_002", "electronics"),
                ("product_003", "books"),
            ],
            [
                "product_id",
                "product_category_name"
            ]
        ),

        "sellers": spark.createDataFrame(
            [
                ("seller_001", "SP"),
                ("seller_002", "RJ"),
            ],
            [
                "seller_id",
                "seller_state"
            ]
        ),

        "customers": spark.createDataFrame(
            [
                ("customer_001", "SP"),
                ("customer_002", "BA"),
            ],
            [
                "customer_id",
                "customer_state"
            ]
        ),
    }

    # --------------------------------------------------
    # 4. Exécution du Feature Engineering
    # --------------------------------------------------

    print("Construction des variables explicatives...\n")

    result = build_order_features(
        data,
        labeled_orders
    )

    result.show(truncate=False)

    # --------------------------------------------------
    # 5. Vérification des colonnes attendues
    # --------------------------------------------------

    expected_columns = {
        "order_id",
        "approval_timestamp",
        "is_delayed",
        "approval_hour",
        "approval_day_of_week",
        "approval_month",
        "purchase_to_approval_minutes",
        "customer_state",
        "item_count",
        "seller_count",
        "product_category_count",
        "seller_state_count",
        "items_total_price",
        "total_freight_value",
    }

    missing_columns = expected_columns - set(result.columns)

    assert not missing_columns, (
        f"Colonnes manquantes : {missing_columns}"
    )

    print("SUCCÈS : toutes les colonnes attendues sont présentes.")

    # --------------------------------------------------
    # 6. Vérification du nombre de commandes
    # --------------------------------------------------

    assert result.count() == 2, (
        "Le nombre de commandes obtenu est incorrect."
    )

    print("SUCCÈS : les deux commandes sont présentes.")

    # --------------------------------------------------
    # 7. Vérification des agrégations
    # --------------------------------------------------

    rows = {
        row["order_id"]: row.asDict()
        for row in result.collect()
    }

    # Commande 001
    order_001 = rows["order_001"]

    assert order_001["item_count"] == 2
    assert order_001["seller_count"] == 2
    assert order_001["items_total_price"] == 150.0
    assert order_001["total_freight_value"] == 15.0
    assert order_001["product_category_count"] == 1
    assert order_001["seller_state_count"] == 2
    assert order_001["customer_state"] == "SP"
    assert order_001["is_delayed"] == 1
    assert order_001["approval_hour"] == 10

    # Commande 002
    order_002 = rows["order_002"]

    assert order_002["item_count"] == 1
    assert order_002["seller_count"] == 1
    assert order_002["items_total_price"] == 80.0
    assert order_002["total_freight_value"] == 8.0
    assert order_002["product_category_count"] == 1
    assert order_002["seller_state_count"] == 1
    assert order_002["customer_state"] == "BA"
    assert order_002["is_delayed"] == 0
    assert order_002["approval_hour"] == 14

    print("SUCCÈS : les agrégations et variables temporelles sont correctes.")

    # --------------------------------------------------
    # 8. Vérification de la fuite de données
    # --------------------------------------------------

    forbidden_columns = {
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
        "order_status",
        "order_delivered_carrier_date",
    }

    leaked_columns = forbidden_columns.intersection(
        set(result.columns)
    )

    assert not leaked_columns, (
        f"Fuite de données détectée : {leaked_columns}"
    )

    print("SUCCÈS : aucune colonne interdite n'est présente.")

    # --------------------------------------------------
    # 9. Résultat final
    # --------------------------------------------------

    print("\n==============================================")
    print("SUCCÈS : LES TESTS DE FEATURE ENGINEERING SONT VALIDÉS.")
    print("==============================================\n")

    spark.stop()


if __name__ == "__main__":
    main()