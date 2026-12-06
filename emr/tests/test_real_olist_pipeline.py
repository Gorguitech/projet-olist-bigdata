import sys

sys.path.insert(0, "/workspace/emr")

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from src.data_preparation import (
    load_olist_data,
    build_delivery_target
)
from src.feature_engineering import build_order_features


def main():

    spark = (
        SparkSession.builder
        .appName("OlistRealDataPipelineTest")
        .master("spark://spark-master:7077")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    input_path = "/workspace/data/raw/olist"

    print("\n========== PIPELINE OLIST : DONNEES REELLES ==========\n")

    # 1. Chargement des neuf fichiers CSV
    print("1. Chargement des données Olist...")

    data = load_olist_data(spark, input_path)

    for name, dataframe in data.items():
        print(f"{name}: {dataframe.count()} lignes")

    # 2. Construction de la variable cible
    print("\n2. Construction de la cible is_delayed...")

    labeled_orders = build_delivery_target(data["orders"])

    target_count = labeled_orders.count()

    print(f"Commandes retenues : {target_count}")

    assert target_count > 0, "Aucune commande retenue."

    # Vérifier la distribution de la cible
    print("\nRépartition de is_delayed :")

    distribution = (
        labeled_orders
        .groupBy("is_delayed")
        .count()
        .orderBy("is_delayed")
    )

    distribution.show()

    # Vérifier que la cible contient uniquement 0 et 1
    invalid_targets = labeled_orders.filter(
        ~F.col("is_delayed").isin(0, 1)
    ).count()

    assert invalid_targets == 0, (
        "Des valeurs invalides existent dans is_delayed."
    )

    # 3. Construction des variables explicatives
    print("\n3. Construction des variables explicatives...")

    features = build_order_features(data, labeled_orders)

    feature_count = features.count()

    print(f"Commandes avec features : {feature_count}")
    print(f"Nombre de colonnes : {len(features.columns)}")

    features.printSchema()

    # 4. Vérification des colonnes attendues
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

    missing_columns = expected_columns - set(features.columns)

    assert not missing_columns, (
        f"Colonnes manquantes : {missing_columns}"
    )

    # 5. Vérification de l'absence de fuite de données
    forbidden_columns = {
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
        "order_status",
        "order_delivered_carrier_date",
    }

    leaked_columns = forbidden_columns.intersection(
        set(features.columns)
    )

    assert not leaked_columns, (
        f"Fuite de données détectée : {leaked_columns}"
    )

    # 6. Vérification des valeurs nulles
    print("\nValeurs nulles par colonne :")

    null_counts = features.select([
        F.count(
            F.when(F.col(column).isNull(), column)
        ).alias(column)
        for column in features.columns
    ])

    null_counts.show(truncate=False)

    # 7. Affichage d'un échantillon
    print("\nAperçu des variables explicatives :")

    features.show(10, truncate=False)

    # 8. Résumé final
    print("\n========== BILAN DU PIPELINE ==========")
    print(f"Commandes labellisées : {target_count}")
    print(f"Commandes avec features : {feature_count}")
    print(f"Nombre de variables : {len(features.columns)}")
    print("Cible is_delayed : validée")
    print("Colonnes interdites : absentes")
    print("\nSUCCÈS : PIPELINE OLIST EXECUTE SUR LES DONNEES REELLES.")

    spark.stop()


if __name__ == "__main__":
    main()