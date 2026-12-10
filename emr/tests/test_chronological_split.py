import sys

sys.path.insert(0, "/workspace/emr")

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from src.data_preparation import (
    load_olist_data,
    build_delivery_target
)

from src.feature_engineering import build_order_features

from src.data_splitting import chronological_split


def main():

    spark = (
        SparkSession.builder
        .appName("OlistChronologicalSplitTest")
        .master("spark://spark-master:7077")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    input_path = "/workspace/data/raw/olist"

    print("\n========== TEST DU DECOUPAGE CHRONOLOGIQUE ==========\n")

    # 1. Charger les données
    data = load_olist_data(spark, input_path)

    # 2. Construire la cible
    labeled_orders = build_delivery_target(data["orders"])

    # 3. Construire les variables explicatives
    features = build_order_features(data, labeled_orders)

    # 4. Effectuer le découpage
    train, validation, test = chronological_split(features)

    # 5. Afficher les périodes couvertes
    for name, dataset in [
        ("TRAIN", train),
        ("VALIDATION", validation),
        ("TEST", test),
    ]:
        print(f"\n{name}")
        dataset.agg(
            F.min("approval_timestamp").alias("date_debut"),
            F.max("approval_timestamp").alias("date_fin"),
            F.count("*").alias("nombre_commandes")
        ).show(truncate=False)

    # 6. Vérifier les volumes
    total = features.count()

    assert train.count() + validation.count() + test.count() == total

    assert train.count() > 0
    assert validation.count() > 0
    assert test.count() > 0

    # 7. Vérifier la séparation chronologique
    train_max = train.agg(
        F.max("approval_timestamp")
    ).first()[0]

    validation_min = validation.agg(
        F.min("approval_timestamp")
    ).first()[0]

    validation_max = validation.agg(
        F.max("approval_timestamp")
    ).first()[0]

    test_min = test.agg(
        F.min("approval_timestamp")
    ).first()[0]

    assert train_max <= validation_min
    assert validation_max <= test_min

    # 8. Vérifier que les ensembles ne se chevauchent pas
    train_ids = train.select("order_id")
    validation_ids = validation.select("order_id")
    test_ids = test.select("order_id")

    assert train_ids.join(validation_ids, "order_id", "inner").count() == 0
    assert train_ids.join(test_ids, "order_id", "inner").count() == 0
    assert validation_ids.join(test_ids, "order_id", "inner").count() == 0

    print("\nSUCCÈS : découpage chronologique validé.")
    print("Les trois ensembles sont distincts et ordonnés dans le temps.")

    spark.stop()


if __name__ == "__main__":
    main()