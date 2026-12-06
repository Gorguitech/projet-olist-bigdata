import sys

sys.path.insert(0, "/workspace/emr")

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from src.data_preparation import (
    load_olist_data,
    build_delivery_target,
)

from src.feature_engineering import build_order_features
from src.data_splitting import chronological_split

from src.model_preprocessing import (
    build_preprocessing_pipeline,
    prepare_labels,
    add_class_weights,
    validate_model_columns,
)


def main():

    spark = (
        SparkSession.builder
        .appName("OlistModelPreprocessingTest")
        .master("spark://spark-master:7077")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    input_path = "/workspace/data/raw/olist"

    print("\n========== TEST PREPROCESSING MACHINE LEARNING ==========\n")

    # 1. Chargement des données
    data = load_olist_data(spark, input_path)

    # 2. Construction de la cible
    labeled_orders = build_delivery_target(data["orders"])

    # 3. Construction des variables explicatives
    features = build_order_features(data, labeled_orders)

    # 4. Découpage chronologique
    train, validation, test = chronological_split(features)

    # Le jeu de test n'est pas utilisé dans cette étape.
    del test

    # 5. Vérification des colonnes
    validate_model_columns(train)

    # 6. Conversion de la cible
    train = prepare_labels(train)
    validation = prepare_labels(validation)

    # 7. Calcul des poids uniquement sur train
    train = add_class_weights(train)

    # 8. Construction du pipeline
    preprocessing_pipeline = build_preprocessing_pipeline()

    # Ajustement uniquement sur train
    print("\nAjustement du preprocessing sur train...")

    preprocessing_model = preprocessing_pipeline.fit(train)

    # Transformation des données
    train_prepared = preprocessing_model.transform(train)
    validation_prepared = preprocessing_model.transform(validation)

    # 9. Vérifications
    required_columns = {
        "label",
        "features",
        "class_weight",
    }

    missing_train = required_columns - set(train_prepared.columns)

    assert not missing_train, (
        f"Colonnes manquantes dans train : {missing_train}"
    )

    assert "features" in validation_prepared.columns
    assert "label" in validation_prepared.columns

    # Vérifier les valeurs de la cible
    invalid_labels = train_prepared.filter(
        ~F.col("label").isin(0.0, 1.0)
    ).count()

    assert invalid_labels == 0

    # Vérifier les poids
    invalid_weights = train_prepared.filter(
        F.col("class_weight").isNull()
        | (F.col("class_weight") <= 0)
    ).count()

    assert invalid_weights == 0

    # Vérifier les vecteurs de caractéristiques
    null_features = train_prepared.filter(
        F.col("features").isNull()
    ).count()

    assert null_features == 0

    # Afficher les résultats
    print("\nExemple de données préparées :")

    train_prepared.select(
        "label",
        "class_weight",
        "features"
    ).show(5, truncate=False)

    print("\nNombre de lignes train :", train_prepared.count())
    print("Nombre de lignes validation :", validation_prepared.count())

    print("\nSUCCÈS : PREPROCESSING MACHINE LEARNING VALIDÉ.")

    spark.stop()


if __name__ == "__main__":
    main()