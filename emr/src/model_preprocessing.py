from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    StringIndexer,
    OneHotEncoder,
    VectorAssembler,
    StandardScaler,
)


# Variables numériques disponibles au moment de la prédiction
NUMERIC_FEATURES = [
    "approval_hour",
    "approval_day_of_week",
    "approval_month",
    "purchase_to_approval_minutes",
    "item_count",
    "seller_count",
    "product_category_count",
    "seller_state_count",
    "items_total_price",
    "total_freight_value",
]

# Variable catégorielle
CATEGORICAL_FEATURES = ["customer_state"]

LABEL_COLUMN = "is_delayed"


def build_preprocessing_pipeline():
    """
    Construit le pipeline Spark ML de prétraitement.

    Le pipeline sera ajusté uniquement sur le jeu d'entraînement.
    """

    indexer = StringIndexer(
        inputCols=CATEGORICAL_FEATURES,
        outputCols=["customer_state_index"],
        handleInvalid="keep",
    )

    encoder = OneHotEncoder(
        inputCols=["customer_state_index"],
        outputCols=["customer_state_encoded"],
        handleInvalid="keep",
        dropLast=False,
    )

    assembler = VectorAssembler(
        inputCols=NUMERIC_FEATURES + ["customer_state_encoded"],
        outputCol="raw_features",
        handleInvalid="error",
    )

    scaler = StandardScaler(
        inputCol="raw_features",
        outputCol="features",
        withMean=False,
        withStd=True,
    )

    return Pipeline(stages=[
        indexer,
        encoder,
        assembler,
        scaler,
    ])


def prepare_labels(data: DataFrame) -> DataFrame:
    """
    Convertit la cible is_delayed en label de type double.
    """

    if LABEL_COLUMN not in data.columns:
        raise ValueError(f"Colonne cible absente : {LABEL_COLUMN}")

    return data.withColumn(
        "label",
        F.col(LABEL_COLUMN).cast("double")
    )


def add_class_weights(train: DataFrame) -> DataFrame:
    """
    Calcule les poids des classes à partir du jeu d'entraînement.

    Chaque classe reçoit un poids inversement proportionnel
    à son effectif.

    Les poids sont calculés uniquement sur train.
    """

    counts = {
        row["label"]: row["count"]
        for row in train.groupBy("label").count().collect()
    }

    if 0.0 not in counts or 1.0 not in counts:
        raise ValueError(
            "Le jeu d'entraînement doit contenir les deux classes 0 et 1."
        )

    total = sum(counts.values())
    number_of_classes = 2

    weight_0 = total / (number_of_classes * counts[0.0])
    weight_1 = total / (number_of_classes * counts[1.0])

    print("\n========== PONDERATION DES CLASSES ==========")
    print(f"Classe 0 : {counts[0.0]} commandes")
    print(f"Classe 1 : {counts[1.0]} commandes")
    print(f"Poids classe 0 : {weight_0:.4f}")
    print(f"Poids classe 1 : {weight_1:.4f}")

    return train.withColumn(
        "class_weight",
        F.when(F.col("label") == 1.0, F.lit(weight_1))
         .otherwise(F.lit(weight_0))
    )


def validate_model_columns(data: DataFrame):
    """
    Vérifie la présence des colonnes nécessaires au prétraitement.
    """

    required = (
        NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
        + [LABEL_COLUMN]
    )

    missing = set(required) - set(data.columns)

    if missing:
        raise ValueError(
            f"Colonnes nécessaires au modèle absentes : {missing}"
        )