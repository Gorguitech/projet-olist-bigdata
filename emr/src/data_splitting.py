from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window


def chronological_split(
    features: DataFrame,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
):
    """
    Découpe les commandes chronologiquement en trois ensembles :
    train, validation et test.

    Les commandes les plus anciennes sont utilisées pour le train.
    Les commandes suivantes pour la validation.
    Les commandes les plus récentes pour le test.
    """

    if train_ratio <= 0 or validation_ratio <= 0:
        raise ValueError("Les proportions doivent être positives.")

    if train_ratio + validation_ratio >= 1:
        raise ValueError(
            "La somme train_ratio + validation_ratio doit être inférieure à 1."
        )

    required_columns = {
        "order_id",
        "approval_timestamp",
        "is_delayed",
    }

    missing = required_columns - set(features.columns)

    if missing:
        raise ValueError(f"Colonnes manquantes : {missing}")

    # Vérifier les dates d'approbation
    null_dates = features.filter(
        F.col("approval_timestamp").isNull()
    ).count()

    if null_dates > 0:
        raise ValueError(
            f"{null_dates} commandes ont une date d'approbation absente."
        )

    total = features.count()

    if total < 3:
        raise ValueError("Pas assez de commandes pour effectuer le découpage.")

    # Calculer les positions des frontières
    train_end = int(total * train_ratio)
    validation_end = int(total * (train_ratio + validation_ratio))

    # Ordre chronologique déterministe :
    # order_id départage les commandes ayant la même date.
    ordering = Window.orderBy(
        F.col("approval_timestamp").asc(),
        F.col("order_id").asc()
    )

    indexed = features.withColumn(
        "_row_number",
        F.row_number().over(ordering)
    )

    # Construire les trois ensembles
    train = (
        indexed
        .filter(F.col("_row_number") <= train_end)
        .drop("_row_number")
    )

    validation = (
        indexed
        .filter(
            (F.col("_row_number") > train_end)
            & (F.col("_row_number") <= validation_end)
        )
        .drop("_row_number")
    )

    test = (
        indexed
        .filter(F.col("_row_number") > validation_end)
        .drop("_row_number")
    )

    print("\n========== DECOUPAGE CHRONOLOGIQUE ==========")
    print(f"Total : {total}")
    print(f"Train : {train.count()}")
    print(f"Validation : {validation.count()}")
    print(f"Test : {test.count()}")

    return train, validation, test