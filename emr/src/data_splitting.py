from pyspark.sql import DataFrame
from pyspark.sql import functions as F

def chronological_split(features: DataFrame, train_ratio: float = 0.70, validation_ratio: float = 0.15):
    """Sépare chronologiquement sans répartir un timestamp identique entre ensembles."""
    if train_ratio <= 0 or validation_ratio <= 0 or train_ratio + validation_ratio >= 1:
        raise ValueError("Ratios invalides.")
    required = {"order_id", "approval_timestamp", "is_delayed"}
    missing = required - set(features.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")

    data = (features
        .filter(F.col("approval_timestamp").isNotNull())
        .withColumn("_approval_epoch", F.col("approval_timestamp").cast("long"))
        .cache())
    total = data.count()
    if total < 3:
        raise ValueError("Pas assez de commandes.")

    # approxQuantile exige une colonne numérique. Le cast epoch conserve
    # les secondes du timestamp et garde les dates identiques ensemble.
    cuts = data.approxQuantile("_approval_epoch", [train_ratio, train_ratio + validation_ratio], 0.0)
    if len(cuts) != 2:
        raise ValueError("Impossible de calculer les seuils temporels.")

    train = data.filter(F.col("_approval_epoch") <= F.lit(cuts[0])).drop("_approval_epoch")
    validation = data.filter(
        (F.col("_approval_epoch") > F.lit(cuts[0])) &
        (F.col("_approval_epoch") <= F.lit(cuts[1]))
    ).drop("_approval_epoch")
    test = data.filter(F.col("_approval_epoch") > F.lit(cuts[1])).drop("_approval_epoch")

    counts = [train.count(), validation.count(), test.count()]
    if min(counts) == 0:
        data.unpersist()
        raise ValueError(f"Un ensemble est vide après découpage : {counts}")

    max_train = train.agg(F.max("approval_timestamp")).first()[0]
    min_val = validation.agg(F.min("approval_timestamp")).first()[0]
    max_val = validation.agg(F.max("approval_timestamp")).first()[0]
    min_test = test.agg(F.min("approval_timestamp")).first()[0]
    if not (max_train < min_val and max_val < min_test):
        data.unpersist()
        raise AssertionError("Chevauchement temporel détecté.")

    print("\\n========== DECOUPAGE CHRONOLOGIQUE ==========")
    print(f"Total : {total}")
    print(f"Train : {counts[0]} ({counts[0]/total:.2%})")
    print(f"Validation : {counts[1]} ({counts[1]/total:.2%})")
    print(f"Test : {counts[2]} ({counts[2]/total:.2%})")
    print(f"Fin Train : {max_train} | Début Validation : {min_val}")
    print(f"Fin Validation : {max_val} | Début Test : {min_test}")
    data.unpersist()
    return train, validation, test
