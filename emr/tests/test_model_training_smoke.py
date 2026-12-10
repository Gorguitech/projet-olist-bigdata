from pyspark.sql import SparkSession
from pyspark.ml.linalg import Vectors

from src.model_training import train_all_models
from src.evaluation import evaluate_models


def main():
    spark = (
        SparkSession.builder
        .appName("OlistModelTrainingSmokeTest")
        .master("spark://spark-master:7077")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    try:
        print("\n========== CREATION DU JEU SYNTHETIQUE ==========")

        rows = []
        for i in range(200):
            label = float(i % 2)
            features = Vectors.dense([
                float(i % 10),
                float(label * 5 + (i % 3)),
                float(i % 7),
                float(label * 3)
            ])
            rows.append((features, label, 1.0))

        data = spark.createDataFrame(
            rows,
            ["features", "label", "class_weight"]
        )

        train = data.limit(160)
        validation = data.subtract(train)

        print("Train :", train.count())
        print("Validation :", validation.count())

        print("\n========== ENTRAINEMENT DES MODELES ==========")
        models = train_all_models(train, xgb_workers=2)

        print("\n========== EVALUATION ==========")
        metrics = evaluate_models(models, validation)

        print("\n========== BILAN ==========")
        for name, result in metrics.items():
            print(
                name,
                "| F1 =", round(result["f1_delayed"], 4),
                "| PR-AUC =", round(result["pr_auc"], 4)
            )

        assert len(models) == 3
        assert len(metrics) == 3

        print("\nSUCCES : LES TROIS MODELES ONT ETE ENTRAINES ET EVALUÉS.")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
