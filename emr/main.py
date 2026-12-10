import argparse, json
from datetime import datetime, timezone
from pyspark.sql import SparkSession
from src.data_preparation import prepare_olist_dataset, load_olist_data
from src.feature_engineering import build_order_features
from src.data_splitting import chronological_split
from src.model_preprocessing import add_class_weights, build_preprocessing_pipeline, prepare_labels, validate_model_columns
from src.model_training import train_all_models
from src.evaluation import evaluate_model, evaluate_models, select_best_model

def args():
    p = argparse.ArgumentParser()
    p.add_argument("--input-path", default="s3://olist-bigdata-253388242919-eu-north-1/data/raw/olist")
    p.add_argument("--output-path", default="s3://olist-bigdata-253388242919-eu-north-1/results")
    p.add_argument("--xgb-workers", type=int, default=2)
    return p.parse_args()

def write_json(spark, payload, path):
    spark.createDataFrame([(json.dumps(payload, ensure_ascii=False, default=str),)], ["value"]).coalesce(1).write.mode("overwrite").text(path)

def main():
    a = args()
    spark = SparkSession.builder.appName("OlistDeliveryDelayModelTraining").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = f"{a.output_path.rstrip('/')}/run_id={run_id}"
    try:
        print("\n========== 1. PREPARATION ==========")
        labeled = prepare_olist_dataset(spark, a.input_path)
        data = load_olist_data(spark, a.input_path)
        features = build_order_features(data, labeled).cache()
        print(f"Features : {features.count()}")
        validate_model_columns(features)

        print("\n========== 2. DECOUPAGE CHRONOLOGIQUE ==========")
        train_raw, val_raw, test_raw = chronological_split(features)
        train = prepare_labels(train_raw)
        val = prepare_labels(val_raw)
        test = prepare_labels(test_raw)

        print("\n========== 3. PRETRAITEMENT ==========")
        prep_model = build_preprocessing_pipeline().fit(train)
        train_ready = prep_model.transform(train)
        val_ready = prep_model.transform(val).cache()
        test_ready = prep_model.transform(test).cache()
        train_weighted = add_class_weights(train_ready).cache()

        print("\n========== 4. ENTRAINEMENT ==========")
        models = train_all_models(train_weighted, xgb_workers=a.xgb_workers)

        print("\n========== 5. VALIDATION ET SELECTION ==========")
        val_metrics = evaluate_models(models, val_ready)
        best_name, best_model = select_best_model(models, val_metrics)

        print("\n========== 6. TEST FINAL (UNE SEULE FOIS) ==========")
        test_metrics, test_predictions = evaluate_model(best_model, test_ready, best_name + "_test")

        print("\n========== 7. SAUVEGARDE S3 ==========")
        prep_model.write().overwrite().save(f"{root}/preprocessing_model")
        for name, model in models.items():
            model.write().overwrite().save(f"{root}/models/{name}")
        write_json(spark, {"run_id": run_id, "selected_model": best_name, "selection_metric": "f1_delayed; tie-break=pr_auc", "validation": val_metrics}, f"{root}/metrics/validation")
        write_json(spark, {"run_id": run_id, "selected_model": best_name, "test": test_metrics}, f"{root}/metrics/test")
        test_predictions.write.mode("overwrite").parquet(f"{root}/predictions/test")
        rows = [(n, m["accuracy"], m["precision_delayed"], m["recall_delayed"], m["f1_delayed"], m["roc_auc"], m["pr_auc"])
                for n, m in val_metrics.items()]
        spark.createDataFrame(rows, ["model", "accuracy", "precision_delayed", "recall_delayed", "f1_delayed", "roc_auc", "pr_auc"]).write.mode("overwrite").parquet(f"{root}/metrics/validation_comparison")
        print(f"\nSUCCES : pipeline terminé. Modèle={best_name}. Résultats={root}")
    finally:
        spark.stop()

if __name__ == "__main__":
    main()
