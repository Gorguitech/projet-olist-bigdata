from pyspark.ml.evaluation import BinaryClassificationEvaluator

def evaluate_model(model, dataset, model_name):
    predictions = model.transform(dataset).cache()
    counts = {(int(r["label"]), int(r["prediction"])): int(r["count"])
              for r in predictions.groupBy("label", "prediction").count().collect()}
    tn, fp = counts.get((0, 0), 0), counts.get((0, 1), 0)
    fn, tp = counts.get((1, 0), 0), counts.get((1, 1), 0)
    total = tn + fp + fn + tp
    accuracy = (tn + tp) / total if total else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    roc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC").evaluate(predictions)
    pr = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR").evaluate(predictions)
    metrics = {"model": model_name, "accuracy": float(accuracy), "precision_delayed": float(precision),
        "recall_delayed": float(recall), "f1_delayed": float(f1), "roc_auc": float(roc),
        "pr_auc": float(pr), "tn": tn, "fp": fp, "fn": fn, "tp": tp, "n": total}
    print(f"\n========== {model_name} ==========")
    for k in ("accuracy", "precision_delayed", "recall_delayed", "f1_delayed", "roc_auc", "pr_auc"):
        print(f"{k}: {metrics[k]:.4f}")
    print(f"Matrice TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    output_columns = ["label", "prediction", "probability"]
    if "order_id" in predictions.columns:
        output_columns.insert(0, "order_id")

    output = predictions.select(*output_columns)
    predictions.unpersist()
    return metrics, output

def evaluate_models(models, validation):
    return {name: evaluate_model(model, validation, name)[0] for name, model in models.items()}

def select_best_model(models, validation_metrics):
    best = max(validation_metrics, key=lambda n: (validation_metrics[n]["f1_delayed"], validation_metrics[n]["pr_auc"]))
    print(f"\nModèle sélectionné sur validation : {best}")
    return best, models[best]
