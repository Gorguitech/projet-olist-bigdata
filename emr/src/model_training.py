from pyspark.ml.classification import LogisticRegression, RandomForestClassifier

def train_logistic_regression(train):
    return LogisticRegression(featuresCol="features", labelCol="label", weightCol="class_weight",
        maxIter=100, regParam=0.05, elasticNetParam=0.0, threshold=0.5).fit(train)

def train_random_forest(train):
    return RandomForestClassifier(featuresCol="features", labelCol="label", weightCol="class_weight",
        numTrees=120, maxDepth=8, maxBins=64, featureSubsetStrategy="sqrt", seed=42).fit(train)

def train_distributed_xgboost(train, num_workers=2):
    try:
        from xgboost.spark import SparkXGBClassifier
    except Exception as exc:
        raise RuntimeError("SparkXGBClassifier indisponible : vérifier XGBoost sur driver et workers.") from exc
    estimator = SparkXGBClassifier(
        features_col="features", label_col="label", prediction_col="prediction",
        probability_col="probability", raw_prediction_col="rawPrediction",
        weight_col="class_weight", num_workers=num_workers, max_depth=6,
        n_estimators=120, learning_rate=0.08, subsample=0.85,
        tree_method="hist", reg_lambda=1.0, random_state=42)
    return estimator.fit(train)

def train_all_models(train, xgb_workers=2):
    models = {}
    print("\n========== REGRESSION LOGISTIQUE ==========")
    models["logistic_regression"] = train_logistic_regression(train)
    print("\n========== RANDOM FOREST ==========")
    models["random_forest"] = train_random_forest(train)
    print("\n========== XGBOOST DISTRIBUE ==========")
    models["xgboost"] = train_distributed_xgboost(train, num_workers=xgb_workers)
    return models
