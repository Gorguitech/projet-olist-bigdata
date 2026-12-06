# Pipeline Machine Learning Olist sur EMR

Les CSV d'entrée sont lus depuis `s3://olist-bigdata-253388242919-eu-north-1/data/raw/olist`.
Les sorties sont écrites sous `s3://olist-bigdata-253388242919-eu-north-1/results/run_id=<UTC>`.

## Dépendances
Installer XGBoost 3.2.0 sur le driver et les nœuds workers EMR avant `spark-submit`.
Le runtime EMR fournit Spark/PySpark : ne pas installer une version PySpark pip concurrente.
Le rôle IAM doit permettre la lecture et l'écriture sur le bucket S3.

## Exécution
Depuis le dossier `emr/` :
```bash
spark-submit main.py \
  --input-path s3://olist-bigdata-253388242919-eu-north-1/data/raw/olist \
  --output-path s3://olist-bigdata-253388242919-eu-north-1/results \
  --xgb-workers 2
```

## Sorties
- `preprocessing_model/` : pipeline de prétraitement ajusté sur Train.
- `models/` : trois modèles entraînés.
- `metrics/validation/` : métriques utilisées pour choisir le modèle.
- `metrics/test/` : métriques finales du modèle retenu.
- `metrics/validation_comparison/` : tableau comparatif Parquet.
- `predictions/test/` : prédictions du jeu Test.

## Méthodologie
Le découpage est chronologique et garde les timestamps identiques dans le même ensemble.
Le prétraitement et les poids de classes sont ajustés uniquement sur Train.
Les modèles sont comparés sur Validation ; le meilleur F1 de la classe retardée est retenu,
avec PR-AUC comme critère de départage. Test n'est évalué qu'après la sélection.

## Point à documenter
Il faut justifier que les informations articles, vendeurs et prix retenues comme features
sont effectivement disponibles au moment de l'approbation dans le scénario métier.
