# Projet Olist - Big Data

Projet académique de traitement temps réel et prédiction du retard de livraison sur les données e-commerce Olist.

Repository : https://github.com/Gorguitech/projet-olist-bigdata

Rapport : [Rapport_Big_Data_Olist_UADB.pdf](Rapport_Big_Data_Olist_UADB.pdf)

## Architecture

- Apache Kafka 4.2.2 en mode KRaft pour la publication des événements.
- Apache Spark 3.5.8 Structured Streaming pour la lecture, le traitement et l'écriture des données.
- Docker Compose avec Kafka, Spark Master, deux Spark Workers et JupyterLab.
- Amazon S3 pour le stockage des données et des résultats.
- Amazon EMR `emr-7.14.0` pour l'entraînement distribué.
- Régression logistique, Random Forest et XGBoost Spark pour la prédiction.

## Prérequis

- Docker Desktop avec Docker Compose.
- Python 3.11.
- AWS CLI configuré pour les opérations S3 et EMR.
- Compte AWS avec autorisations S3 et EMR.
- Un accès Kaggle pour télécharger automatiquement les données Olist.

Versions principales du projet :

| Composant | Version |
|---|---|
| Java | 17 |
| Scala | 2.12 |
| Spark | 3.5.8 |
| Kafka | 4.2.2 |
| Python local/Spark | 3.11 |
| XGBoost | 3.2.0 |
| EMR | emr-7.14.0 |

## Structure du dépôt

```text
producer/            Producteur Python Kafka
notebooks/           Notebook Spark Structured Streaming
docker/spark/        Image Docker personnalisée Spark/Jupyter
emr/src/             Préparation, features, modèles et évaluation
emr/main.py          Application Spark principale pour EMR
emr/*.json           Configuration du cluster et des steps EMR
emr/bootstrap_xgboost.sh
docs/captures/       Preuves d'exécution
Rapport_Big_Data_Olist_UADB.pdf
```

## 1. Installation locale

```bash
git clone https://github.com/Gorguitech/projet-olist-bigdata.git
cd projet-olist-bigdata

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
```

Dans `.env`, remplacer au minimum `JUPYTER_TOKEN` par un secret local. Ne jamais placer de clés AWS ou secrets dans ce fichier versionné.

## 2. Téléchargement des données

```bash
python scripts/download_olist.py
```

Les fichiers attendus sont placés dans `data/raw/olist/`. Si le téléchargement Kaggle échoue, téléchargez manuellement l'archive Olist depuis Kaggle et décompressez son contenu dans ce dossier.

Ne commitez pas les données, même si elles existent déjà localement : `data/raw/olist/` est exclu du dépôt par `.gitignore`.

## 3. Démarrage de Docker

```bash
docker compose build
docker compose up -d
docker compose ps
```

Services disponibles :

| Service | Adresse |
|---|---|
| Kafka | `localhost:29092` |
| Spark Master | `localhost:7077` |
| Interface Spark | `http://localhost:18080` |
| Worker 1 | `http://localhost:18081` |
| Worker 2 | `http://localhost:18082` |
| JupyterLab | `http://localhost:18888` |

Ouvrir JupyterLab avec le jeton configuré dans `JUPYTER_TOKEN`.

## 4. Création du topic Kafka

Créer le topic sans avoir de création automatique :

```bash
docker exec olist-kafka /opt/kafka/bin/kafka-topics.sh \
  --bootstrap-server localhost:9092 \
  --create \
  --topic olist-orders \
  --partitions 3 \
  --replication-factor 1
```

Vérifier le topic :

```bash
docker exec olist-kafka /opt/kafka/bin/kafka-topics.sh \
  --bootstrap-server localhost:9092 \
  --describe \
  --topic olist-orders
```

## 5. Publication des événements

Depuis l'environnement Python local :

```bash
source .venv/bin/activate
python producer/olist_producer.py
```

Le producteur lit `olist_orders_dataset.csv`, conserve les commandes approuvées et publie jusqu'à 20 événements par défaut. Les paramètres sont configurables dans `.env` :

```text
KAFKA_BOOTSTRAP_SERVERS=localhost:29092
KAFKA_TOPIC=olist-orders
PRODUCER_DELAY_SECONDS=0.1
PRODUCER_LIMIT=20
```

Pour publier un autre nombre d'événements :

```bash
PRODUCER_LIMIT=100 python producer/olist_producer.py
```

## 6. Structured Streaming dans Jupyter

Ouvrir [notebooks/01_kafka_spark_streaming.ipynb](notebooks/01_kafka_spark_streaming.ipynb) dans JupyterLab.

Le notebook :

1. se connecte au topic `olist-orders` ;
2. lit les clés et valeurs JSON avec Spark Kafka connector ;
3. décode les champs de la commande ;
4. utilise `availableNow=True` pour traiter les événements disponibles ;
5. écrit la sortie en Parquet ;
6. conserve un checkpoint sur le volume Docker.

Emplacements persistants dans les conteneurs :

```text
notebooks : /workspace/notebooks
data     : /workspace/data
checkpoint : /workspace/data/checkpoints/orders_stream
sortie   : /workspace/data/streaming/orders
```

Le dossier `data/checkpoints/` permet de reprendre un flux avec le même `checkpointLocation`. Ne supprimez pas le checkpoint si vous voulez tester la reprise après redémarrage.

Tester Kafka depuis le conteneur Jupyter :

```bash
docker exec olist-kafka /opt/kafka/bin/kafka-console-consumer.sh \
  --bootstrap-server localhost:9092 \
  --topic olist-orders \
  --from-beginning
```

## 7. Arrêt et reprise locale

Arrêter les conteneurs sans supprimer les données :

```bash
docker compose stop
```

Redémarrer :

```bash
docker compose start
```

Relancer toute la pile :

```bash
docker compose down
docker compose up -d
```

`docker compose down` conserve les volumes nommés. Pour supprimer explicitement le stockage Kafka persistant :

```bash
docker compose down -v
```

Cette dernière commande est destructive et supprime les données Kafka.

## 8. Pipeline de machine learning sur EMR

L'application principale est [emr/main.py](emr/main.py). Elle enchaîne :

1. préparation des données ;
2. calcul des features ;
3. découpage chronologique ;
4. prétraitement ajusté sur l'ensemble d'entraînement ;
5. entraînement Logistic Regression, Random Forest et XGBoost ;
6. sélection sur Validation ;
7. évaluation finale sur Test ;
8. sauvegarde des modèles, métriques et prédictions dans S3.

Les étapes sont décrites dans [emr/src/model_training.py](emr/src/model_training.py).

### Configuration AWS

Configurer les identifiants locaux sans les écrire dans le dépôt :

```bash
aws configure
aws sts get-caller-identity
```

Le rôle EC2 utilisé par les nœuds EMR doit au minimum pouvoir lire les données et écrire les modèles, métriques, prédictions et logs dans le bucket S3.

Le bucket utilisé lors des validations documentées avait le format :

```text
s3://olist-bigdata-253388242919-eu-north-1/
```

Remplacer ce bucket par votre propre bucket dans les fichiers JSON EMR, les scripts et les commandes.

### Chargement des données brutes dans S3

```bash
export OLIST_BUCKET="s3://VOTRE-BUCKET"

aws s3 sync data/raw/olist/ \
  "${OLIST_BUCKET}/data/raw/olist/" \
  --exclude "*.DS_Store"
```

### Chargement de l'application EMR

Depuis la racine du dépôt :

```bash
zip -r emr_application.zip emr/

aws s3 cp emr_application.zip \
  "${OLIST_BUCKET}/application/olist/emr_application.zip"

aws s3 cp emr/main.py \
  "${OLIST_BUCKET}/application/olist/main.py"

aws s3 cp emr/bootstrap_xgboost.sh \
  "${OLIST_BUCKET}/application/olist/bootstrap_xgboost.sh"
```

Le bootstrap [emr/bootstrap_xgboost.sh](emr/bootstrap_xgboost.sh) installe XGBoost 3.2.0 dans l'environnement utilisé par Spark.

### Création du cluster

Les configurations prêtes à adapter sont disponibles dans [emr/cluster-config.json](emr/cluster-config.json), [emr/instance-groups.json](emr/instance-groups.json) et [emr/steps.json](emr/steps.json).

Créer un cluster avec les configurations locales :

```bash
aws emr create-cluster \
  --region eu-north-1 \
  --cli-input-json file://emr/cluster-config.json
```

Cette configuration utilise :

- un nœud maître `m5.large` ou `m5.xlarge` selon le fichier choisi ;
- deux nœuds cœur `m5.xlarge` ;
- deux workers Spark pour XGBoost ;
- Spark uniquement ;
- suppression automatique du cluster à la fin du step.

Ajouter un step à un cluster existant :

```bash
aws emr add-steps \
  --region eu-north-1 \
  --cluster-id <J-XXXXXXXX> \
  --steps file://emr/steps.json
```

Suivre l'état :

```bash
aws emr describe-cluster --cluster-id <J-XXXXXXXX>

aws emr list-steps \
  --cluster-id <J-XXXXXXXX> \
  --step-states PENDING RUNNING COMPLETED FAILED CANCELLED
```

Le cluster documenté dans le rapport était `j-01115253KMR8UMPXVCHH`, avec le step `Olist-ML-Pipeline` en état `COMPLETED`. Ces identifiants correspondent à une exécution déjà réalisée, pas à une valeur utilisable pour un nouveau lancement.

### Exécution locale hors EMR

Depuis la machine contenant les données locales :

```bash
cd emr
spark-submit main.py \
  --input-path ../data/raw/olist \
  --output-path ../data/results \
  --xgb-workers 2
```

Cette commande est principalement destinée à tester la logique avec Spark local.

### Exécution directement sur EMR

Le step EMR équivaut à :

```bash
spark-submit \
  --deploy-mode cluster \
  --conf spark.dynamicAllocation.enabled=false \
  --conf spark.executor.instances=2 \
  --conf spark.executor.cores=2 \
  --conf spark.executor.memory=5g \
  --conf spark.executor.memoryOverhead=1g \
  --conf spark.driver.memory=3g \
  --conf spark.driver.memoryOverhead=1g \
  --conf spark.pyspark.python=/opt/xgboost-venv/bin/python \
  --conf spark.pyspark.driver.python=/opt/xgboost-venv/bin/python \
  --py-files s3://VOTRE-BUCKET/application/olist/emr_application.zip \
  s3://VOTRE-BUCKET/application/olist/main.py \
  --input-path s3://VOTRE-BUCKET/data/raw/olist \
  --output-path s3://VOTRE-BUCKET/results \
  --xgb-workers 2
```

## 9. Résultats S3

Chaque exécution crée un chemin basé sur un horodatage UTC :

```text
s3://VOTRE-BUCKET/results/run_id=YYYYMMDDTHHMMSSZ/
```

Contenu attendu :

```text
preprocessing_model/       Pipeline ajusté sur Train
models/logistic_regression/
models/random_forest/
models/xgboost/
metrics/validation/        Métriques des trois modèles
metrics/test/              Résultats du meilleur modèle
predictions/test/          Prédictions sur le jeu Test étiqueté
metrics/validation_comparison/
```

Lister les résultats :

```bash
aws s3 ls "${OLIST_BUCKET}/results/" --recursive
```

Télécharger les sorties utiles :

```bash
aws s3 sync "${OLIST_BUCKET}/results/" data/results/
```

Les logs EMR sont disponibles sous :

```text
s3://VOTRE-BUCKET/logs/
```

## 10. Tests

Depuis la racine du dépôt :

```bash
pytest -q emr/tests
```

Les tests couvrent notamment :

- découpage chronologique ;
- feature engineering ;
- préparation des données ;
- prétraitement ;
- entraînement sur données synthétiques ;
- pipeline sur données Olist réelles ;
- présence de XGBoost.

## 11. Nettoyage AWS

Lancer un step sur un cluster temporaire `KeepJobFlowAliveWhenNoSteps=false` permet généralement au cluster de se terminer après le step.

Pour une exécution interactive ou un cluster restant actif :

```bash
aws emr terminate-clusters \
  --region eu-north-1 \
  --cluster-ids <J-XXXXXXXX>
```

Ne supprimez pas les données S3 tant que les preuves du rapport ou de la soutenance ne sont plus nécessaires.

Supprimer uniquement les données temporaires locales explicitement identifiées :

```bash
rm -r data/streaming
rm -r data/checkpoints
rm -r data/results
```

## 12. Livrables et état actuel

Le dépôt fournit :

- Docker Compose et Dockerfiles ;
- producteur Kafka ;
- notebook Structured Streaming ;
- application EMR autonome ;
- notebook et scripts d'expérimentation ;
- rapport PDF ;
- captures d'exécution ;
- configurations AWS reproductibles.

Points encore à compléter pour une conformité maximale au sujet :

- démontrer systématiquement plusieurs configurations d'hyperparamètres par modèle ;
- produire un ensemble de commandes nouvelles sans étiquette ;
- écrire explicitement `order_id`, `prediction` et éventuellement `probability_delay` pour le scoring ;
- démontrer le transfert des données préparées Kafka vers S3 puis vers EMR ;
- documenter un test de reprise après arrêt/restart du flux avec le même checkpoint.
