
"""
Producteur Kafka pour le projet Olist Big Data.

Lit les commandes Olist depuis un CSV et publie progressivement
des événements JSON dans un topic Kafka.
"""

import csv
import json
import logging
import os
import sys
import time
from pathlib import Path
from datetime import datetime, timezone

from dotenv import load_dotenv
from kafka import KafkaProducer
from kafka.errors import KafkaError


# --------------------------------------------------
# 1. Configuration générale
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "olist"
    / "olist_orders_dataset.csv"
)

KAFKA_BOOTSTRAP_SERVERS = os.getenv(
    "KAFKA_BOOTSTRAP_SERVERS",
    "localhost:29092"
)

KAFKA_TOPIC = os.getenv(
    "KAFKA_TOPIC",
    "olist-orders"
)

KAFKA_CLIENT_ID = os.getenv(
    "KAFKA_CLIENT_ID",
    "olist-python-producer"
)

PRODUCER_DELAY_SECONDS = float(
    os.getenv("PRODUCER_DELAY_SECONDS", "0.1")
)

PRODUCER_LIMIT = int(
    os.getenv("PRODUCER_LIMIT", "20")
)


# --------------------------------------------------
# 2. Journalisation
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# 3. Transformation d'une commande en événement
# --------------------------------------------------

def build_order_event(row: dict) -> dict:
    """
    Transforme une ligne CSV en événement JSON.

    On conserve uniquement les informations disponibles
    au moment de l'approbation de la commande.
    """

    return {
        "event_id": row["order_id"],
        "event_type": "order_approved",
        "event_timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "order_id": row["order_id"],
        "customer_id": row["customer_id"],
        "order_status": row["order_status"],

        "order_purchase_timestamp":
            row["order_purchase_timestamp"],

        "order_approved_at":
            row["order_approved_at"]
    }


# --------------------------------------------------
# 4. Création du producteur Kafka
# --------------------------------------------------

def create_producer() -> KafkaProducer:

    logger.info(
        "Connexion à Kafka : %s",
        KAFKA_BOOTSTRAP_SERVERS
    )

    return KafkaProducer(
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS.split(","),
        client_id=KAFKA_CLIENT_ID,

        value_serializer=lambda value: json.dumps(
            value,
            ensure_ascii=False
        ).encode("utf-8"),

        key_serializer=lambda key: key.encode("utf-8"),

        acks="all",
        retries=5,
        max_in_flight_requests_per_connection=1
    )


# --------------------------------------------------
# 5. Publication des événements
# --------------------------------------------------

def publish_orders():

    if not DATA_FILE.exists():
        logger.error("Dataset introuvable : %s", DATA_FILE)
        sys.exit(1)

    producer = create_producer()

    sent_count = 0
    skipped_count = 0

    try:

        with DATA_FILE.open(
            mode="r",
            encoding="utf-8"
        ) as csv_file:

            reader = csv.DictReader(csv_file)

            for row in reader:

                if PRODUCER_LIMIT > 0 and sent_count >= PRODUCER_LIMIT:
                    break

                # Une commande non approuvée n'est pas publiée.
                if not row.get("order_approved_at"):
                    skipped_count += 1
                    continue

                event = build_order_event(row)

                try:

                    future = producer.send(
                        KAFKA_TOPIC,
                        key=event["order_id"],
                        value=event
                    )

                    metadata = future.get(timeout=30)

                    sent_count += 1

                    logger.info(
                        "Commande publiée : %s | partition=%s | offset=%s",
                        event["order_id"],
                        metadata.partition,
                        metadata.offset
                    )

                    time.sleep(PRODUCER_DELAY_SECONDS)

                except KafkaError:
                    logger.exception(
                        "Échec de publication de la commande %s",
                        event["order_id"]
                    )
                    raise

        producer.flush()

        logger.info("--------------------------------")
        logger.info("Publication terminée.")
        logger.info("Événements envoyés : %s", sent_count)
        logger.info("Commandes ignorées : %s", skipped_count)
        logger.info("--------------------------------")

    finally:
        producer.close()


# --------------------------------------------------
# 6. Point d'entrée du programme
# --------------------------------------------------

if __name__ == "__main__":

    try:
        publish_orders()

    except KeyboardInterrupt:
        logger.warning("Arrêt demandé par l'utilisateur.")

    except Exception:
        logger.exception("Erreur pendant l'exécution du producteur.")
        sys.exit(1)
