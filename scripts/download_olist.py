#!/usr/bin/env python3
"""Télécharge le dataset Olist (Kaggle) dans data/raw/olist/.

Usage (depuis la racine du dépôt) :
    python scripts/download_olist.py            # télécharge si nécessaire
    python scripts/download_olist.py --force    # recopie même si présent
    python scripts/download_olist.py --dest autre/dossier

Aucun identifiant n'est stocké dans le dépôt. Si Kaggle en demande,
voir la section « Données » du README (téléchargement manuel possible).
"""
import argparse
import shutil
import sys
from pathlib import Path

DATASET = "olistbr/brazilian-ecommerce"
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEST = REPO_ROOT / "data" / "raw" / "olist"

EXPECTED_FILES = [
    "olist_customers_dataset.csv",
    "olist_geolocation_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "product_category_name_translation.csv",
]


def missing_files(dest: Path) -> list[str]:
    return [f for f in EXPECTED_FILES if not (dest / f).is_file()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST,
                        help=f"dossier de destination (défaut : {DEFAULT_DEST})")
    parser.add_argument("--force", action="store_true",
                        help="recopier même si les fichiers existent déjà")
    args = parser.parse_args()
    dest: Path = args.dest

    if not args.force and not missing_files(dest):
        print(f"Déjà présent dans {dest} (utiliser --force pour recopier).")
        return 0

    try:
        import kagglehub
    except ImportError:
        print("kagglehub est absent : pip install -r requirements.txt",
              file=sys.stderr)
        return 1

    print(f"Téléchargement de {DATASET} ...")
    cache_path = Path(kagglehub.dataset_download(DATASET))
    print(f"Cache kagglehub : {cache_path}")

    dest.mkdir(parents=True, exist_ok=True)
    for csv in sorted(cache_path.rglob("*.csv")):
        shutil.copy2(csv, dest / csv.name)

    missing = missing_files(dest)
    if missing:
        print(f"Fichiers manquants : {missing}", file=sys.stderr)
        return 2

    print(f"OK : {len(EXPECTED_FILES)} fichiers dans {dest}")
    for f in EXPECTED_FILES:
        print(f"  {f}  ({(dest / f).stat().st_size:,} octets)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
