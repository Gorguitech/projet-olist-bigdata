# projet-olist-bigdata

## Prérequis
- Docker Desktop (version à documenter), Python 3 (pour les scripts hôte)

## Données (Olist)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_olist.py
```
Si Kaggle demande une authentification, téléchargez l'archive manuellement sur
https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce et décompressez-la
dans `data/raw/olist/`. Ne placez jamais d'identifiants dans le dépôt.