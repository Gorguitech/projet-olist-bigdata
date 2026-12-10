#!/bin/bash
set -euo pipefail

echo "===== INSTALLATION XGBOOST EMR ====="

PYTHON=$(command -v python3.11 || true)

if [ -z "$PYTHON" ]; then
    echo "ERREUR : Python 3.11 introuvable"
    exit 1
fi

echo "Python utilisé : $PYTHON"
"$PYTHON" --version

VENV=/opt/xgboost-venv

sudo "$PYTHON" -m venv --system-site-packages "$VENV"

sudo "$VENV/bin/python" -m pip install --upgrade pip
sudo "$VENV/bin/python" -m pip install --no-cache-dir xgboost==3.2.0 scikit-learn==1.7.2

echo "===== VERIFICATION DES DEPENDANCES ====="

sudo "$VENV/bin/python" -c "
import xgboost
import sklearn

print('XGBoost :', xgboost.__version__)
print('Scikit-learn :', sklearn.__version__)
"

echo "===== BOOTSTRAP TERMINE ====="