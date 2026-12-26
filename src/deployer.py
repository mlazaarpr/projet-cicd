"""Déploie une version livrée : la télécharge depuis sa release GitHub."""
import json
import sys
from pathlib import Path

import joblib
import requests

DEPOT = "mlazaarpr/projet-cicd"

# la version à déployer est donnée au lancement, par exemple v1
VERSION = sys.argv[1]
URL = f"https://github.com/{DEPOT}/releases/download/{VERSION}"

fichiers = {}
for nom in ["model.joblib", "info.json"]:
    r = requests.get(f"{URL}/{nom}", timeout=30)
    r.raise_for_status()
    fichiers[nom] = r.content

# tout est téléchargé : on peut remplacer le modèle en production
Path("production").mkdir(exist_ok=True)
for nom, contenu in fichiers.items():
    Path("production", nom).write_bytes(contenu)
joblib.load("production/model.joblib")
info = json.loads(Path("production/info.json").read_text())
print(f"déployé : {info['version']}, commit {info['commit']}")
print(f"recall {info['recall']}, précision {info['precision']}")
