"""Entraîne le modèle, puis écrit model.joblib et sa fiche info.json."""
import json
import os
from pathlib import Path

import joblib

from src.modele import charger, construire, decouper, evaluer

C = 0.1

X, y = charger()
X_tr, X_te, y_tr, y_te = decouper(X, y)
model = construire(C).fit(X_tr, y_tr)

# version et commit : donnés par GitHub Actions, sinon « local »
info = {
    "version": os.environ.get("VERSION", "local"),
    "commit": os.environ.get("GITHUB_SHA", "local")[:7],
    "C": C,
    **evaluer(model, X_te, y_te),
}
Path("models").mkdir(exist_ok=True)
joblib.dump(model, "models/model.joblib")
Path("models/info.json").write_text(json.dumps(info, indent=4))
print(info)
