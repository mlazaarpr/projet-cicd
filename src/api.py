"""L'API de production : sert le modèle déployé dans production/."""
import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODELE = joblib.load("production/model.joblib")
INFO = json.loads(Path("production/info.json").read_text())

app = FastAPI(title="Dépistage du cancer du sein")


class Patient(BaseModel):
    """Les 10 mesures moyennes d'un prélèvement."""
    rayon: float = Field(gt=0)
    texture: float = Field(gt=0)
    perimetre: float = Field(gt=0)
    aire: float = Field(gt=0)
    lissage: float = Field(gt=0)
    compacite: float = Field(gt=0)
    concavite: float = Field(ge=0)
    points_concaves: float = Field(ge=0)
    symetrie: float = Field(gt=0)
    dimension_fractale: float = Field(gt=0)


@app.get("/health")
def sante():
    """Le service répond-il ? Avec quel modèle livré ?"""
    return {"statut": "ok", **{k: INFO[k] for k in ["version", "commit"]}}


@app.post("/predict")
def predire(patient: Patient):
    """Probabilité que la tumeur soit maligne."""
    mesures = pd.DataFrame([patient.model_dump()])
    proba = float(MODELE.predict_proba(mesures)[0, 1])
    reponse = {"maligne": proba >= 0.5, "probabilite": round(proba, 4)}
    reponse["version"] = INFO["version"]
    return reponse
