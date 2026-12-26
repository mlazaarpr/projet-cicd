"""Le seuil de qualité : refuse un modèle qui manque trop de cancers."""
import json
import sys
from pathlib import Path

SEUIL = 0.90

info = json.loads(Path("models/info.json").read_text())
print(f"recall {info['recall']:.4f}, seuil {SEUIL:.2f}")
if info["recall"] < SEUIL:
    print("REFUSÉ : le modèle manque trop de tumeurs malignes")
    sys.exit(1)
print("ACCEPTÉ")
