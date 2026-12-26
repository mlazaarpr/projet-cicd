"""Le modèle : données, découpage, pipeline et métriques."""
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# les 10 mesures moyennes du jeu, renommées en français
NOMS = {
    "mean radius": "rayon",
    "mean texture": "texture",
    "mean perimeter": "perimetre",
    "mean area": "aire",
    "mean smoothness": "lissage",
    "mean compactness": "compacite",
    "mean concavity": "concavite",
    "mean concave points": "points_concaves",
    "mean symmetry": "symetrie",
    "mean fractal dimension": "dimension_fractale",
}


def charger():
    """Renvoie X (10 mesures) et y (1 = tumeur maligne, 0 = bénigne)."""
    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    X = X[list(NOMS)].rename(columns=NOMS)
    return X, 1 - y


def decouper(X, y):
    """Découpe 80/20 en gardant la proportion de tumeurs malignes."""
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def construire(C):
    """Mise à l'échelle puis régression logistique, pas encore entraînée."""
    clf = LogisticRegression(C=C, max_iter=1000)
    return make_pipeline(StandardScaler(), clf)


def evaluer(model, X_te, y_te):
    """Les métriques sur le jeu de test, arrondies à 4 décimales."""
    pred = model.predict(X_te)
    m = {"accuracy": accuracy_score(y_te, pred)}
    m["recall"] = recall_score(y_te, pred)
    m["precision"] = precision_score(y_te, pred)
    return {k: round(float(v), 4) for k, v in m.items()}
