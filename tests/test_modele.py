"""Tests du code du modèle : les données, le découpage, les prédictions."""
from src.modele import charger, construire, decouper


def test_donnees():
    X, y = charger()
    assert X.shape == (569, 10)
    assert int(y.sum()) == 212, "1 doit coder une tumeur maligne (212 cas)"


def test_decoupage():
    X, y = charger()
    X_tr, X_te, y_tr, y_te = decouper(X, y)
    assert set(X_tr.index).isdisjoint(X_te.index)
    assert abs(y_te.mean() - y.mean()) < 0.01


def test_predictions_binaires():
    X, y = charger()
    X_tr, X_te, y_tr, y_te = decouper(X, y)
    model = construire(1.0).fit(X_tr, y_tr)
    assert set(model.predict(X_te)) <= {0, 1}
