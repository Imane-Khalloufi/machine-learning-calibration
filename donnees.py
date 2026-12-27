"""Mesures simulées pour deux antennes : retrouver l'erreur de phase phi de la seconde.

Un détecteur mesure deux puissances :
    P1 = |1 + exp(j phi)|^2 / 4        les deux antennes ont la même commande
    P2 = |1 + j exp(j phi)|^2 / 4      la seconde est commandée à +90 degrés
"""
import numpy as np

hasard = np.random.default_rng(0)
phi = hasard.uniform(-150, 150, (3000, 1))
onde2 = np.exp(1j * np.radians(phi))
P1 = abs(1 + onde2) ** 2 / 4
P2 = abs(1 + 1j * onde2) ** 2 / 4
X = np.hstack([P1, P2]) + hasard.normal(0, 0.01, (3000, 2))

ent, val, test = slice(0, 2000), slice(2000, 2500), slice(2500, 3000)

# Moyennes et écarts types de l'entraînement seulement.
mX, sX = X[ent].mean(axis=0), X[ent].std(axis=0)
mY, sY = phi[ent].mean(), phi[ent].std()
Xn, Yn = (X - mX) / sX, (phi - mY) / sY


def rmse(prevu):
    """Erreur efficace sur le test, en degrés."""
    return np.sqrt(np.mean((prevu.ravel() - phi[test].ravel()) ** 2))
