"""Étape 4b. Un réseau de neurones en NumPy : 2 puissances, 16 neurones, 1 phase."""
import numpy as np
from donnees import Xn, Yn, ent, val, test, mY, sY, rmse


def initialiser(nb_entrees, nb_caches, nb_sorties, graine=0):
    h = np.random.default_rng(graine)
    return {"W1": h.normal(0, 1 / np.sqrt(nb_entrees), (nb_entrees, nb_caches)), "b1": np.zeros(nb_caches),
            "W2": h.normal(0, 1 / np.sqrt(nb_caches), (nb_caches, nb_sorties)), "b2": np.zeros(nb_sorties)}


def avant(p, X):
    H = np.tanh(X @ p["W1"] + p["b1"])
    sortie = H @ p["W2"] + p["b2"]
    return H, sortie


def cout(sortie, Y):
    return np.mean((sortie - Y) ** 2)


def retropropager(p, X, Y):
    H, sortie = avant(p, X)
    d_sortie = 2 * (sortie - Y) / Y.size
    d_Z = d_sortie @ p["W2"].T * (1 - H ** 2)     # la dérivée de tanh(z) est 1 - tanh(z)^2
    return {"W1": X.T @ d_Z, "b1": d_Z.sum(axis=0), "W2": H.T @ d_sortie, "b2": d_sortie.sum(axis=0)}


def verifier_gradient(p, X, Y, eps=1e-5):
    """Plus grand écart relatif entre la rétropropagation et les différences finies."""
    g, pire = retropropager(p, X, Y), 0
    for nom in p:
        for i in np.ndindex(p[nom].shape):
            garde = p[nom][i]
            p[nom][i] = garde + eps
            plus = cout(avant(p, X)[1], Y)
            p[nom][i] = garde - eps
            moins = cout(avant(p, X)[1], Y)
            p[nom][i] = garde
            approx = (plus - moins) / (2 * eps)
            pire = max(pire, abs(approx - g[nom][i]) / (abs(approx) + abs(g[nom][i]) + 1e-8))
    return pire


def entrainer(p, X, Y, X_val, Y_val, pas=0.1, epoques=200, lot=32, graine=0):
    """Descente de gradient par lots. Garde les paramètres qui ont la meilleure validation."""
    h = np.random.default_rng(graine)
    meilleur, garde, historique = np.inf, None, []
    for _ in range(epoques):
        ordre = h.permutation(len(X))
        for debut in range(0, len(X), lot):
            indices = ordre[debut:debut + lot]
            g = retropropager(p, X[indices], Y[indices])
            for nom in p:
                p[nom] = p[nom] - pas * g[nom]
        c_val = cout(avant(p, X_val)[1], Y_val)
        historique.append((cout(avant(p, X)[1], Y), c_val))
        if c_val < meilleur:
            meilleur, garde = c_val, {nom: p[nom].copy() for nom in p}
    return garde, np.array(historique)


def predire(p, X):
    return avant(p, X)[1] * sY + mY


if __name__ == "__main__":
    print(f"écart maximal sur le gradient : {verifier_gradient(initialiser(2, 3, 1), Xn[:5], Yn[:5]):.1e}")
    p, _ = entrainer(initialiser(2, 16, 1), Xn[ent], Yn[ent], Xn[val], Yn[val])
    print(f"NumPy : {rmse(predire(p, Xn[test])):.2f}° sur le test, {sum(v.size for v in p.values())} paramètres")
