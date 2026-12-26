"""Étape 2. Régression linéaire : formule directe, puis descente de gradient.

Modèle :  phase = a * t + b,  avec t = (dT - moyenne) / écart type.
Les mesures sont simulées.
"""
import numpy as np
import matplotlib.pyplot as plt


def cout(X, y, p):
    """Moyenne des carrés des erreurs."""
    return np.mean((X @ p - y) ** 2)


def matrice(t):
    """Une ligne par mesure, deux colonnes : t, puis des 1."""
    return np.column_stack([t,np.ones(len(t))])


def gradient(X, y, p):
    """Gradient du coût : (2 / n) X^T (X p - y)."""
    return (2/len(y))*(X.T)@(X@p-y)


def descente(X, y, pas, nb_iterations):
    """Descente de gradient. Renvoie les paramètres et le coût à chaque itération."""
    p = np.zeros(X.shape[1])   # on part de a = 0 et b = 0
    historique = [cout(X, y, p)]
    for _ in range(nb_iterations):
        p = p-(gradient(X,y,p))*pas
        historique.append(cout(X, y, p))
    return p, np.array(historique)


# Exemple vérifié à la main, avec 3 mesures : t = -1, 0, 1.
X3, y3 = matrice(np.array([-1.0, 0.0, 1.0])), np.array([1.0, 13.0, 22.0])
p1, h1 = descente(X3, y3, 0.1, 1)
print(f"exemple à la main : coût {h1[0]:.2f} puis {h1[1]:.2f} après un pas")

# 30 mesures simulées, avec une vraie pente de 1,2 degré par °C et un bruit de 2 degrés.
hasard = np.random.default_rng(0)
dT = hasard.uniform(-15, 35, 30)
phase = 1.2 * dT + 3 + hasard.normal(0, 2, 30)
m, s = dT.mean(), dT.std()
X = matrice((dT - m) / s)

# Première façon : NumPy résout directement les moindres carrés.
p_direct, *_ = np.linalg.lstsq(X, phase, rcond=None)

# Deuxième façon : la descente de gradient, avec trois pas différents.
resultats = {pas: descente(X, phase, pas, 60) for pas in (0.01, 0.1, 1.05)}
p_gradient = resultats[0.1][0]
print("directe  : a = %.4f, b = %.4f, coût = %.4f" % (*p_direct, cout(X, phase, p_direct)))
print("gradient : a = %.4f, b = %.4f, coût = %.4f" % (*p_gradient, cout(X, phase, p_gradient)))
print("pente en degrés par °C : %.3f" % (p_direct[0] / s))
for pas, (_, h) in resultats.items():
    print(f"pas {pas:4} : coût après 60 itérations = {h[-1]:.3g}")

for pas, (_, h) in resultats.items():
    plt.semilogy(h, label=f"pas = {pas}")
plt.xlabel("Itération"); plt.ylabel("Coût (échelle log)"); plt.legend(); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("figure_etape2.png", dpi=150); plt.show()
