"""Étape 3. Entraînement, validation, test, surapprentissage et régularisation.

La phase d'une voie suit une courbe qui sature quand la température monte.
On l'approche par des polynômes de degré 1 à 12 et on cherche le bon degré.
Les mesures sont simulées.
"""
import numpy as np
import matplotlib.pyplot as plt


def vraie_courbe(dT):                        # inconnue du modèle, utile seulement pour simuler
    return 25 * np.tanh(dT / 15)


hasard = np.random.default_rng(7)
dT = hasard.permutation(np.linspace(-15, 45, 45))     # 45 températures, dans un ordre au hasard
phase = vraie_courbe(dT) + hasard.normal(0, 2, 45)

# 15 mesures pour l'entraînement, 15 pour la validation, 15 pour le test (déjà mélangées au hasard).
dT_ent, dT_val, dT_test = dT[0:15], dT[15:30], dT[30:45]
y_ent, y_val, y_test = phase[:15], phase[15:30], phase[30:]

# La moyenne et l'écart type viennent seulement de l'entraînement, pour ne rien prendre au test.
moyenne, ecart = dT_ent.mean(), dT_ent.std()


def matrice(dT, degre):
    t = (dT - moyenne) / ecart
    return np.column_stack([t ** k for k in range(degre + 1)])      # 1, t, t^2, ...


def rmse(prediction, mesure):
    """Erreur efficace : racine de la moyenne des carrés des erreurs."""
    return (np.mean((prediction-mesure)**2))**(1/2)


def ridge(X, y, lam):
    """Régression régularisée : résout (X^T X + lam I) p = X^T y."""
    A = X.T @ X + lam * np.eye(len(X[1]))
    return np.linalg.solve(A, X.T @ y)


degres = np.arange(1, 13)
err_ent, err_val = [], []
for d in degres:
    p, *_ = np.linalg.lstsq(matrice(dT_ent, d), y_ent, rcond=None)
    err_ent.append(rmse(matrice(dT_ent, d) @ p, y_ent))
    err_val.append(rmse(matrice(dT_val, d) @ p, y_val))
    print(f"degré {d:2d} : entraînement {err_ent[-1]:5.2f}°, validation {err_val[-1]:9.2f}°")

meilleur = degres[np.argmin(err_val)]
p_meilleur, *_ = np.linalg.lstsq(matrice(dT_ent, meilleur), y_ent, rcond=None)
err_test = rmse(matrice(dT_test, meilleur) @ p_meilleur, y_test)
print(f"degré choisi avec la validation : {meilleur}, erreur sur le test {err_test:.2f}°")

lams = 10.0 ** np.arange(-6, 3)
val_ridge = [rmse(matrice(dT_val, 12) @ ridge(matrice(dT_ent, 12), y_ent, l), y_val) for l in lams]
lam = lams[np.argmin(val_ridge)]
p_ridge = ridge(matrice(dT_ent, 12), y_ent, lam)
err_ridge = rmse(matrice(dT_test, 12) @ p_ridge, y_test)
print(f"degré 12 avec ridge, lambda = {lam:g} : validation {min(val_ridge):.2f}°, test {err_ridge:.2f}°")

fig, (g, d) = plt.subplots(1, 2, figsize=(10, 4))
g.semilogy(degres, err_ent, "o-", label="entraînement"); g.semilogy(degres, err_val, "s-", label="validation")
g.set_xlabel("Degré du polynôme"); g.set_ylabel("Erreur RMSE (°)"); g.legend(); g.grid(alpha=0.3)
axe = np.linspace(dT_ent.min(), dT_ent.max(), 300)
d.plot(dT_ent, y_ent, "ko", label="entraînement")
for deg in (1, meilleur, 12):
    p, *_ = np.linalg.lstsq(matrice(dT_ent, deg), y_ent, rcond=None)
    d.plot(axe, matrice(axe, deg) @ p, label=f"degré {deg}")
d.set_ylim(-45, 45); d.set_xlabel("Écart de température (°C)"); d.set_ylabel("Phase (°)"); d.legend(); d.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("figure_etape3.png", dpi=150); plt.show()
