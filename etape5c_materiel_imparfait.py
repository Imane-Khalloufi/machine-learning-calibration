"""Étape 5c. Et si le matériel n'est pas parfait ?

La formule exacte suppose un matériel sans défaut. On ajoute des défauts, puis on compare :
    la formule, qui ne les connaît pas ;
    la même physique, avec 2 réglages ajustés sur 50 mesures ;
    le réseau de l'étape 4b, réentraîné sur les nouvelles mesures.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from etape4b_reseau_numpy import initialiser, avant, entrainer


def mesurer(phi, a, d, s):
    """Les deux puissances, sans bruit.
    a : amplitude de l'antenne 2, d : angle du déphaseur en degrés, s : saturation du détecteur."""
    onde2 = a * np.exp(1j * np.radians(phi))
    P1 = abs(1 + onde2) ** 2 / 4
    P2 = abs(1 + np.exp(1j * np.radians(d)) * onde2) ** 2 / 4
    P = np.hstack([P1, P2])
    return P / (1 + s * P)


def formule(P):
    return np.degrees(np.arctan2(1 - 2 * P[:, 1], 2 * P[:, 0] - 1))


def reseau(P, phi):
    """Apprend sur les 2000 premières mesures, puis prévoit les 500 dernières."""
    mP, sP, mY, sY = P[:2000].mean(axis=0), P[:2000].std(axis=0), phi[:2000].mean(), phi[:2000].std()
    Pn, Yn = (P - mP) / sP, (phi - mY) / sY
    p, _ = entrainer(initialiser(2, 16, 1), Pn[:2000], Yn[:2000], Pn[2000:2500], Yn[2000:2500])
    return avant(p, Pn[2500:])[1] * sY + mY


def ajuster(P, phi):
    """Cherche a et d à partir de 50 mesures dont on connaît la phase. La saturation est ignorée."""
    def ecarts(q):
        return (mesurer(phi[:50], q[0], q[1], 0) - P[:50]).ravel()
    return least_squares(ecarts, [1.0, 90.0]).x


def chercher_phase(P, a, d):
    """Essaie toutes les phases et garde celle qui explique le mieux chaque mesure."""
    essais = np.arange(-150, 150.1, 0.5)
    calcul = mesurer(essais[:, None], a, d, 0)
    distance = ((P[:, None] - calcul[None]) ** 2).sum(axis=2)
    return essais[distance.argmin(axis=1)]


def rmse(prevu, vrai):
    ecart = (prevu.ravel() - vrai.ravel() + 180) % 360 - 180      # 179 et -179 degrés sont voisins
    return np.sqrt(np.mean(ecart ** 2))


hasard = np.random.default_rng(0)
phi = hasard.uniform(-150, 150, (3000, 1))
bruit = hasard.normal(0, 0.01, (3000, 2))
cas = {"parfait": (1.0, 90, 0.0), "antenne faible\net déphaseur faux": (0.7, 80, 0.0),
       "en plus, détecteur\nqui sature": (0.7, 80, 0.4), "détecteur qui\nsature fort": (0.7, 80, 1.0)}

erreurs = []
for nom, (a, d, s) in cas.items():
    P = mesurer(phi, a, d, s) + bruit
    e_formule = rmse(formule(P[2500:]), phi[2500:])
    e_ajustee = rmse(chercher_phase(P[2500:], *ajuster(P, phi)), phi[2500:])
    e_reseau = rmse(reseau(P, phi), phi[2500:])
    erreurs.append((e_formule, e_ajustee, e_reseau))
    print(f"{' '.join(nom.split()):36s} formule {e_formule:5.2f}°   ajustée {e_ajustee:5.2f}°   réseau {e_reseau:5.2f}°")

erreurs, x = np.array(erreurs), np.arange(len(cas))
plt.figure(figsize=(9, 4.5))
for k, nom in enumerate(["formule", "formule ajustée sur 50 mesures", "réseau réentraîné"]):
    barres = plt.bar(x + 0.27 * (k - 1), erreurs[:, k], 0.25, label=nom)
    plt.bar_label(barres, fmt="%.1f")
plt.xticks(x, cas); plt.ylabel("Erreur sur le test (°)"); plt.legend(); plt.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig("figure_etape5c.png", dpi=150); plt.show()
