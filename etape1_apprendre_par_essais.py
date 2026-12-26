"""Étape 1. Un premier apprentissage, par essais.

But : trouver le nombre a tel que  phase = a * dT  colle le mieux aux mesures.
Le programme essaie beaucoup de valeurs de a et garde celle qui a le plus petit coût.
Les mesures sont simulées.
"""
import numpy as np
import matplotlib.pyplot as plt


def predire(dT, a):
    """Phase prévue par le modèle (degrés) pour un écart de température dT (°C)."""
    return a * dT


def cout(prediction, mesure):
    """Moyenne des carrés des erreurs."""
    return np.mean((prediction - mesure) ** 2)


# 20 mesures simulées : la vraie pente est 1,2 et le bruit de mesure vaut 2 degrés.
hasard = np.random.default_rng(0)
dT = hasard.uniform(-15, 35, 20)
phase = 1.2 * dT + hasard.normal(0, 2, 20)

essais = np.linspace(0, 2.5, 251)            # 0 ; 0,01 ; 0,02 ; ... ; 2,5
couts = np.array([cout(predire(dT, a), phase) for a in essais])

# La valeur de a qui a le plus petit coût.
a_appris = essais[np.argmin(couts)]
print(f"a appris = {a_appris:.2f} (vraie valeur 1.20), coût = {couts.min():.2f}")

fig, (g, d) = plt.subplots(1, 2, figsize=(10, 4))
g.plot(essais, couts); g.plot(a_appris, couts.min(), "o")
g.set_xlabel("a essayé"); g.set_ylabel("coût"); g.grid(alpha=0.3)
d.plot(dT, phase, "o", label="mesures"); d.plot(np.sort(dT), predire(np.sort(dT), a_appris), label="modèle appris")
d.set_xlabel("Écart de température (°C)"); d.set_ylabel("Phase (°)"); d.legend(); d.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("figure_etape1.png", dpi=150); plt.show()
