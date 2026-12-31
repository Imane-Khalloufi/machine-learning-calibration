"""Est-ce la méthode qui est bonne, ou les personnes qui retiennent leur souffle ?

On compare 20 secondes de respiration normale et 20 secondes avec le souffle retenu.
Un intervalle à 95 % dit ensuite si le gain est réel, en tirant des personnes au sort dans la liste (bootstrap).
"""
import numpy as np
import matplotlib.pyplot as plt
from outils import essai, mesures, methode_simple, habituel


def debut_sans_pause(pause):
    return pause-20.5


def gain(juste, fixe):
    return np.mean(juste)-np.mean(fixe)


def tirage(gains, h):
    n = len(gains)
    return np.mean( gains[h.integers(0, n, n) ] )


def est_prouve(bas, haut):
    return bas>=0


hasard = np.random.default_rng(0)
print("\n                                        justes   toujours pareil   gain    intervalle à 95 %")
barres = []
for nom, avance in (("respiration normale", -debut_sans_pause(0.0)), ("souffle retenu", 4.0)):
    qui, allonge, vrai, S = mesures(graine=0, nombre=4, duree=20, avance=avance)
    juste = np.abs(methode_simple(S, allonge) - vrai) <= 5
    fixe = np.abs(np.where(allonge, habituel[True], habituel[False]) - vrai) <= 5
    for posture, m in (("allongé", allonge), ("assis", ~allonge)):
        gains = 100 * np.array([gain(juste[m & (qui == p)], fixe[m & (qui == p)]) for p in np.unique(qui[m])])
        bas, haut = np.percentile([tirage(gains, hasard) for _ in range(4000)], [2.5, 97.5])
        verdict = "prouvé" if est_prouve(bas, haut) else "pas prouvé"
        barres.append((f"{nom},\n{posture}", gains.mean(), bas, haut, est_prouve(bas, haut)))
        print(f"{nom:20s}{posture:8s}({len(gains):3d} pers.){100 * juste[m].mean():7.0f} %{100 * fixe[m].mean():13.0f} %{gains.mean():+10.0f}    {bas:+4.0f} à {haut:+4.0f}   {verdict}")

plt.figure(figsize=(8.5, 3.8))
for k, (nom, g, bas, haut, ok) in enumerate(barres):
    couleur = "#2a8a3e" if ok else "#c0392b"
    plt.plot([bas, haut], [k, k], color=couleur, lw=3); plt.plot(g, k, "o", color=couleur, ms=9)
plt.axvline(0, color="black", lw=1.2); plt.yticks(range(len(barres)), [b[0] for b in barres]); plt.gca().invert_yaxis()
plt.title("Gain par rapport à « toujours pareil » (vert : prouvé, rouge : pas prouvé)"); plt.xlabel("points de pourcentage"); plt.grid(axis="x", alpha=0.3)
plt.tight_layout(); plt.savefig("figure_validation.png", dpi=130); plt.show()
