"""Les trois réseaux, la régression linéaire et la formule exacte, sur les mêmes 500 mesures de test.

La formule vient directement de la physique :
    P1 = (1 + cos phi) / 2  et  P2 = (1 - sin phi) / 2,  donc  phi = atan2(1 - 2 P2, 2 P1 - 1)
"""
import numpy as np
import matplotlib.pyplot as plt
from donnees import X, Xn, Yn, phi, ent, val, test, rmse
from etape4b_reseau_numpy import initialiser, entrainer, predire
from etape5a_scikit_learn import prevu_lineaire, prevu_reseau
from etape5b_pytorch import prevu_pytorch

p, _ = entrainer(initialiser(2, 16, 1), Xn[ent], Yn[ent], Xn[val], Yn[val])
formule = np.degrees(np.arctan2(1 - 2 * X[test, 1], 2 * X[test, 0] - 1))

resultats = {"régression linéaire": prevu_lineaire, "réseau scikit-learn": prevu_reseau,
             "réseau PyTorch": prevu_pytorch, "réseau NumPy": predire(p, Xn[test]), "formule exacte": formule}
for nom, prevu in resultats.items():
    print(f"{nom:20s} {rmse(prevu):6.2f}°")

# Le réseau avec moins d'exemples. Même nombre de corrections à chaque fois, moyenne sur 3 départs.
tailles, erreurs = [20, 50, 100, 200, 500, 2000], []
for n in tailles:
    n_ent = int(0.8 * n)
    a, b = slice(0, n_ent), slice(n_ent, n)
    essais = [entrainer(initialiser(2, 16, 1, g), Xn[a], Yn[a], Xn[b], Yn[b],
                        epoques=6000 // int(np.ceil(n_ent / 32)), graine=g)[0] for g in range(3)]
    erreurs.append(np.mean([rmse(predire(q, Xn[test])) for q in essais]))
    print(f"{n:5d} exemples : réseau NumPy {erreurs[-1]:.2f}°")

fig, (g, d) = plt.subplots(1, 2, figsize=(11, 4))
ordre = np.argsort(phi[test].ravel())
for nom, couleur in [("réseau scikit-learn", "tab:orange"), ("réseau PyTorch", "tab:green"),
                     ("réseau NumPy", "tab:blue"), ("formule exacte", "black")]:
    ecart = resultats[nom].ravel() - phi[test].ravel()
    g.plot(phi[test].ravel()[ordre], ecart[ordre], ".", ms=4, color=couleur, label=nom)
g.set_xlabel("Vraie phase (°)"); g.set_ylabel("Erreur (°)"); g.legend(); g.grid(alpha=0.3)
d.loglog(tailles, erreurs, "o-", label="réseau NumPy")
d.axhline(rmse(formule), color="black", ls="--", label="formule exacte (aucun exemple)")
d.set_xticks(tailles, tailles); d.set_yticks([1, 2, 5, 10], [1, 2, 5, 10]); d.minorticks_off()
d.set_xlabel("Nombre d'exemples pour apprendre"); d.set_ylabel("Erreur sur le test (°)"); d.legend(); d.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("figure_comparaison.png", dpi=150); plt.show()
