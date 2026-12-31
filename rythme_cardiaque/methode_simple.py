"""La méthode simple, sans IA : le meilleur pic parmi les rythmes possibles d'un cœur au repos.

Les 8 faisceaux votent, avec une préférence pour les rythmes habituels.
"""
import numpy as np
import matplotlib.pyplot as plt
from outils import essai, puissances, spectre, mesures, rythmes, habituel

zone = (rythmes >= 48) & (rythmes <= 120)

r = rythmes[zone]                                    # 48, 49, ... 120


def moyenne_des_faisceaux(S):
    egaux = S / np.median(S, axis=1, keepdims=True)  # chaque faisceau compte autant
    return (egaux**2).mean(axis=0)


def ajouter_preference(note, centre):
    return note - (r - centre) ** 2 / 200


def pourcentage_juste(prevu, vrai):
    return np.mean(np.abs(prevu - vrai) <= 5)*100


def notes(S, allonge):
    n = np.log(moyenne_des_faisceaux(S[:, zone]))
    return n, ajouter_preference(n, habituel[bool(allonge)])


print("\npersonne   ECG   sans préférence   avec préférence")
exemples = {}
for numero in (52, 47, 7):
    mouvement, ecg, _ = essai(numero)
    sans, avec = exemples[numero] = notes(spectre(puissances(mouvement[:300], np.random.default_rng(0))), True)
    print(f"{numero:5d}{ecg:9.0f}{r[sans.argmax()]:13.0f}{r[avec.argmax()]:18.0f}")

qui, allonge, vrai, S = mesures(graine=0)
sans, avec = np.array([[r[n.argmax()] for n in notes(s, a)] for s, a in zip(S, allonge)]).T
fixe = np.array([habituel[bool(a)] for a in allonge])
print("\n30 s au hasard        toujours pareil   sans préférence   avec préférence")
bilan = {}
for nom, m in (("allongé", allonge), ("assis", ~allonge)):
    bilan[nom] = [pourcentage_juste(p[m], vrai[m]) for p in (fixe, sans, avec)]
    print(f"{nom:8s}({m.sum()} mesures){bilan[nom][0]:12.0f} %{bilan[nom][1]:16.0f} %{bilan[nom][2]:16.0f} %")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
for axe, numero in zip(axes, (52, 47)):
    ecg = essai(numero)[1]
    axe.plot(r, exemples[numero][0], color="#1f77b4", lw=1.5, label="sans préférence")
    axe.plot(r, exemples[numero][1], color="#d9731a", lw=1.5, label="avec préférence")
    axe.axvline(ecg, color="black", ls="--", lw=1.2, label=f"ECG : {ecg:.0f}")
    for note, couleur in zip(exemples[numero], ("#1f77b4", "#d9731a")):
        axe.plot(r[note.argmax()], note.max(), "o", color=couleur, ms=8)                 # la réponse choisie
    axe.set(title=f"Personne {numero}", xlabel="battements par minute", ylim=(-6, 3.5)); axe.grid(alpha=0.3); axe.legend(fontsize=9, loc="lower left")
axes[0].set_ylabel("note du rythme")
plt.tight_layout(); plt.savefig("figure_methode_simple.png", dpi=130); plt.show()
