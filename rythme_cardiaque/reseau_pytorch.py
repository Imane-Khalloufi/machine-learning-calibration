"""Un réseau de neurones (PyTorch) donne une note à chaque rythme possible. Compter environ une minute.

Il est toujours testé sur des personnes qu'il n'a jamais vues : 5 groupes de personnes, chacun sert de test à son tour.
"""
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch import nn
from outils import mesures, methode_simple, rythmes, habituel

torch.set_num_threads(1)
candidats = np.arange(45, 121, 1.0)                  # les 76 réponses possibles


def est_dans_le_test(personne, g):
    return personne % 5 == g


def hauteur(vrai):
    return np.exp(-(candidats-vrai)**2 / 12.5)


def bosse(vrai):
    return hauteur(vrai) / hauteur(vrai).sum()       # le total fait 1, comme des probabilités


def cout(notes, cible):
    log_proba = torch.log_softmax(notes, dim=1)      # le logarithme des probabilités du réseau
    return -(cible * log_proba).sum(dim=1).mean()


def choisir(proba):
    voisins = np.abs(candidats[:, None] - candidats[None]) <= 5
    autour = proba @ voisins                         # pour chaque rythme : la probabilité d'être juste à 5 près
    return candidats[np.argmax(autour, axis=1)]


def entrees(S, allonge):
    """8 informations par rythme candidat r : le pic en r, en 2r, en r/2, sa place face à la respiration..."""
    zone, lent = (rythmes >= 45), (rythmes <= 30)
    s = S / np.median(S[:, :, zone], axis=2, keepdims=True)
    moyen, plus_fort = np.log((s ** 2).mean(axis=1)) / 2, np.log(s.max(axis=1))
    souffle = rythmes[lent][(S[:, :, lent] / S[:, :, lent].sum(axis=2, keepdims=True)).sum(axis=1).argmax(axis=1)]
    lire = lambda A, r: np.array([np.interp(r, rythmes, a) for a in A])
    n, place = len(S), (candidats - 68) / 20
    X = [lire(moyen, candidats), lire(plus_fort, candidats), lire(moyen, np.minimum(2 * candidats, 200)), lire(moyen, candidats / 2),
         np.cos(2 * np.pi * candidats / souffle[:, None]), np.tile(place, (n, 1)), np.tile(place ** 2, (n, 1)),
         np.tile(np.where(allonge, 1.0, -1.0)[:, None], (1, len(candidats)))]
    X = torch.tensor(np.stack(X, axis=1), dtype=torch.float32)
    return nn.functional.pad(X, (6, 6), mode="replicate").unfold(2, 13, 1).permute(0, 2, 1, 3).flatten(2)   # avec les 6 voisins


def entrainer(X, vrai, epoques=12, lot=128):
    torch.manual_seed(0)
    reseau = nn.Sequential(nn.Linear(8 * 13, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1), nn.Flatten())
    cibles = torch.tensor(np.array([bosse(v) for v in vrai]), dtype=torch.float32)
    descente = torch.optim.AdamW(reseau.parameters(), lr=3e-3, weight_decay=1e-2)
    pas = torch.optim.lr_scheduler.OneCycleLR(descente, 1e-2, total_steps=epoques * (len(X) // lot + 1))
    for _ in range(epoques):
        for i in torch.randperm(len(X)).split(lot):
            descente.zero_grad()
            cout(reseau(X[i]), cibles[i]).backward()
            descente.step(); pas.step()
    return reseau.eval()


qui, allonge, vrai, S = mesures(graine=1, nombre=6)               # 6 fenêtres par essai pour apprendre
qui_t, allonge_t, vrai_t, S_t = mesures(graine=2, nombre=2)       # 2 autres fenêtres pour tester
X, X_t = entrees(S, allonge), entrees(S_t, allonge_t)
proba = np.zeros((len(X_t), len(candidats)))
for g in range(5):
    test = est_dans_le_test(qui_t, g)
    apprendre = ~est_dans_le_test(qui, g)
    reseau = entrainer(X[torch.tensor(apprendre)], vrai[apprendre])
    with torch.no_grad():
        proba[test] = torch.softmax(reseau(X_t[torch.tensor(test)]), dim=1).numpy()
    print(f"groupe {g} : appris sur {len(set(qui[apprendre]))} personnes, testé sur {len(set(qui_t[test]))} autres", flush=True)

prevu = {"toujours pareil": np.where(allonge_t, habituel[True], habituel[False]), "méthode simple": methode_simple(S_t, allonge_t), "réseau": choisir(proba)}
print(f"\n{'':18s}allongé    assis      (justes à 5 battements près)")
for nom, p in prevu.items():
    j = np.abs(p - vrai_t) <= 5
    print(f"{nom:18s}{100 * j[allonge_t].mean():4.0f} %{100 * j[~allonge_t].mean():8.0f} %")

k = np.flatnonzero((qui_t == 52) & allonge_t)[0]
print(f"\npersonne 52 : ECG {vrai_t[k]:.0f}, réseau {prevu['réseau'][k]:.0f}")
plt.figure(figsize=(8, 3.6))
plt.fill_between(candidats, 100 * proba[k], color="#d9731a", alpha=0.35); plt.plot(candidats, 100 * proba[k], color="#d9731a", lw=1.5, label="réponse du réseau")
plt.plot(candidats, 100 * bosse(vrai_t[k]), color="#444444", lw=1.5, ls=":", label="la bosse voulue"); plt.axvline(vrai_t[k], color="black", ls="--", lw=1.2, label=f"ECG : {vrai_t[k]:.0f}")
plt.title("Personne 52, jamais vue par ce réseau"); plt.xlabel("battements par minute"); plt.ylabel("probabilité (%)"); plt.grid(alpha=0.3); plt.legend()
plt.tight_layout(); plt.savefig("figure_reseau.png", dpi=130); plt.show()
