"""Une vraie personne : du mouvement de sa poitrine aux 8 puissances d'un réseau d'antennes.

Personne 52, allongée. Son ECG dit que son cœur bat 75 fois par minute. Est-ce que les 8 faisceaux le voient ?
"""
import numpy as np
import matplotlib.pyplot as plt
from outils import essai, tirer_faisceaux, spectre, rythmes, longueur_onde

mouvement, ecg, pause = essai(52)                    # le mouvement en mm, 10 mesures par seconde
hasard = np.random.default_rng(0)


def fenetre(x, debut):
    return x[debut*10:debut*10+300]


def phase_echo(x):
    return (2 * np.pi *2*x )/longueur_onde


def huit_puissances(fuite, echo, phase):
    ondes = fuite[:, None] + echo[:, None] * np.exp(-1j * phase)     # 8 lignes (faisceaux), 300 colonnes (instants)
    return abs(ondes)**2


def plus_grand_pic(s):
    return rythmes[np.argmax(s)]


x = fenetre(mouvement, 0)
fuite, echo = tirer_faisceaux(hasard)
P = huit_puissances(fuite, echo, phase_echo(x)) + hasard.normal(0, 0.005, (8, 300))
S = spectre(P)
print(f"\nvrai rythme du cœur (ECG)                  {ecg:4.0f} par minute")
print(f"plus grand pic du faisceau 1               {plus_grand_pic(S[0]):4.0f} par minute")

t = np.arange(300) / 10
fig, (a, b, c) = plt.subplots(3, 1, figsize=(8.5, 8))
a.plot(t, x - x.mean(), color="#444444", lw=1.5); a.axvspan(pause, 30, color="#d9731a", alpha=0.2, label="souffle retenu")
a.set(title="1. Mouvement réel de la poitrine, personne 52", xlabel="temps (s)", ylabel="mm", xlim=(0, 30)); a.legend(loc="upper right")
for k in range(8):
    b.plot(t, P[k] / P[k].mean() + 0.35 * k, color="#1f77b4", lw=1.2)
b.set(title="2. Les 8 puissances calculées", xlabel="temps (s)", ylabel="8 faisceaux, décalés", yticks=[], xlim=(0, 30))
c.plot(rythmes, S[0], color="#1f77b4", lw=1.5); c.axvline(ecg, color="black", ls="--", lw=1.2, label=f"ECG : {ecg:.0f}")
c.set(title="3. Spectre du faisceau 1", xlabel="fois par minute", ylabel="taille", xlim=(10, 125)); c.legend()
for axe in (a, b, c): axe.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("figure_mouvement.png", dpi=130); plt.show()
