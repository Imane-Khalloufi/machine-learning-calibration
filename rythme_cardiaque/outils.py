"""Outils communs : lecture des données, puissances des 8 faisceaux, spectres.

Le mouvement de la poitrine et l'ECG sont réels (base Parralejo et al., 2026, CC BY 4.0).
Les 8 puissances à 2,45 GHz sont calculées à partir de ce mouvement.
"""
from pathlib import Path
import numpy as np
from scipy.signal import detrend

base = np.load(Path(__file__).resolve().parent / "mouvements.npz")
longueur_onde = 122.4                      # en mm, à 2,45 GHz
rythmes = np.arange(10, 201, 1.0)          # les rythmes du spectre, par minute
habituel = {True: 65.0, False: 67.0}       # le rythme habituel : allongé (True), assis (False)


def essai(personne, allonge=True):
    """Le mouvement (mm), le vrai rythme (ECG) et le début du souffle retenu (s) d'une personne."""
    i = np.flatnonzero((base["personne"] == personne) & (base["allonge"] == allonge))[0]
    x = base["mouvement_mm"][i]
    return x[np.isfinite(x)], float(base["coeur_ecg"][i]), float(base["debut_souffle_retenu"][i])


def tirer_faisceaux(h):
    """La fuite et l'écho des 8 faisceaux, tirés au hasard : des nombres complexes (taille et phase)."""
    fuite = h.uniform(0.7, 1.3, 8) * np.exp(2j * np.pi * h.random(8))
    echo = h.uniform(0.2, 0.5, 8) * np.exp(2j * np.pi * h.random())
    return fuite, echo


def puissances(x, h, bruit=0.005):
    """Les 8 puissances d'un mouvement x (voir mouvement_puissances.py)."""
    fuite, echo = tirer_faisceaux(h)
    ondes = fuite[:, None] + echo[:, None] * np.exp(-1j * 4 * np.pi * x / longueur_onde)
    return np.abs(ondes) ** 2 + h.normal(0, bruit, (8, len(x)))


def spectre(P):
    """La taille de chaque rythme dans chaque ligne de P (10 mesures par seconde)."""
    n = P.shape[1]
    ondes = np.exp(-2j * np.pi * np.outer(rythmes / 60, np.arange(n) / 10))
    return np.abs((detrend(P, axis=1) * np.hanning(n)) @ ondes.T)


def mesures(graine, nombre=1, duree=30, avance=None):
    """Toutes les personnes. avance=None : une fenêtre au hasard. Sinon : elle commence « avance » secondes avant la pause.
    Donne le numéro de la personne, allongé ou non, le vrai rythme, et les 8 spectres."""
    h, lignes, n = np.random.default_rng(graine), [], 10 * duree
    for i in range(len(base["personne"])):
        x, coeur = base["mouvement_mm"][i], base["coeur_ecg"][i]
        x = x[np.isfinite(x)]
        pause, fin = base["debut_souffle_retenu"][i], base["fin_souffle_retenu"][i]
        if not 45 <= coeur <= 120 or (avance is not None and fin - pause < 8):
            continue
        for _ in range(nombre):
            d = h.integers(0, len(x) - n + 1) if avance is None else int(round(10 * (pause - avance)))
            if d >= 0 and d + n <= len(x):
                lignes.append((base["personne"][i], base["allonge"][i], coeur, spectre(puissances(x[d:d + n], h))))
    return [np.array(c) for c in zip(*lignes)]


def methode_simple(S, allonge):
    """La méthode de methode_simple.py, pour un tableau de spectres (mesures, 8, 191)."""
    zone = (rythmes >= 48) & (rythmes <= 120)
    s = S[:, :, zone] / np.median(S[:, :, zone], axis=2, keepdims=True)
    centre = np.where(allonge, habituel[True], habituel[False])[:, None]
    note = np.log((s ** 2).mean(axis=1)) - (rythmes[zone] - centre) ** 2 / 200
    return rythmes[zone][note.argmax(axis=1)]
