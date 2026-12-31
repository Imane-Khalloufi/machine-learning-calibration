"""Prépare les données : du radar brut au mouvement de la poitrine, et de l'ECG au rythme du cœur.

1. Télécharger db_records.zip (245 Mo) : https://doi.org/10.5281/zenodo.18599983
   Parralejo, Paredes, Álvarez, Vicario, licence CC BY 4.0
2. Lancer : python preparer_donnees.py chemin/vers/db_records.zip
"""
import csv, io, json, pickle, sys, zipfile, zlib
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy import signal


class LectureSure(pickle.Unpickler):
    """Le format pickle peut exécuter du code : on n'accepte que les tableaux NumPy."""
    permis = {(m + s, n) for m in ("numpy.core.", "numpy._core.") for s, n in
              (("multiarray", "_reconstruct"), ("multiarray", "scalar"), ("numeric", "_frombuffer"))}
    permis |= {("numpy", "ndarray"), ("numpy", "dtype"), ("_codecs", "encode")}

    def find_class(self, module, nom):
        if (module, nom) not in self.permis:
            raise pickle.UnpicklingError(f"refusé : {module}.{nom}")
        return super().find_class(module, nom)


def secondes(texte):
    return datetime.fromisoformat(texte.strip()).replace(tzinfo=None).timestamp()


def lignes(archive, chemin):
    return [l for l in csv.reader(io.StringIO(archive.read(chemin).decode())) if l]


def battements(t, ecg):
    """Les instants des battements : on garde les pics étroits de l'ECG."""
    fe = (len(t) - 1) / (t[-1] - t[0])
    b, a = signal.butter(2, [5, 20], "band", fs=fe)
    largeur = int(0.1 * fe)
    energie = np.convolve(np.gradient(signal.filtfilt(b, a, ecg)) ** 2, np.ones(largeur) / largeur, "same")
    pics, _ = signal.find_peaks(energie, distance=int(0.33 * fe), height=0.25 * np.percentile(energie, 98))
    return t[pics]


archive = zipfile.ZipFile(sys.argv[1])
resultats = []
for dossier in sorted({n.rsplit("/", 1)[0] for n in archive.namelist() if n.endswith("/Rest/radar_rFFTs.zlib")}):
    radar, _ = LectureSure(io.BytesIO(zlib.decompress(archive.read(dossier + "/radar_rFFTs.zlib")))).load()
    longueur_onde = 1000 * json.loads(archive.read(dossier + "/radar_chirpConfig.json"))["LAMBDA"]      # mm
    echo = np.asarray(radar)[:, :, 2].mean(axis=1)                     # case de distance 2 (0,6 m), moyenne des antennes
    mouvement = np.unwrap(np.angle(echo)) * longueur_onde / (4 * np.pi)
    depart = secondes(lignes(archive, dossier + "/radar_timestamps.csv")[0][0])

    entete, *mesures = lignes(archive, dossier + "/movesense_ecg.csv")
    t = np.array([secondes(l[entete.index("Timestamp")]) for l in mesures])
    pics = battements(t, np.array([float(l[entete.index("mV")]) for l in mesures])) - depart
    ecarts = np.diff(pics[(pics >= 0) & (pics <= len(mouvement) / 10)])
    regulier = np.std(ecarts) / np.median(ecarts) < 0.15               # sinon, l'ECG est mal lu
    pause = {l[0]: secondes(l[1]) - depart for l in lignes(archive, dossier + "/non_breathing_ts.csv") if len(l) > 1}

    x = np.full(600, np.nan)
    x[:len(mouvement)] = mouvement - mouvement.mean()
    personne, posture, _ = dossier.split("/")[-3:]
    resultats.append((int(personne[1:]), posture == "Lying", x, 60 / np.median(ecarts) if regulier else np.nan, pause["begin"], pause["end"]))

resultats.sort(key=lambda r: (r[0], not r[1]))
noms = ("personne", "allonge", "mouvement_mm", "coeur_ecg", "debut_souffle_retenu", "fin_souffle_retenu")
colonnes = {n: np.array([r[k] for r in resultats]) for k, n in enumerate(noms)}
colonnes["mouvement_mm"] = colonnes["mouvement_mm"].astype(np.float32)
np.savez_compressed(Path(__file__).resolve().parent / "mouvements.npz", **colonnes)
print(len(resultats), "enregistrements prêts dans mouvements.npz")
