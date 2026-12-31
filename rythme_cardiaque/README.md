# Mesurer le cœur de quelqu'un sans le toucher

Un radar peut voir la poitrine bouger. J'ai cherché si 8 faisceaux d'un réseau d'antennes à 2,45 GHz suffiraient pour retrouver le rythme du cœur, et si un réseau de neurones fait mieux qu'une méthode simple.

**Ce que j'ai trouvé, sur 110 personnes**
- Quand une personne allongée **retient son souffle**, on trouve son rythme à 5 battements près dans **75 %** des cas, contre 44 % en répondant toujours la même valeur.
- En **respiration normale**, le gain n'est pas prouvé : la respiration bouge la poitrine environ 13 fois plus que le cœur, et elle le cache.
- Le **réseau de neurones ne bat pas la méthode simple** : 59 % contre 65 %, pour une personne allongée.

![Gain de la méthode simple, avec un intervalle à 95 %](figure_validation.png)

L'idée du sujet vient de mon binôme, pour notre projet de réseau d'antennes. J'ai fait cette partie pour apprendre, en suivant un guide pas à pas.

## Ce qui est réel, ce qui est calculé

- **Réels :** le mouvement de la poitrine, mesuré par un radar à 60 GHz, et l'ECG, qui donne le vrai rythme.
- **Calculées :** les puissances des 8 faisceaux à 2,45 GHz, à partir de ce mouvement. La fuite et l'écho de chaque faisceau sont tirés au hasard. Il n'y a ni murs, ni WiFi.

## Les programmes

| Programme | Ce qu'il fait | Résultat |
|---|---|---|
| `preparer_donnees.py` | Du radar brut au mouvement en millimètres, et de l'ECG au rythme | 220 enregistrements |
| `mouvement_puissances.py` | Du mouvement aux 8 puissances, pour une personne | Le plus grand pic est la respiration, pas le cœur |
| `methode_simple.py` | Fait voter les 8 faisceaux, avec une préférence pour les rythmes habituels | 61 % allongé, contre 42 % pour une réponse fixe |
| `reseau_pytorch.py` | Un réseau de neurones donne une note à chaque rythme possible | 59 %, contre 65 % pour la méthode simple sur les mêmes mesures |
| `validation.py` | Sépare respiration normale et souffle retenu, avec un intervalle à 95 % | Le gain vient surtout du souffle retenu |

Les 30 secondes de mesure et les faisceaux sont tirés au hasard : c'est pour cela que la méthode simple a 61 % dans un programme et 65 % dans l'autre. Ces 30 secondes contiennent souvent une partie du souffle retenu, ce qui aide les deux méthodes : `validation.py` mesure cet effet.

## Comment les méthodes sont notées

- **Personnes jamais vues :** le réseau est toujours testé sur des personnes absentes de son entraînement. Sinon, il pourrait les reconnaître au lieu d'écouter leur cœur.
- **Une réponse fixe comme référence :** répondre 65 à tout le monde donne déjà 42 %. Un pourcentage seul ne veut donc rien dire.
- **Un intervalle à 95 % :** on refait le calcul 4000 fois en tirant des personnes au sort dans la liste. Le gain est prouvé si l'intervalle est au-dessus de 0.

| 20 secondes de mesure | Méthode simple | Réponse fixe | Gain | Intervalle à 95 % |
|---|---|---|---|---|
| Respiration normale, allongé | 52 % | 45 % | +7 | -6 à +20 |
| Respiration normale, assis | 37 % | 37 % | -1 | -12 à +11 |
| **Souffle retenu, allongé** | **75 %** | 44 % | **+31** | **+21 à +41** |
| Souffle retenu, assis | 49 % | 38 % | +11 | +1 à +21 |

Assis avec le souffle retenu, l'intervalle touche presque 0 : ce gain reste à confirmer.

## Une personne, du mouvement au rythme

![Mouvement de la poitrine, 8 puissances et spectre](figure_mouvement.png)

![Réponse du réseau de neurones pour cette personne](figure_reseau.png)

## Lancer les programmes

Les données ne sont pas dans ce dépôt. Elles sont publiques : [db_records.zip, 245 Mo, sur Zenodo](https://doi.org/10.5281/zenodo.18599983).

```bash
pip install numpy scipy matplotlib torch
python preparer_donnees.py chemin/vers/db_records.zip
python methode_simple.py
```

Données : F. Parralejo, J. A. Paredes, F. J. Álvarez, Á. Vicario, *Extensive Age-Balanced and Subject-Varied mmWave Radar Dataset of Referenced Records for Vital Signs*, Zenodo, 2026, licence CC BY 4.0.

## Suite

Mieux enlever la respiration, choisir les 8 faisceaux au lieu de les tirer au hasard, puis essayer avec de vraies antennes.
