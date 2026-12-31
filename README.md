# Retrouver l'erreur de phase d'une antenne : physique ou réseau de neurones ?

Dans un réseau d'antennes, la phase de chaque voie se décale quand les composants chauffent ou ne sont pas parfaits. J'ai voulu savoir quand un réseau de neurones aide vraiment à retrouver ce décalage, et quand un calcul classique suffit.

**Ce que j'ai fait**
- J'ai codé avec NumPy une régression, une descente de gradient, puis un réseau de neurones avec sa rétropropagation, sans bibliothèque de machine learning.
- J'ai refait le même réseau avec scikit-learn et PyTorch.
- J'ai comparé ces modèles à la formule physique, avec un matériel parfait puis avec des défauts.

**Ce que j'ai trouvé**
- Matériel parfait : la formule gagne, sans aucun exemple.
- Petits défauts : la formule fait aussi bien ou mieux, si on règle deux valeurs sur 50 mesures.
- Défaut que la formule ne prévoit pas : quand le détecteur sature fort, c'est le réseau de neurones qui se trompe le moins.

![Erreur des trois méthodes selon les défauts du matériel](figure_etape5c.png)

**Deuxième partie, sur de vraies mesures :** [mesurer le cœur de quelqu'un sans le toucher](rythme_cardiaque), à partir d'un radar et de 110 personnes.

C'est un projet personnel, fait pour apprendre le machine learning en suivant un guide pas à pas. **Sur cette page, toutes les mesures sont simulées.**

## Les programmes

| Programme | Ce qu'il fait | Résultat |
|---|---|---|
| `etape1_apprendre_par_essais.py` | Essaie 251 pentes et garde celle qui se trompe le moins | 1,19 ° par °C, pour une vraie valeur de 1,20 |
| `etape2_regression_lineaire.py` | Régression linéaire, par la formule directe puis par descente de gradient | Les deux méthodes donnent la même droite |
| `etape3_bien_evaluer.py` | Choisit le degré d'un polynôme avec des données de validation, puis le vérifie sur un test | Degré 4, erreur de 2,0° sur le test |
| `etape4a_retropropagation.py` | Calcule les dérivées d'un réseau de 2 neurones | Identiques aux différences finies |
| `etape4b_reseau_numpy.py` | Réseau de 16 neurones avec NumPy | 1,88° sur le test |
| `etape5a_scikit_learn.py`, `etape5b_pytorch.py` | Le même réseau avec les deux bibliothèques | 4,27° et 2,00° |
| `comparaison.py` | Compare les trois réseaux à la formule, matériel parfait | La formule gagne : 1,17° |
| `etape5c_materiel_imparfait.py` | Ajoute des défauts au matériel et compare trois méthodes | Le réseau gagne quand le détecteur sature fort |

## Deux antennes, matériel parfait

La seconde antenne a une erreur de phase inconnue, entre -150° et 150°. Un détecteur mesure deux puissances, et il faut retrouver la phase. Les 500 mesures de test sont les mêmes pour toutes les méthodes.

| Méthode | Erreur | Exemples pour apprendre |
|---|---|---|
| Régression linéaire | 32,78° | 2000 |
| Réseau, scikit-learn | 4,27° | 2000 |
| Réseau, PyTorch | 2,00° | 2000 |
| Réseau, NumPy | 1,88° | 2000 |
| **Formule exacte** | **1,17°** | **aucun** |

![Erreur des trois réseaux et de la formule](figure_comparaison.png)

Les trois réseaux ont la même taille (65 paramètres). Celui de scikit-learn s'arrête seul après 53 époques, les deux autres vont jusqu'à 200 : c'est ce qui explique l'essentiel de son écart.

Ici, la physique donne déjà la réponse : `P1 = (1 + cos φ) / 2` et `P2 = (1 - sin φ) / 2`, donc `φ = atan2(1 - 2 P2, 2 P1 - 1)`. Le réseau réapprend une formule connue, et il reste moins précis.

## Et si le matériel n'est pas parfait ?

La formule suppose deux antennes identiques, un déphaseur exact et un détecteur linéaire. J'ai enlevé ces hypothèses petit à petit.

| Matériel | Formule | Formule ajustée sur 50 mesures | Réseau réentraîné |
|---|---|---|---|
| Parfait | 1,17° | **1,16°** | 1,88° |
| Antenne 2 à 70 % d'amplitude, déphaseur à 80° au lieu de 90° | 21,10° | **1,65°** | 2,23° |
| En plus, le détecteur sature | 52,67° | **2,62°** | 2,70° |
| Mêmes défauts, mais le détecteur sature fort | 98,12° | 6,70° | **3,72°** |

- La formule seule devient vite inutilisable.
- Ajuster deux réglages, l'amplitude et l'angle du déphaseur, suffit tant que la physique du modèle est la bonne. 50 mesures suffisent pour la formule, environ 200 pour le réseau.
- Quand le détecteur sature fort, ces deux réglages ne suffisent plus. Le réseau s'adapte sans qu'on lui décrive le défaut.

Ce que je retiens : commencer par la méthode la plus simple, et utiliser un réseau de neurones quand on ne sait pas décrire le défaut et qu'on a assez de mesures.

## Étape 2 : l'effet du pas

![Coût à chaque itération, pour trois pas](figure_etape2.png)

Avec un pas de 0,1, la descente de gradient rejoint la solution directe. Avec 0,01, elle n'est pas encore arrivée après 60 itérations. Avec 1,05, elle diverge.

## Étape 3 : reconnaître le surapprentissage

![Erreur selon le degré, et courbes obtenues](figure_etape3.png)

Plus le degré monte, plus l'erreur baisse sur les 15 mesures d'entraînement. Mais au degré 12, l'erreur de validation remonte à 10° : le modèle a appris le bruit. Une régularisation (ridge) la ramène à 2,2°.

## Lancer les programmes

```bash
pip install numpy scipy matplotlib scikit-learn torch
python etape5c_materiel_imparfait.py
```

Les étapes 1 à 4 n'ont besoin que de NumPy et Matplotlib. `comparaison.py` prend environ une minute.

## Suite

Ajouter la saturation aux réglages de la formule, puis vérifier ces résultats sur de vraies mesures.
