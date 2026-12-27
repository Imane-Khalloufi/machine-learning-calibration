# Machine learning en NumPy : corriger la dérive de phase d'une antenne

Quand les composants d'un réseau d'antennes chauffent, la phase de chaque voie se décale. J'ai voulu savoir si un modèle appris aide vraiment à retrouver ce décalage, ou si une méthode classique suffit.

J'apprends le machine learning avec ce projet personnel, en suivant un guide pas à pas. Je code moi-même les calculs avec NumPy (prédiction, coût, gradient, rétropropagation) pour comprendre ce que fait chaque ligne, puis je refais le même réseau avec scikit-learn et PyTorch. **Les mesures sont simulées** : la vraie dérive n'a pas encore été mesurée.

| Programme | Ce qu'il fait | Résultat |
|---|---|---|
| `etape1_apprendre_par_essais.py` | Essaie 251 pentes et garde celle qui se trompe le moins | 1,19 ° par °C, pour une vraie valeur de 1,20 |
| `etape2_regression_lineaire.py` | Régression linéaire, par la formule directe puis par descente de gradient | Les deux méthodes donnent la même droite |
| `etape3_bien_evaluer.py` | Choisit le degré d'un polynôme avec des données de validation, puis le vérifie sur un test | Degré 4, erreur de 2,0° sur le test |
| `etape4a_retropropagation.py` | Calcule les dérivées d'un réseau de 2 neurones | Identiques aux différences finies |
| `etape4b_reseau_numpy.py` | Réseau de 16 neurones, sans bibliothèque de machine learning | 1,88° sur le test |
| `etape5a_scikit_learn.py`, `etape5b_pytorch.py` | Le même réseau avec les deux bibliothèques | 4,27° et 2,00° |
| `comparaison.py` | Compare les trois réseaux à une formule sans apprentissage | La formule gagne : 1,17° |

## Deux antennes : réseau de neurones ou formule ?

La seconde antenne a une erreur de phase inconnue, entre -150° et 150°. Un détecteur mesure deux puissances, et il faut retrouver la phase. Les 500 mesures de test sont les mêmes pour tout le monde.

| Méthode | Erreur | Exemples pour apprendre |
|---|---|---|
| Régression linéaire | 32,78° | 2000 |
| Réseau, scikit-learn | 4,27° | 2000 |
| Réseau, PyTorch | 2,00° | 2000 |
| Réseau, NumPy | 1,88° | 2000 |
| **Formule exacte** | **1,17°** | **aucun** |

![Erreur des trois réseaux et de la formule](figure_comparaison.png)

- Les trois réseaux ont la même taille (65 paramètres). Celui de scikit-learn s'arrête seul après 53 époques, les deux autres vont jusqu'à 200. C'est ce qui explique l'essentiel de son écart.
- La régression linéaire échoue parce que la puissance dépend du cosinus et du sinus de la phase.

### Pourquoi l'IA n'est pas nécessaire ici

La physique donne déjà la réponse : `P1 = (1 + cos φ) / 2` et `P2 = (1 - sin φ) / 2`, donc `φ = atan2(1 - 2 P2, 2 P1 - 1)`. Le réseau passe 2000 exemples à réapprendre une formule connue, et il reste moins précis. Avec 20 exemples seulement, son erreur monte à 8,7°.

Un modèle appris devient intéressant quand la formule n'est pas connue, ou quand chaque mesure coûte cher. Ce que je retiens : toujours comparer un réseau de neurones à la méthode la plus simple avant de l'utiliser.

## Étape 2 : l'effet du pas

![Coût à chaque itération, pour trois pas](figure_etape2.png)

Avec un pas de 0,1, la descente de gradient rejoint la solution directe. Avec 0,01, elle n'est pas encore arrivée après 60 itérations. Avec 1,05, elle diverge.

## Étape 3 : reconnaître le surapprentissage

![Erreur selon le degré, et courbes obtenues](figure_etape3.png)

Plus le degré monte, plus l'erreur baisse sur les 15 mesures d'entraînement. Mais au degré 12, l'erreur de validation remonte à 10° : le modèle a appris le bruit. Une régularisation (ridge) la ramène à 2,2°.

## Lancer les programmes

```bash
pip install numpy matplotlib scikit-learn torch
python comparaison.py
```

Les étapes 1 à 4 n'ont besoin que de NumPy et Matplotlib. `comparaison.py` prend environ une minute.

## Suite

Reprendre la question avec 16 antennes, en commençant par une méthode sans IA, toujours sur des mesures simulées.
