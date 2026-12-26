# Machine learning en NumPy : corriger la dérive de phase d'une antenne

Quand les composants d'un réseau d'antennes chauffent, la phase de chaque voie se décale. Je cherche à prévoir ce décalage à partir de la température, pour le corriger avec peu de mesures.

J'apprends le machine learning avec ce projet personnel, en suivant un guide pas à pas. Je code moi-même les calculs avec NumPy (prédiction, coût, gradient, régularisation) pour comprendre ce que fait chaque ligne. **Les mesures sont simulées** : la vraie dérive n'a pas encore été mesurée.

| Programme | Ce qu'il fait | Résultat |
|---|---|---|
| `etape1_apprendre_par_essais.py` | Essaie 251 pentes et garde celle qui se trompe le moins | 1,19 ° par °C, pour une vraie valeur de 1,20 |
| `etape2_regression_lineaire.py` | Régression linéaire, par la formule directe puis par descente de gradient | Les deux méthodes donnent la même droite |
| `etape3_bien_evaluer.py` | Choisit le degré d'un polynôme avec des données de validation, puis le vérifie sur un test | Degré 4, erreur de 2,0° sur le test |

## Étape 2 : l'effet du pas

![Coût à chaque itération, pour trois pas](figure_etape2.png)

Avec un pas de 0,1, la descente de gradient rejoint la solution directe. Avec 0,01, elle n'est pas encore arrivée après 60 itérations. Avec 1,05, elle diverge.

## Étape 3 : reconnaître le surapprentissage

![Erreur selon le degré, et courbes obtenues](figure_etape3.png)

Plus le degré monte, plus l'erreur baisse sur les 15 mesures d'entraînement. Mais au degré 12, l'erreur de validation remonte à 10° : le modèle a appris le bruit. Une régularisation (ridge) la ramène à 2,2°.

## Lancer les programmes

```bash
pip install numpy matplotlib
python etape1_apprendre_par_essais.py
```

## Suite

En cours : un premier réseau de neurones codé avec NumPy, puis le même problème avec scikit-learn et PyTorch. Le but est ensuite de calibrer un réseau de 16 antennes, sur des données simulées.
