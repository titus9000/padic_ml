# padic_ml
Statistical learning via the p-adic fields : a complementary approach to machine learning on real-valued data

## Idée

Un texte (ou tout objet hérité du binaire) est représenté par un entier 257-adique tronqué,
z = a₀ + a₁·257 + a₂·257² + …, dont le chiffre a₀ porte l'information la plus importante.
257 est le plus petit premier au-dessus de 256 : un chiffre par octet, plus un symbole de remplissage (0).
La distance |z − z'|₂₅₇ = 257^(−v), où v est la longueur du préfixe commun, est ultramétrique,
et les boules p-adiques sont les sous-arbres de l'arbre des préfixes.

## Organisation

```
src/padiclearn/
  padic.py      rubans de chiffres, valuation, distance p-adique, détection de période (rationnels p-adiques)
  encodings.py  texte -> ruban : octets bruts, ou trigrammes classés par tf-idf (le plus important d'abord)
  balls.py      PadicBallClassifier : l'analogue ultramétrique des k plus proches voisins
  data.py       chargeurs de jeux de données (cache local dans data/, non versionné)
experiments/
  spam_baselines.py   étape 2b : détection de spam, validation croisée 5 plis, courbes ROC
results/              sorties des expériences (CSV, figures)
tests/                tests unitaires (pytest)
```

## Lancer

```
pip install -e .[dev]
pytest
python experiments/spam_baselines.py
```

## Résultats : SMS Spam Collection (5 574 SMS, 13,4 % de spam)

Validation croisée stratifiée en 5 plis, graine 0, k = 5. Détail dans `results/spam_cv.csv`, courbes dans `results/spam_roc.png`.

| Modèle | Famille | AUC ROC | F1 |
| --- | --- | --- | --- |
| Random forest, tf-idf trigrammes | réel | 0,997 ± 0,002 | 0,942 |
| Linéaire (régression logistique), tf-idf trigrammes | réel | 0,994 ± 0,004 | 0,952 |
| kNN cosinus, tf-idf trigrammes | réel | 0,975 ± 0,010 | 0,922 |
| kNN Levenshtein, octets | chaîne | 0,937 ± 0,008 | 0,826 |
| Random forest sur les chiffres du ruban tf-idf | 257-adique | 0,931 ± 0,014 | 0,757 |
| kNN Hamming, octets | chaîne | 0,915 ± 0,018 | 0,690 |
| Boules 257-adiques, octets bruts (N = 64) | 257-adique | 0,854 ± 0,013 | 0,588 |
| Boules 257-adiques, ruban tf-idf (8 trigrammes) | 257-adique | 0,768 ± 0,024 | 0,420 |

Lecture : les représentations 257-adiques *fixées à la main* sont en dessous des lignes de base réelles.
La distance de préfixe est trop rigide : un seul chiffre de tête différent envoie deux messages à distance maximale.
C'est l'argument pour l'étape 2c : apprendre le ruban (tête de sortie p-adique sur un encodeur classique)
au lieu de le fixer.
