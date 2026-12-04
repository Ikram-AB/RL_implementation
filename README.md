# Régression linéaire par descente de gradient — prix des maisons (Ames)

Projet du module **Algorithmique et Python** : implémentation « à la main » d'une
régression linéaire par descente de gradient, sous forme de **package Python
installable**, puis application à la prédiction du prix des maisons.

## Contenu du projet

```
RL_implementation/
├── data/
│   ├── train.csv              # données (à télécharger, non versionnées)
│   └── data_description.txt   # description des 79 variables
├── gradient_pkg/              # le package Python
│   ├── gradient/
│   │   ├── __init__.py
│   │   └── gradient_descent.py   # la classe GradientDescent
│   ├── test/
│   │   └── test_gradient.py      # tests unitaires (pytest)
│   ├── doc/                      # documentation Sphinx
│   ├── pyproject.toml
│   └── README.rst
├── Ames_regression.ipynb      # analyse complète (EDA, tests, modèles)
└── environment.yml            # environnement conda du projet
```

## La classe `GradientDescent`

| Méthode | Rôle |
|---|---|
| `fit` | entraîne le modèle par descente de gradient |
| `predict` | prédit la sortie pour de nouvelles données |
| `score` | calcule le coefficient de détermination R² |
| `plot` | trace la courbe de convergence de la fonction de coût |
| `plot_weights` | trace le poids de chaque variable |

Options : régularisation **Ridge**, **Lasso** ou **Elastic Net** (`penalty`, `lmb`, `rho`),
centrage-réduction des données (`normalize`), nombre maximal d'itérations (`max_iter`).

## Installation

```bash
# 1. créer et activer l'environnement
conda env create --file environment.yml
conda activate gradient

# 2. installer le package (mode développement)
pip install -e gradient_pkg
```

## Données

Jeu *House Prices – Advanced Regression Techniques* (Kaggle) :
https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data

Télécharger `train.csv` et le placer dans le dossier `data/`.

## Utilisation

```python
from gradient import GradientDescent

model = GradientDescent(penalty='lasso', lmb=5, alpha=0.05, normalize=True)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print(model.score(y_test, predictions))
model.plot()
```

## Tests

```bash
cd gradient_pkg
pytest test -v
```

## Documentation

```bash
cd gradient_pkg/doc
make html
open _build/html/index.html
```

## Principaux résultats

- R² sur le jeu de test : environ **0,90**, avec une erreur médiane d'environ **6 %** sur le prix.
- Régression classique, Ridge, Lasso et Elastic Net ont des performances équivalentes.
- Lasso met environ la moitié des coefficients à zéro : il sélectionne les variables utiles.
- Variables les plus influentes : surface habitable, qualité générale, année de construction.
