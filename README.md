# Projet Machine Learning – Prédiction du prix de location d'un appartement

## 1. Présentation

Ce projet consiste à développer un modèle de Machine Learning capable de prédire le prix de location d'un appartement à partir de ses caractéristiques.

## 2. Objectifs

- Explorer et comprendre les données immobilières.
- Nettoyer et préparer les données.
- Identifier les variables explicatives du prix.
- Construire plusieurs modèles de régression.
- Évaluer et comparer les performances.
- Identifier le modèle le plus performant.

## 3. Organisation du projet

- `data/` : données du projet.
- `notebooks/` : notebooks Jupyter.
- `src/` : scripts Python.
- `models/` : modèles entraînés.
- `reports/` : graphiques et résultats.
- `requirements.txt` : dépendances Python.

### Données

Un seul dataset est utilisé : `data/raw/apartments_for_rent_classified_10K.csv` (10 000 annonces).
Il est versionné sur GitHub : un `git pull` suffit pour l'avoir. Les fichiers de `data/processed/`
ne sont **pas** sur GitHub : chacun les régénère en exécutant le notebook de prétraitement.

### Notebooks (à exécuter dans l'ordre)

| Notebook | Étape | Entrée | Sortie |
|---|---|---|---|
| `01_exploration_donnees.ipynb` | EDA | `data/raw/…10K.csv` | constats, graphiques |
| `02_pretraitement.ipynb` | Prétraitement | `data/raw/…10K.csv` | `data/processed/apartments_clean.csv` |
| `03_modelisation.ipynb` | Modélisation | `data/processed/apartments_clean.csv` | modèles entraînés |

Règle contre les fuites de données : le notebook 02 n'applique que des règles fixes (doublons,
filtres, création et encodage de variables). Tout ce qui est calculé à partir des données
(imputation par la médiane, fréquence des villes, standardisation) se fait dans le notebook 03,
après le découpage train/test, sur le train uniquement.

### Lancer le projet

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook                   # puis ouvrir les notebooks dans l'ordre
```

## 4. Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## 5. Équipe

Le projet est  réalisé par un groupe de 5 apprenants dans le cadre de la formation en Intelligence Artificielle à Orange Digital Center.
Fatoumata Dia
Khadidiatou Ngom
Baye Aboul Aziz Seck
Baye Serigne Seck
Alassane Mbengue

## 6. Méthodologie

1. Compréhension du problème.
2. Collecte des données.
3. Analyse exploratoire.
4. Prétraitement.
5. Modélisation.
6. Évaluation.
7. Interprétation des résultats.

## 7. Répartition du travail entre les 5 membres
Khadidiatou Ngom– Chef de projet
Coordination

- Créer et administrer le dépôt GitHub.
- Organiser les tâches.
- Rechercher et sélectionner le dataset.
- Vérifier la cohérence du travail.
- Assembler le notebook final.

Khadidiatou Ngom– Exploration des données
EDA

- Importer les données avec Pandas.
- Examiner les dimensions et les types de variables.
- Analyser les statistiques descriptives.
- Produire les visualisations.
- Identifier les valeurs aberrantes et les relations entre variables.

Baye Serigne Seck– Prétraitement
Data preprocessing

- Gérer les valeurs manquantes.
- Traiter les doublons.
- Encoder les variables catégorielles.
- Normaliser ou standardiser si nécessaire.
- Préparer les variables explicatives X et la cible y.

Fatoumata Dia – Modélisation
Machine Learning

- Effectuer le découpage Train/Test.
- Construire les modèles de régression.
- Entraîner les modèles.
- Ajuster les hyperparamètres.
- Comparer les performances des modèles.

Baye Abdoul Aziz Seck – Évaluation et interprétation
Evaluation

- Calculer MAE, MSE, RMSE et R².
- Comparer les résultats.
- Analyser les erreurs de prédiction.
- Identifier le meilleur modèle.
- Rédiger les conclusions et les limites du projet.
