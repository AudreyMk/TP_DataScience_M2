# API Data Science - Projet Fil Rouge (5 TPs)

API FastAPI complète pour le parcours data science : nettoyage, analyse exploratoire (EDA), analyse multivariée (PCA/clustering), machine learning et tuning/explicabilité.

---


##### pour tester #####
## 🚀 Comment tester maintenant

### Étape 1 : Installe les dépendances
```bash
pip install -r requirements.txt
```

### Étape 2 : Lance le serveur
```bash
fastapi dev data_app.py
```

### Étape 3 : Ouvre Swagger
Va sur [http://localhost:8000/docs](http://localhost:8000/docs)

### Étape 4 : Teste les 5 TPs
Suis le guide dans **README_COMPLET.md**, section "Guide d'utilisation étape par étape".

Exemple rapide pour TP1 (Clean) :
1. POST /dataset/generate → obtiens un dataset_id
2. POST /clean/fit → obtiens un cleaner_id
3. POST /clean/transform → obtiens les données nettoyées
4. GET /clean/report/{dataset_id} → consulte le rapport

---



## 📋 Table des matières

- [Vue d'ensemble](#vue-densemble)
- [Structure du projet](#structure-du-projet)
- [Installation](#installation)
- [Guide d'utilisation étape par étape](#guide-dutilisation-étape-par-étape)
  - [TP1: Nettoyage & Préparation](#tp1-nettoyage--préparation)
  - [TP2: Analyse exploratoire (EDA)](#tp2-analyse-exploratoire-eda)
  - [TP3: Analyse multivariée (PCA & Clustering)](#tp3-analyse-multivariée-pca--clustering)
  - [TP4: Machine Learning Baseline](#tp4-machine-learning-baseline)
  - [TP5: ML Avancé (Tuning & Explicabilité)](#tp5-ml-avancé-tuning--explicabilité)
- [Documentation API](#documentation-api)

---

## 🎯 Vue d'ensemble

Ce projet implémente **5 phases d'un projet data science** via une API REST unique :

1. **Phase Clean** : Nettoyage de données (NA, doublons, outliers, types)
2. **Phase EDA** : Statistiques descriptives, groupby, corrélations, visualisations
3. **Phase MV** : Analyse multivariée (PCA, clustering K-Means)
4. **Phase ML** : Entraînement de modèles baseline (LogReg, RandomForest)
5. **Phase ML2** : Tuning, importance des features, explicabilité

Chaque phase génère ses propres datasets synthétiques reproductibles via un seed.

---

## 📁 Structure du projet

```
API/
├── data_app.py              # Point d'entrée principal (tous les endpoints)
├── store_data.py            # Sauvegarde/chargement des datasets (Parquet)
├── fonction/                # Services métier
│   ├── generate_data.py     # Générateur phase "clean"
│   ├── generate_eda.py      # Générateur phase "eda"
│   ├── cleaner.py           # Nettoyage des données
│   ├── eda_service.py       # Statistiques, groupby, corrélation, plots
│   ├── mv_service.py        # PCA, clustering, rapport multivarié
│   ├── ml_service.py        # Entraînement ML baseline
│   └── ml_tuning_service.py # Tuning, importance, explicabilité
├── schema/                  # Schémas Pydantic (validation des requêtes)
│   ├── schemas.py           # Clean, Transform
│   ├── schema_eda.py        # EDA
│   ├── schema_mv.py         # PCA
│   └── schema_ml.py         # ML, Tuning
├── stored_datasets/         # Datasets générés
├── stored_datasets_clean/   # Datasets nettoyés
├── models_lr/               # Modèles Logistic Regression
├── models_rf/               # Modèles Random Forest
└── best_models/             # Meilleurs modèles (tuning)
```

---

## 🚀 Installation

### Prérequis
- Python 3.12+
- pip

### Étapes

1. **Cloner ou naviguer vers le projet**
   ```bash
   cd c:\Users\jmagnekuate\Desktop\cours_M2_Data\Data_science\API
   ```

2. **Installer les dépendances**
   ```bash
   pip install fastapi uvicorn pandas numpy scikit-learn plotly joblib fastparquet
   ```

3. **Lancer le serveur**
   ```bash
   fastapi dev data_app.py
   ```

4. **Accéder à la documentation interactive**
   Ouvre ton navigateur : [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 📖 Guide d'utilisation étape par étape

### 🧹 TP1: Nettoyage & Préparation

**Objectif** : Nettoyer un dataset sale (NA, doublons, outliers, types incohérents).

#### Étape 1 : Générer un dataset sale
```
POST /dataset/generate
Body:
{
  "phase": "dirty",
  "seed": 42,
  "n": 1000
}
```
✅ **Résultat** : Tu obtiens un `dataset_id` (ex: `abc-123-def`).

#### Étape 2 : Configurer le nettoyeur (fit)
```
POST /clean/fit
Body:
{
  "dataset_id": "abc-123-def",
  "impute_strategy": "mean",
  "outlier_strategy": "clip",
  "categorical_strategy": "one_hot"
}
```
✅ **Résultat** : Tu obtiens un `cleaner_id` et un rapport qualité "avant".

#### Étape 3 : Appliquer le nettoyage (transform)
```
POST /clean/transform
Body:
{
  "dataset_id": "abc-123-def",
  "cleaner_id": "xyz-789"
}
```
✅ **Résultat** : Tu obtiens un `processed_dataset_id` + résumé des transformations.

#### Étape 4 : Consulter le rapport qualité
```
GET /clean/report/{processed_dataset_id}
```
✅ **Résultat** : Missing values, doublons, outliers, types détectés.

---

### 📊 TP2: Analyse exploratoire (EDA)

**Objectif** : Produire des statistiques et graphiques exploitables.

#### Étape 1 : Générer un dataset EDA
```
POST /dataset/generate
Body:
{
  "phase": "eda",
  "seed": 42,
  "n": 1000
}
```
✅ **Résultat** : Nouveau `dataset_id`.

#### Étape 2 : Statistiques descriptives
```
POST /eda/summary
Body:
{
  "dataset_id": "ton-dataset-id"
}
```
✅ **Résultat** : Count, mean, std, min, max, quantiles, missing_rate par variable.

#### Étape 3 : GroupBy agrégé
```
POST /eda/groupby
Body:
{
  "dataset_id": "ton-dataset-id",
  "by": "segment",
  "metrics": ["mean", "median"]
}
```
✅ **Résultat** : Tableau agrégé par segment.

#### Étape 4 : Corrélations
```
POST /eda/correlation
Body:
{
  "dataset_id": "ton-dataset-id",
  "top_n": 5
}
```
✅ **Résultat** : Matrice de corrélation + top paires corrélées.

#### Étape 5 : Générer des graphiques (artifacts)
```
POST /eda/plots?dataset_id=ton-dataset-id
```
✅ **Résultat** : Histogrammes, boxplots, barplots au format Plotly JSON.

---

### 🔍 TP3: Analyse multivariée (PCA & Clustering)

**Objectif** : Réduction de dimension (PCA) et clustering (K-Means).

#### Étape 1 : Générer un dataset multivarié
```
POST /dataset/generate
Body:
{
  "phase": "mv",
  "seed": 42,
  "n": 1000
}
```
✅ **Résultat** : Dataset avec 8 variables numériques (x1..x8) + 3 clusters simulés.

#### Étape 2 : PCA (réduction de dimension)
```
POST /mv/pca/fit_transform
Body:
{
  "dataset_id": "ton-dataset-id",
  "n_components": 2,
  "scale": true
}
```
✅ **Résultat** : Projection (PC1, PC2), variance expliquée, loadings.

#### Étape 3 : Clustering K-Means
```
POST /mv/cluster/kmeans?dataset_id=ton-dataset-id&k=3&scale=true
```
✅ **Résultat** : Labels par ligne, centroids, silhouette score.

#### Étape 4 : Rapport multivarié
```
GET /mv/report/{dataset_id}
```
✅ **Résultat** : Top variables sur PC1/PC2 + tailles des clusters.

---

### 🤖 TP4: Machine Learning Baseline

**Objectif** : Entraîner un modèle supervisé, obtenir métriques et prédictions.

#### Étape 1 : Générer un dataset ML
```
POST /dataset/generate
Body:
{
  "phase": "ml",
  "seed": 42,
  "n": 1000
}
```
✅ **Résultat** : Dataset avec x1..x6, segment, target (0/1).

#### Étape 2 : Nettoyer le dataset (réutiliser TP1)
```
POST /clean/fit
POST /clean/transform
```
✅ **Résultat** : `processed_dataset_id` nettoyé et encodé (one-hot).

#### Étape 3 : Entraîner un modèle
```
POST /ml/train
Body:
{
  "dataset_id": "processed_dataset_id",
  "target_col": "target",
  "model_type": "rf"
}
```
✅ **Résultat** : `model_id` + métriques (accuracy, precision, recall, F1, AUC).

#### Étape 4 : Consulter les métriques
```
GET /ml/metrics/{model_id}
```
✅ **Résultat** : Métriques du modèle.

#### Étape 5 : Prédire sur de nouvelles données
```
POST /ml/predict
Body:
{
  "model_id": "ton-model-id",
  "data": [
    {
      "x1": 0.5,
      "x2": -0.2,
      "x3": 1.0,
      "x4": 0.3,
      "x5": -0.5,
      "x6": 0.8,
      "segment_A": 1,
      "segment_B": 0,
      "segment_C": 0
    }
  ]
}
```
✅ **Résultat** : Prédictions + probabilités.

#### Étape 6 : Info modèle
```
GET /ml/model-info/{model_id}
```
✅ **Résultat** : Type, date, colonnes, métriques.

---

### 🎯 TP5: ML Avancé (Tuning & Explicabilité)

**Objectif** : Optimiser hyperparamètres (GridSearch/RandomSearch) et expliquer les prédictions.

#### Étape 1 : Tuning du modèle
```
POST /ml2/tune
Body:
{
  "dataset_id": "processed_dataset_id",
  "target_col": "target",
  "model_type": "rf",
  "search": "grid",
  "cv": 5
}
```
✅ **Résultat** : `best_model_id` + meilleurs hyperparamètres + résumé CV.

#### Étape 2 : Importance des features
```
GET /ml2/feature-importance/{best_model_id}?top_k=5
```
✅ **Résultat** : Top 5 features les plus importantes.

#### Étape 3 : Permutation importance (modèle-agnostique)
```
POST /ml2/permutation-importance
Body:
{
  "model_id": "best_model_id",
  "dataset_id": "processed_dataset_id",
  "target_col": "target",
  "n_repeats": 10
}
```
✅ **Résultat** : Importance par permutation pour chaque feature.

#### Étape 4 : Explication d'une instance (explicabilité locale)
```
POST /ml2/explain-instance
Body:
{
  "model_id": "best_model_id",
  "instance": {
    "x1": 0.5,
    "x2": -0.2,
    "x3": 1.0,
    "x4": 0.3,
    "x5": -0.5,
    "x6": 0.8,
    "segment_A": 1,
    "segment_B": 0,
    "segment_C": 0
  }
}
```
✅ **Résultat** : Prédiction + contributions de chaque feature (explication locale).

---

## 📚 Documentation API

Une fois le serveur lancé, accède à :
- **Swagger UI** : [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc** : [http://localhost:8000/redoc](http://localhost:8000/redoc)

Tu peux tester tous les endpoints directement depuis Swagger avec l'interface interactive.

---

## ✅ Checklist de test complet

1. ✅ Générer dataset clean + fit + transform + report
2. ✅ Générer dataset EDA + summary + groupby + correlation + plots
3. ✅ Générer dataset MV + PCA + clustering + report
4. ✅ Générer dataset ML + clean + train + metrics + predict + model-info
5. ✅ Tuning + feature-importance + permutation + explain-instance

---

## 🛠️ Dépendances principales

- **FastAPI** : Framework API
- **Uvicorn** : Serveur ASGI
- **Pandas** : Manipulation de données
- **NumPy** : Calculs numériques
- **Scikit-learn** : Machine learning
- **Plotly** : Visualisations interactives
- **Joblib** : Sérialisation de modèles
- **Fastparquet** : Sauvegarde Parquet

---

**Auteur** : Projet TP Data Science M2  
**Date** : Février 2026  
**Version** : 1.0





