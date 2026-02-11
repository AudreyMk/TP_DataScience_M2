# 🚀 API Data Science - Projet Fil Rouge (5 TPs)

API REST complète construite avec **FastAPI** pour couvrir l'ensemble du parcours data science : nettoyage, analyse exploratoire (EDA), analyse multivariée (PCA/clustering), machine learning et explicabilité.

---

## 📋 Vue d'ensemble

Ce projet implémente **5 phases d'un projet data science** via une API unique :

| Phase | Description | Endpoints |
|-------|-------------|-----------|
| **TP1 - Clean** | Nettoyage de données (NA, doublons, outliers) | `/clean/*` |
| **TP2 - EDA** | Statistiques, groupby, corrélations, visualisations | `/eda/*` |
| **TP3 - MV** | PCA, clustering K-Means, analyse multivariée | `/mv/*` |
| **TP4 - ML** | Entraînement modèles (LogReg, RandomForest) | `/ml/*` |
| **TP5 - ML2** | Tuning, importance features, explicabilité | `/ml2/*` |

---

## 🚀 Démarrage rapide

### Installation

```bash
# Cloner le projet
git clone https://github.com/TON-USERNAME/api-data-science-tp.git
cd api-data-science-tp

# Installer les dépendances
pip install -r requirements.txt

# Lancer le serveur
fastapi dev data_app.py
```

### Accéder à l'API

- **Documentation interactive** : [http://localhost:8000/docs](http://localhost:8000/docs)
- **Alternative ReDoc** : [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## 📖 Documentation complète

👉 **[Voir le guide détaillé](README_COMPLET.md)** pour :
- Instructions d'installation complètes
- Guide étape par étape pour tester chaque TP
- Exemples de requêtes pour tous les endpoints
- Checklist de tests

---

## 🔧 Technologies utilisées

- **FastAPI** - Framework API moderne et performant
- **Pandas & NumPy** - Manipulation et analyse de données
- **Scikit-learn** - Machine learning
- **Plotly** - Visualisations interactives
- **Joblib** - Sérialisation de modèles
- **Fastparquet** - Stockage efficace (format Parquet)

---

## 📁 Structure du projet

```
API/
├── data_app.py              # Point d'entrée principal (tous les endpoints)
├── fonction/                # Services métier (génération, nettoyage, EDA, ML)
├── schema/                  # Schémas Pydantic (validation des requêtes)
├── store_data.py            # Sauvegarde/chargement des datasets
├── requirements.txt         # Dépendances Python
└── README_COMPLET.md        # Documentation détaillée
```

---

## ✅ Exemple d'utilisation

### 1. Générer un dataset
```bash
POST /dataset/generate
{
  "phase": "ml",
  "seed": 42,
  "n": 1000
}
```

### 2. Nettoyer le dataset
```bash
POST /clean/fit
POST /clean/transform
```

### 3. Entraîner un modèle
```bash
POST /ml/train
{
  "dataset_id": "...",
  "target_col": "target",
  "model_type": "rf"
}
```

### 4. Faire des prédictions
```bash
POST /ml/predict
{
  "model_id": "...",
  "data": [...]
}
```

---

## 📊 Fonctionnalités principales

✅ Génération de datasets synthétiques reproductibles  
✅ Nettoyage automatique (imputation, outliers, doublons)  
✅ Analyse exploratoire complète (stats, groupby, corrélations)  
✅ PCA et clustering K-Means  
✅ Entraînement de modèles ML (LogReg, RandomForest)  
✅ Tuning d'hyperparamètres (GridSearch, RandomSearch)  
✅ Explicabilité (importance des features, permutation)  
✅ Stockage persistant (Parquet + Joblib)  

---

## 📚 Documentation

- **[Guide complet d'utilisation](README_COMPLET.md)** - Guide détaillé étape par étape
- **[Évaluation de la structure](EVALUATION_STRUCTURE.md)** - Analyse de l'architecture
- **[Guide Git](GUIDE_GIT.md)** - Comment mettre le projet sur GitHub

---

## 🎓 Contexte académique

Projet réalisé dans le cadre du cours de Data Science (M2) - 5 TPs intégrés dans une API unique.

---

## 📝 Licence

Projet académique - Master 2 Data Science

---

**Auteur** : Projet TP Data Science M2  
**Date** : Février 2026
