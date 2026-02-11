from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import joblib, uuid, os, datetime
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance as sk_permutation_importance

def tune_model(X, y, model_type: str, search: str, cv: int):
    if model_type == "logreg":
        model = LogisticRegression(max_iter=500)
        param_grid = {
            "C": [0.01, 0.1, 1, 10],
            "penalty": ["l2"],
            "solver": ["lbfgs"]
        }

    elif model_type == "rf":
        model = RandomForestClassifier(random_state=42)
        param_grid = {
            "n_estimators": [50, 100, 200],
            "max_depth": [None, 5, 10],
            "min_samples_split": [2, 5]
        }
    else:
        raise ValueError("model_type invalide")

    if search == "grid":
        searcher = GridSearchCV(
            model, param_grid, cv=cv, scoring="f1", n_jobs=-1
        )
    elif search == "random":
        searcher = RandomizedSearchCV(
            model, param_grid, cv=cv, n_iter=10, scoring="f1", n_jobs=-1, random_state=42
        )
    else:
        raise ValueError("search must be grid or random")

    searcher.fit(X, y)

    # Préparer le dictionnaire pour la sauvegarde
    best_model_dict = {
        "best_model": searcher.best_estimator_,
        "model_type": model_type,
        "dataset_columns": list(X.columns) if hasattr(X, 'columns') else None,
        "target_col": y.name if hasattr(y, 'name') else None,
        "best_params": searcher.best_params_,
        "cv_results": searcher.cv_results_
    }

    return best_model_dict


##  TP5 - Etape 2: mesurer l'importance des features  ############

"""L’importance des variables est calculée à partir de la réduction moyenne 
d’impureté dans les arbres du Random Forest. 
Les résultats montrent que les variables numériques x3 et x1 sont les plus 
discriminantes, tandis que certaines modalités catégorielles comme segment_B 
contribuent également à la décision."""

models = {}
def feature_importance(model_id: str, top_k: int = 5):
# Charger le modèle s’il n’est pas en mémoire
    if model_id not in models:
        model_path = os.path.join("best_models", f"{model_id}.joblib")
        if not os.path.exists(model_path):
            raise ValueError("Model not found")
        models[model_id] = joblib.load(model_path)
        if isinstance(models[model_id], list):
            models[model_id] = models[model_id][0]


    # Récupérer les infos du modèle
    model_info = models[model_id]
    model = model_info["model"]
    feature_names = model_info["dataset_columns"]
    model_type = model_info["model_type"]

    # Calculer l'importance selon le type de modèle
    if model_type == "rf":  # Random Forest
        importances = model.feature_importances_

    elif model_type == "logreg":  # Logistic Regression
        importances = np.abs(model.coef_[0])

    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    # Construire le DataFrame trié
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False)

    # Retourner top_k features
    return importance_df.head(top_k).to_dict(orient="records"), model_type


### TP5 - Etape 3: permutation importance  ############

def permutation_importance(model_id: str, df: pd.DataFrame, target_col: str, n_repeats: int = 5):

    # Charger modèle si nécessaire
    if model_id not in models:
        model_path = os.path.join("best_models", f"{model_id}.joblib")
        if not os.path.exists(model_path):
            raise ValueError("Model not found")
        models[model_id] = joblib.load(model_path)

    model_info = models[model_id]
    model = model_info["model"]
    feature_names = model_info["dataset_columns"]

    # Séparer X et y
    X = df[feature_names]
    y = df[target_col]

    # Permutation importance sklearn
    result = sk_permutation_importance(
        model,
        X,
        y,
        n_repeats=n_repeats,
        scoring="f1",
        random_state=42
    )

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": result.importances_mean
    }).sort_values("importance", ascending=False)

    return importance_df.to_dict(orient="records")


## etape 4: mini rapport  ############

def explain_instance(model_id: str, row: pd.DataFrame):
    """
    Explique la prédiction d'une seule instance.
    row: DataFrame d'une seule ligne, déjà encodée/preprocessed
    """
    # Charger modèle si nécessaire
    if model_id not in models:
        model_path = os.path.join("best_models", f"{model_id}.joblib")
        if not os.path.exists(model_path):
            raise ValueError("Model not found")
        models[model_id] = joblib.load(model_path)

    model_info = models[model_id]
    model = model_info["model"]
    feature_names = model_info["dataset_columns"]
    model_type = model_info["model_type"]

    X_row = row[feature_names]

    explanation = []

    if model_type == "logreg":
        coefs = model.coef_[0]
        for f, c in zip(feature_names, coefs):
            contribution = c * X_row[f].values[0]
            explanation.append({"feature": f, "contribution": contribution})

    elif model_type == "rf":
        # Pour chaque feature, permuter la valeur unique et mesurer impact sur prediction
        base_pred = model.predict(X_row)[0]
        for f in feature_names:
            X_perm = X_row.copy()
            X_perm[f] = np.random.permutation(X_perm[f])
            pred_perm = model.predict(X_perm)[0]
            impact = int(base_pred != pred_perm)  # 1 si changement, 0 sinon
            explanation.append({"feature": f, "impact": impact})

    else:
        raise ValueError("Unsupported model type")

    # Trier par importance absolue pour Logistic Regression, ou impact pour RF
    explanation_sorted = sorted(explanation, key=lambda x: abs(x.get("contribution", x.get("impact", 0))), reverse=True)

    return {
        "model_id": model_id,
        "model_type": model_type,
        "explanation": explanation_sorted
    }





