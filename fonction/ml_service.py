import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib, uuid, os, datetime

class MLDataGenerator:
    def __init__(self, n_rows: int = 1000, seed: int = 42):
        self.n_rows = n_rows
        self.seed = seed
        np.random.seed(self.seed)

    def generate(self) -> pd.DataFrame:
        # Variables numériques
        x = {f"x{i}": np.random.normal(0,1,self.n_rows) for i in range(1,7)}

        # Variable catégorielle
        segment = np.random.choice(["A","B","C"], size=self.n_rows)

        # Target binaire déséquilibré (70/30)
        target = np.random.choice([0,1], size=self.n_rows, p=[0.7,0.3])

        df = pd.DataFrame({**x, "segment": segment, "target": target})
        df.attrs["dataset_id"] = str(uuid.uuid4())
        return df



MODELS_LR_FOLDER = "models_lr"
os.makedirs(MODELS_LR_FOLDER, exist_ok=True)

MODELS_RF_FOLDER = "models_rf"
os.makedirs(MODELS_RF_FOLDER, exist_ok=True)

class MLService:
    def __init__(self):
        self.models = {}  # modèle en mémoire

    def train(self, df: pd.DataFrame, target_col: str, model_type: str):
        """
        Entraîne un modèle supervisé sur un dataset déjà nettoyé et encodé.
        """
        X = df.drop(columns=[target_col])
        y = df[target_col]

        # Créer le modèle
        if model_type == "logreg":
            model = LogisticRegression(max_iter=500)
        elif model_type == "rf":
            model = RandomForestClassifier(n_estimators=100)
        else:
            raise ValueError("model_type must be 'logreg' or 'rf'")

        # Entraînement
        model.fit(X, y)

        # Métriques sur le training set
        y_pred = model.predict(X)
        y_proba = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else None

        metrics = {
            "accuracy": accuracy_score(y, y_pred),
            "precision": precision_score(y, y_pred),
            "recall": recall_score(y, y_pred),
            "f1": f1_score(y, y_pred),
            "auc": roc_auc_score(y, y_proba) if y_proba is not None else None
        }

        # Générer un ID et sauvegarder le modèle
        model_id = str(uuid.uuid4())
        # model_file = os.path.join(MODELS_FOLDER, f"{model_id}.joblib")
        # joblib.dump(model, model_file)

        # Stocker info en mémoire
        self.models[model_id] = {
            "model": model,
            "model_type": model_type,
            "dataset_columns": list(X.columns),
            "target_col": target_col,
            "metrics": metrics,
            "train_date": datetime.datetime.now().isoformat(),
            "model_file": os.path.join(MODELS_LR_FOLDER if model_type == "logreg" else MODELS_RF_FOLDER, f"{model_id}.joblib")
        }

        joblib.dump(self.models[model_id], self.models[model_id]["model_file"])

        return model_id, metrics, list(X.columns)

    def predict(self, model_id: str, df: pd.DataFrame):
        # Charger depuis disque si pas en mémoire
        model_path_lr = os.path.join("models_lr", f"{model_id}.joblib")
        model_path_rf = os.path.join("models_rf", f"{model_id}.joblib")
        if os.path.exists(model_path_lr):
            model_entry = joblib.load(model_path_lr)  # dict complet
        elif os.path.exists(model_path_rf):
            model_entry = joblib.load(model_path_rf)  # dict complet
        else:
            raise ValueError("Model not found")

        # Récupérer le modèle
        model = model_entry["model"]

        # Sélectionner les colonnes utilisées lors de l'entraînement
        X = df[model_entry["dataset_columns"]]

        # Prédiction
        y_pred = model.predict(X)
        y_proba = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else None

        return {
            "pred": y_pred.tolist(),
            "proba": y_proba.tolist() if y_proba is not None else None
        }

    def get_metrics(self, model_id: str):
        info = self.models.get(model_id)
        if not info:
            raise ValueError("Model not found")
        return info["metrics"]

    def get_model_info(self, model_id: str):
        info = self.models.get(model_id)
        if not info:
            raise ValueError("Model not found")
        return {
            "model_type": info["model_type"],
            "train_date": info["train_date"],
            "dataset_columns": info["dataset_columns"],
            "target_col": info["target_col"],
            "metrics": info["metrics"]
        }


