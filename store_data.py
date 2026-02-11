import os
import pandas as pd

DATA_FOLDER = "stored_datasets"
os.makedirs(DATA_FOLDER, exist_ok=True)

DATA_FOLDER_CLEAN = "stored_datasets_clean"
os.makedirs(DATA_FOLDER_CLEAN, exist_ok=True)

DATA_FOLDER_CLEAN_group = "stored_datasets_clean_group"
os.makedirs(DATA_FOLDER_CLEAN_group, exist_ok=True)


def save_dataset(df: pd.DataFrame, dataset_id: str):
    """Sauvegarde un DataFrame en fichier Parquet."""
    path = os.path.join(DATA_FOLDER, f"{dataset_id}.parquet")
    df.to_parquet(path, index=False)

def save_dataset_clean(df: pd.DataFrame, dataset_id: str):
    """Sauvegarde un DataFrame en fichier Parquet."""
    path = os.path.join(DATA_FOLDER_CLEAN, f"{dataset_id}.parquet")
    df.to_parquet(path, index=False)

def save_dataset_clean_group(df: pd.DataFrame, dataset_id: str):
    """Sauvegarde un DataFrame ou une liste de dicts en fichier Parquet."""
    path = os.path.join(DATA_FOLDER_CLEAN_group, f"{dataset_id}.parquet")
    if isinstance(df, list):
        df = pd.DataFrame(df)
    df.to_parquet(path, index=False)

def load_dataset(dataset_id: str) -> pd.DataFrame:
    """Charge un DataFrame depuis un fichier Parquet."""
    path = os.path.join(DATA_FOLDER, f"{dataset_id}.parquet")
    if not os.path.exists(path):
        return None
    return pd.read_parquet(path)

def load_dataset_clean(dataset_id: str) -> pd.DataFrame:
    """Charge un DataFrame depuis un fichier Parquet."""
    path = os.path.join(DATA_FOLDER_CLEAN, f"{dataset_id}.parquet")
    if not os.path.exists(path):
        return None
    return pd.read_parquet(path)

def load_dataset_clean_group(dataset_id: str) -> pd.DataFrame:
    """Charge un DataFrame depuis un fichier Parquet."""
    path = os.path.join(DATA_FOLDER_CLEAN_group, f"{dataset_id}.parquet")
    if not os.path.exists(path):
        return None
    return pd.read_parquet(path)