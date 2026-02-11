import pandas as pd
import uuid

# dictionnaire global pour stocker les cleaners
CLEANERS = {}

def fit_cleaner(df: pd.DataFrame, impute_strategy="mean", outlier_strategy="clip", categorical_strategy="one_hot"):
    """
    Analyse le dataset et crée un "pipeline" de nettoyage (cleaner).
    """
    rules = {}

    # Missing values
    missing = df.isna().sum().to_dict()
    rules["missing"] = {col: impute_strategy for col in df.columns if missing[col] > 0}

    # Outliers simples (1% et 99% quantile)
    outliers = {}
    for col in df.select_dtypes(include="number").columns:
        q1 = df[col].quantile(0.01)
        q99 = df[col].quantile(0.99)
        outliers[col] = {"lower": q1, "upper": q99, "strategy": outlier_strategy}
    rules["outliers"] = outliers

    # Traitement des Colonnes catégorielles
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    rules["categorical"] = {col: categorical_strategy for col in cat_cols}

    # Créer un cleaner_id et stocker le pipeline
    cleaner_id = str(uuid.uuid4())
    CLEANERS[cleaner_id] = rules

    # Rapport avant nettoyage
    report_before = {
        "missing_values": {k:int(v) for k,v in missing.items()},
        "outliers": {k:int(v) for k,v in {col: sum((df[col] < rules["outliers"][col]["lower"]) | 
                                                (df[col] > rules["outliers"][col]["upper"])) 
                                        for col in outliers}.items()},
        "duplicates": int(df.duplicated().sum()),
        "type_issues": {k:int(v) for k,v in {col: df[col].apply(lambda x: not isinstance(x, (int,float)) if col in df.select_dtypes(include="number") else False).sum() 
                                            for col in df.columns}.items()}
    }


    return cleaner_id, rules, report_before



def transform_cleaner(df: pd.DataFrame, cleaner_rules: dict):
    df_clean = df.copy()
    summary = {"imputations": {}, "outliers_handled": {}, "duplicates_removed": 0}

    # Imputation
    for col, strategy in cleaner_rules.get("missing", {}).items():
        if strategy == "mean":
            value = df_clean[col].mean()
        elif strategy == "median":
            value = df_clean[col].median()
        else:
            value = None
        n_missing = df_clean[col].isna().sum()
        summary["imputations"][col] = int(n_missing)
        df_clean[col] = df_clean[col].fillna(value)

    # Outliers
    for col, out_rule in cleaner_rules.get("outliers", {}).items():
        lower = out_rule["lower"]
        upper = out_rule["upper"]
        strategy = out_rule["strategy"]
        outliers_mask = (df_clean[col] < lower) | (df_clean[col] > upper)
        n_outliers = outliers_mask.sum()
        summary["outliers_handled"][col] = int(n_outliers)
        if strategy == "clip":
            df_clean[col] = df_clean[col].clip(lower, upper)
        elif strategy == "remove":
            df_clean = df_clean[~outliers_mask]

    # Suppression doublons
    n_duplicates = df_clean.duplicated().sum()
    summary["duplicates_removed"] = int(n_duplicates)
    df_clean = df_clean.drop_duplicates(ignore_index=True)

    # Colonnes catégorielles (one-hot simplifié)
    for col, cat_strategy in cleaner_rules.get("categorical", {}).items():
        if cat_strategy == "one_hot":
            df_clean = pd.get_dummies(df_clean, columns=[col], prefix=[col])

    # Créer un dataset_id pour le dataset nettoyé
    processed_dataset_id = str(uuid.uuid4())

    return processed_dataset_id, df_clean, summary


### générer le rapport 
import pandas as pd

def generate_report(df: pd.DataFrame):
    # Missing values
    missing = {col: int(df[col].isna().sum()) for col in df.columns}

    # Duplicates
    duplicates = int(df.duplicated().sum())

    # Outliers simples (1% et 99% quantile)
    outliers = {}
    for col in df.select_dtypes(include="number").columns:
        lower = df[col].quantile(0.01)
        upper = df[col].quantile(0.99)
        n_out = int(((df[col] < lower) | (df[col] > upper)).sum())
        outliers[col] = n_out

    # Type issues (valeurs non numériques dans les colonnes numériques)
    type_issues = {}
    for col in df.columns:
        if df[col].dtype.kind in 'iuf':  # int/float
            n_bad = int(df[col].apply(lambda x: not isinstance(x, (int,float))).sum())
            type_issues[col] = n_bad
        else:
            type_issues[col] = 0

    report = {
        "missing_values": missing,
        "duplicates": duplicates,
        "outliers": outliers,
        "type_issues": type_issues
    }

    return report
