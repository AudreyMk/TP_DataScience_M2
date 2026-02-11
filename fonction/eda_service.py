import pandas as pd
import numpy as np
from itertools import combinations
import plotly.express as px
import pandas as pd
import json
import plotly

def eda_summary(df: pd.DataFrame) -> dict:
    num_df = df.select_dtypes(include="number")

    desc = num_df.describe()
    missing_rate = (df.isna().sum() / len(df)).to_dict()

    summary = {}

    for col in num_df.columns:
        summary[col] = {
            "count": int(desc.loc["count", col]),
            "mean": float(desc.loc["mean", col]),
            "std": float(desc.loc["std", col]),
            "min": float(desc.loc["min", col]),
            "q25": float(desc.loc["25%", col]),
            "median": float(desc.loc["50%", col]),
            "q75": float(desc.loc["75%", col]),
            "max": float(desc.loc["max", col]),
            "missing_rate": float(missing_rate[col]),
        }

    return summary


### Etape 2: fonction groupby  #######
def eda_groupby(df: pd.DataFrame, by, metrics: list):
    """
    Agrégation du dataset par une ou plusieurs variables catégorielles, compatible one-hot encoding.
    """
    # Accepte by en str ou list
    if isinstance(by, str):
        if by in df.columns:
            group_cols = [by]
        else:
            # Cherche les colonnes one-hot encodées
            group_cols = [col for col in df.columns if col.startswith(f"{by}_")]
            if not group_cols:
                raise ValueError(f"Column '{by}' or its one-hot columns not found")
    elif isinstance(by, list):
        group_cols = []
        for col in by:
            if col in df.columns:
                group_cols.append(col)
            else:
                # Ajoute les colonnes one-hot encodées
                oh_cols = [c for c in df.columns if c.startswith(f"{col}_")]
                if oh_cols:
                    group_cols.extend(oh_cols)
                else:
                    raise ValueError(f"Column '{col}' or its one-hot columns not found")
    else:
        raise ValueError("'by' must be a string or a list of strings")

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    agg_dict = {col: metrics for col in numeric_cols}

    grouped = df.groupby(group_cols).agg(agg_dict)

    # Aplatir les colonnes multi-index
    grouped.columns = [
        f"{col}_{metric}" for col, metric in grouped.columns
    ]

    grouped = grouped.reset_index()

    return grouped.to_dict(orient="records")

#### Etape 3: correlation ############


def eda_correlation(df: pd.DataFrame, top_n=5):
    """
    Calcule la matrice de corrélation (Pearson) et retourne les top paires corrélées.
    """
    # Matrice de corrélation
    corr = df.corr(method="pearson")
    corr_clean = corr.replace([np.nan, np.inf, -np.inf], 0)

    # Extraire les top paires corrélées
    corr_pairs = corr_clean.abs().unstack().sort_values(ascending=False)
    corr_pairs = corr_pairs[corr_pairs < 1]  # ignorer diagonal
    corr_pairs = corr_pairs.drop_duplicates()

    # Transformer les tuples en string pour JSON
    top_pairs = {f"{i[0]}-{i[1]}": float(v) for i, v in corr_pairs.head(top_n).items()}

    return {
        "correlation_matrix": corr_clean.to_dict(),  # safe pour JSON
        "top_pairs": top_pairs
    }



#### etape 4: création des artifacts #########################

def eda_plots(df: pd.DataFrame) -> dict:
    artifacts = {}

    # 1️⃣ Histogrammes pour toutes les variables numériques
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    for col in numeric_cols:
        fig = px.histogram(df, x=col, nbins=20)
        artifacts[f"{col}_hist"] = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

    # 2️⃣ Boxplots pour les variables numériques par segment
    if "segment" in df.columns:
        for col in numeric_cols:
            fig = px.box(df, x="segment", y=col)
            artifacts[f"{col}_box"] = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

    # 3️⃣ Barplots pour toutes les variables catégorielles
    categorical_cols = df.select_dtypes(include="object").columns.tolist()
    for col in categorical_cols:
        counts = df[col].value_counts().reset_index()
        counts.columns = [col, "count"]
        fig = px.bar(counts, x=col, y="count")
        artifacts[f"{col}_bar"] = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

    return artifacts




