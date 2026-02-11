import numpy as np
import pandas as pd

class DatasetGenerator:

    def __init__(self, n, seed):
        self.n = n
        np.random.seed(seed)
    # fonction pour générer un dataset de base 
    def generate_base(self):
        return pd.DataFrame({
            "x1": np.random.normal(50, 10, self.n),
            "x2": np.random.normal(100, 20, self.n),
            "x3": np.random.uniform(0, 1, self.n),
            "segment": np.random.choice(["A", "B", "C"], self.n),
            "target": np.random.choice([0, 1], self.n)
        })

    # injection de données manquantes
    def inject_missing(self, df, col, pct):
        idx = df.sample(frac=pct).index
        df.loc[idx, col] = np.nan

    # injections d'outliers
    def inject_outliers(self, df, col, pct, factor=10):
        n_out = int(len(df) * pct)
        idx = df.sample(n_out).index
        df.loc[idx, col] *= factor

    # injection de doublons
    def inject_duplicates(self, df, pct_min=0.01, pct_max=0.05):
        pct = np.random.uniform(pct_min, pct_max)
        n_dup = int(len(df) * pct)
        return pd.concat([df, df.sample(n_dup)], ignore_index=True)

    # injection de données non numériques dans x2
    def inject_bad_types(self, df, col, pct, value="oops"):
        n_bad = int(len(df) * pct)
        idx = df.sample(n_bad).index
        df.loc[idx, col] = value

    # fonction pour générer le dataset final
    def generate(self):
        df = self.generate_base()

        self.inject_missing(df, "x1", 0.10)
        self.inject_missing(df, "x2", 0.15)
        self.inject_missing(df, "x3", 0.20)

        df = self.inject_duplicates(df)

        self.inject_outliers(df, "x1", 0.02)
        self.inject_outliers(df, "x2", 0.01)

        self.inject_bad_types(df, "x2", 0.01)

        # data_json = df.to_dict(orient="records")

        return df

    # Fonction de nettoyage simple
    def clean_dataset(self):
        df = self.generate()
        df["x2"] = pd.to_numeric(df["x2"], errors="coerce")
        for col in ["x1","x2","x3"]:
            if df[col].isna().sum() > 0:
                df[col].fillna(df[col].mean(), inplace=True)

        df = df.drop_duplicates(ignore_index=True)

        return df
    

