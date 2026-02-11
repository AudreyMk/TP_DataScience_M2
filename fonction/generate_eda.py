import pandas as pd
import numpy as np
import uuid

class EDADatasetGenerator:
    def __init__(self, n, seed=None):
        self.n = n
        if seed is not None:
            np.random.seed(seed)

    # Générer dataset de base
    def generate_base(self):
        return pd.DataFrame({
            "age": np.random.randint(18, 70, self.n),
            "income": np.random.normal(50000, 15000, self.n),
            "spend": np.random.uniform(100, 1000, self.n),
            "visits": np.random.poisson(10, self.n),
            "segment": np.random.choice(["A", "B", "C"], self.n),
            "channel": np.random.choice(["web", "store", "app"], self.n),
            "churn": np.random.choice([0, 1], self.n)
        })

    # Injection de NA légers (5-10%)
    def inject_missing(self, df, col, pct_min=0.05, pct_max=0.1):
        pct = np.random.uniform(pct_min, pct_max)
        idx = df.sample(frac=pct).index
        df.loc[idx, col] = np.nan

    # Injection d'outliers pour income (1-2%)
    def inject_outliers(self, df, col="income", pct_min=0.01, pct_max=0.02, factor=3):
        pct = np.random.uniform(pct_min, pct_max)
        n_out = int(len(df) * pct)
        idx = df.sample(n_out).index
        df.loc[idx, col] *= factor

    # Générer dataset complet avec défauts
    def generate(self):
        df = self.generate_base()

        # Missing
        for col in ["age", "income", "spend", "visits"]:
            self.inject_missing(df, col)

        # Outliers
        self.inject_outliers(df, "income")

        return df
    
    
