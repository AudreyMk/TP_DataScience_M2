import numpy as np
import pandas as pd
import uuid
import os
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

class MVDataGenerator:
    def __init__(self, n_rows: int = 1000, random_state: int = 42):
        self.n_rows = n_rows
        self.random_state = random_state
        np.random.seed(self.random_state)

    def generate(self) -> pd.DataFrame:
        """
        Génère un dataset multivarié simulé :
        - 8 variables numériques : x1..x8
        - 3 clusters simulés
        - corrélations (ex : x5 ≈ x1 + bruit)
        - NA faibles
        """

        # Créer 3 clusters
        cluster_sizes = [self.n_rows // 3] * 2  # 2 premiers clusters
        cluster_sizes.append(self.n_rows - sum(cluster_sizes))  # dernier cluster prend le reste
        cluster_labels = np.repeat([0,1,2], cluster_sizes)
        np.random.shuffle(cluster_labels)

        # Générer x1..x4 aléatoires par cluster
        x1 = np.random.normal(loc=cluster_labels*5 + 10, scale=2, size=self.n_rows)
        x2 = np.random.normal(loc=cluster_labels*3 + 5, scale=1.5, size=self.n_rows)
        x3 = np.random.normal(loc=cluster_labels*4 + 2, scale=1, size=self.n_rows)
        x4 = np.random.normal(loc=cluster_labels*2 + 8, scale=3, size=self.n_rows)

        # Variables corrélées
        x5 = x1 + np.random.normal(0, 0.5, self.n_rows)  # corrélé à x1
        x6 = x2 + np.random.normal(0, 0.3, self.n_rows)  # corrélé à x2
        x7 = np.random.normal(0,1,self.n_rows)
        x8 = np.random.normal(0,1,self.n_rows)

        # Créer DataFrame
        df = pd.DataFrame({
            "x1": x1, "x2": x2, "x3": x3, "x4": x4,
            "x5": x5, "x6": x6, "x7": x7, "x8": x8,
            "cluster": cluster_labels
        })

        # Ajouter quelques NA aléatoires (2–5%)
        for col in df.columns[:-1]:  # sauf cluster
            mask = np.random.rand(self.n_rows) < 0.03  # 3% de NA
            df.loc[mask, col] = np.nan

        # Ajouter un ID unique pour le dataset
        df.attrs["dataset_id"] = str(uuid.uuid4())

        return df


#### étape 2: PCA #####################################################

def pca_fit_transform(
    df: pd.DataFrame,
    n_components: int = 2,
    scale: bool = True
) -> dict:
    """
    Effectue PCA sur un DataFrame multivarié.
    
    Args:
        df: DataFrame (numérique)
        n_components: nombre de composantes principales
        scale: si True, standardiser les variables avant PCA
    
    Returns:
        dict avec projections, explained_variance_ratio et loadings
    """

    # Sélectionner uniquement les colonnes numériques
    X = df.select_dtypes(include=[np.number])

    # Imputer les NaN avec la moyenne
    X = X.fillna(X.mean())

    # Standardiser si demandé
    if scale:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = X.values

    # Appliquer PCA
    pca = PCA(n_components=n_components)
    components = pca.fit_transform(X_scaled)

    # Construire le DataFrame pour la projection
    projection = pd.DataFrame(
        components,
        columns=[f"PC{i+1}" for i in range(n_components)]
    )

    # Loadings (contributions des variables)
    loadings = pd.DataFrame(
        pca.components_.T,
        index=X.columns,
        columns=[f"PC{i+1}" for i in range(n_components)]
    )

    return {
        "projection": projection,
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "loadings": loadings.to_dict()
    }


#### etape 3: clustering  #####################################################



def kmeans_compute(X: pd.DataFrame, k: int = 3, scale: bool = True):
    """
    Applique KMeans sur un DataFrame.
    - Impute les NaN avec la moyenne
    - Standardise si scale=True
    - Retourne labels, centroids et silhouette score
    """
    X = X.fillna(X.mean())

    # Standardiser si demandé
    if scale:
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = X.values

    # KMeans
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(X_scaled)
    centroids = kmeans.cluster_centers_

    # Convertir les centroids en float pur pour JSON
    centroids_df = pd.DataFrame(centroids, columns=X.columns).astype(float)
    centroids_list = centroids_df.to_dict(orient="records")

    # Silhouette
    sil_score = float(silhouette_score(X_scaled, labels)) if k > 1 else None

    return {
        "labels": labels.tolist(),  # convertir en liste pour JSON
        "centroids": centroids_list,
        "silhouette": sil_score
    }


#### Etape 4: mini rapport ###########################

def mv_report(
    df: pd.DataFrame,
    n_components: int = 2,
    k: int = 3,
    scale: bool = True
):
    # On garde uniquement les variables numériques x1..x8
    X = df.select_dtypes(include="number").drop(columns=["cluster"], errors="ignore")

    # Imputation simple (cohérente avec PCA/KMeans)
    X = X.fillna(X.mean())

    # Scaling
    if scale:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = X.values

    # =====================
    # PCA
    # =====================
    pca = PCA(n_components=n_components)
    pca.fit(X_scaled)

    loadings = pd.DataFrame(
        pca.components_.T,
        index=X.columns,
        columns=[f"PC{i+1}" for i in range(n_components)]
    )

    # Top variables sur PC1 & PC2
    top_pc1 = (
        loadings["PC1"]
        .abs()
        .sort_values(ascending=False)
        .head(3)
        .index
        .tolist()
    )

    top_pc2 = (
        loadings["PC2"]
        .abs()
        .sort_values(ascending=False)
        .head(3)
        .index
        .tolist()
    )

    # =====================
    # KMeans
    # =====================
    kmeans = KMeans(n_clusters=k, random_state=42, n_init="auto")
    labels = kmeans.fit_predict(X_scaled)

    cluster_sizes = (
        pd.Series(labels)
        .value_counts()
        .sort_index()
        .to_dict()
    )

    # =====================
    # Rapport final
    # =====================
    report = {
        "top_variables": {
            "PC1": top_pc1,
            "PC2": top_pc2
        },
        "cluster_sizes": cluster_sizes
    }

    return report