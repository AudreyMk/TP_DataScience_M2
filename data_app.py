from fastapi import FastAPI, Query, APIRouter, HTTPException
from httpcore import request
from fonction.generate_data import DatasetGenerator
from schema.schemas import CleanRequest, DatasetRequest
import uuid
from fonction.cleaner import fit_cleaner, CLEANERS
from fastapi.encoders import jsonable_encoder
from schema.schemas import TransformRequest
from fonction.cleaner import transform_cleaner
from fastapi.encoders import jsonable_encoder
from fonction.cleaner import generate_report
from fonction.generate_eda import EDADatasetGenerator
import pandas as pd
from schema.schema_eda import EDASummaryRequest, GroupByRequest, CorrelationRequest
from fonction.eda_service import eda_summary, eda_groupby, eda_correlation, eda_plots
from store_data import save_dataset, load_dataset, save_dataset_clean, load_dataset_clean, save_dataset_clean_group, load_dataset_clean_group
from fonction.mv_service import MVDataGenerator, pca_fit_transform, kmeans_compute, mv_report
from schema.schema_mv import PCARequest
from fonction.ml_service import MLDataGenerator, MLService
from schema.schema_ml import MLTrainRequest, MLPredictRequest, TuneRequest, PermutationImportanceRequest, ExplainInstanceRequest
import joblib
from fonction.ml_tuning_service import tune_model, feature_importance, permutation_importance, explain_instance
import os


app = FastAPI()

DATASETS = {}
@app.post("/dataset/generate")
def generate_dataset(request: DatasetRequest):

    generator_clean = DatasetGenerator(n=request.n, seed=request.seed)
    generator_eda = EDADatasetGenerator(n=request.n, seed=request.seed)
    generator_ml = MLDataGenerator(n_rows=request.n, seed=request.seed)
    generator_mv = MVDataGenerator(n_rows=request.n, random_state=request.seed)
    if request.phase == "clean":
        df = generator_clean.clean_dataset()
    elif request.phase == "dirty":
        df = generator_clean.generate()
    elif request.phase == "eda":
        df = generator_eda.generate()
    elif request.phase == "mv":
        df = generator_mv.generate()
    elif request.phase == "ml":
        df = generator_ml.generate()
    else:
        return {"error": "Invalid phase. Use 'clean', 'dirty', 'eda', 'mv', or 'ml'."}
    
    dataset_id = str(uuid.uuid4())
    if request.phase == "mv":
        df.attrs["dataset_id"] = dataset_id
        save_dataset(df, dataset_id)
    else:
        save_dataset(df, dataset_id)

    # Stocker le dataset dans le dictionnaire global
    DATASETS[dataset_id] = df
    #df_safe = df.where(pd.notna(df), None)

    # Nettoyer les valeurs NaN, inf, -inf pour la compatibilité JSON
    df_safe = df.replace([pd.NA, pd.NaT, float('nan'), float('inf'), float('-inf')], None)
    df_safe = df_safe.where(pd.notna(df_safe), None)
    reponse = {
        "dataset_id": dataset_id,
        "rows": len(df_safe),
        "columns": list(df_safe.columns),
        "data": df_safe.head(20).to_dict(orient="records")
    }

    return jsonable_encoder(reponse)

@app.post("/clean/fit")
def clean_fit(request: CleanRequest):
    df = load_dataset(request.dataset_id)
    if df is None:
        return {"error": "dataset_id not found"}

    cleaner_id, rules, report_before = fit_cleaner(
        df,
        impute_strategy=request.impute_strategy,
        outlier_strategy=request.outlier_strategy,
        categorical_strategy=request.categorical_strategy
    )

    return {
        "cleaner_id": cleaner_id,
        "rules": rules,
        "report_before": report_before
    }


@app.post("/clean/transform")
def clean_transform(request: TransformRequest):
    df = load_dataset(request.dataset_id)
    if df is None:
        return {"error": "dataset_id not found"}

    cleaner_rules = CLEANERS.get(request.cleaner_id)
    if cleaner_rules is None:
        return {"error": "cleaner_id not found"}

    processed_dataset_id, df_clean, summary = transform_cleaner(df, cleaner_rules)
    save_dataset_clean(df_clean, processed_dataset_id)

    # Stocker le dataset nettoyé
    DATASETS[processed_dataset_id] = df_clean

    # Retour JSON sûr
    return jsonable_encoder({
        "processed_dataset_id": processed_dataset_id,
        "summary": summary,
        "data_sample": df_clean.head(20).to_dict(orient="records")
    })



@app.get("/clean/report/{dataset_id}")
def clean_report(dataset_id: str):
    df = load_dataset_clean(dataset_id)
    if df is None:
        return {"error": "dataset_id not found"}

    report = generate_report(df)
    return jsonable_encoder(report)




####  TP2 : EDA Service ###################################################


@app.post("/eda/summary")
def summary(request: EDASummaryRequest):

    df = load_dataset_clean(request.dataset_id)
    if df is None:
        raise HTTPException(status_code=404, detail="Dataset not found")

    result = {
        "dataset_id": request.dataset_id,
        "variables": eda_summary(df)
    }

    return jsonable_encoder(result)

@app.post("/eda/groupby")
def eda_groupby_endpoint(request: GroupByRequest):
    df = load_dataset_clean(request.dataset_id)
    if df is None:
        return {"error": "dataset_id not found"}

    result = eda_groupby(
        df,
        by=request.by,
        metrics=request.metrics
    )

    print(result[:10])
    save_dataset_clean_group(result, request.dataset_id)
    return {
        "dataset_id": request.dataset_id,
        "grouped_by": request.by,
        "metrics": request.metrics,
        "data": result
    }

### endpoint pour la correlation

@app.post("/eda/correlation")
def eda_correlation_endpoint(request: CorrelationRequest):
    df = load_dataset_clean_group(request.dataset_id)
    if df is None:
        return {"error": "dataset_id not found"}

    result = eda_correlation(df, top_n=request.top_n or 5)
    return result

### atifacts : boxplot, hisogramme ######

@app.post("/eda/plots")
def eda_plots_endpoint(dataset_id: str):
    df = load_dataset_clean(dataset_id)  # charge le dataset nettoyé ou généré
    artifacts = eda_plots(df)
    return {"dataset_id": dataset_id, "artifacts": artifacts}

############ TP3 : API Analyse multivariée : PCA & clustering (phase mv) ############

# étape 2: endpoint fit pca

@app.post("/mv/pca/fit_transform")
def mv_pca(request: PCARequest):
    # Charger le dataset depuis stockage
    df = load_dataset(request.dataset_id)
    if df is None:
        return {"error": "Dataset not found"}
    
    pca_result = pca_fit_transform(df, request.n_components, request.scale)
    
    # Nettoyage pour JSON
    projection_safe = pca_result["projection"].replace([pd.NA, pd.NaT, float('nan')], None)
    
    response = {
        "dataset_id": request.dataset_id,
        "projection": projection_safe.to_dict(orient="records"),
        "explained_variance_ratio": pca_result["explained_variance_ratio"],
        "loadings": pca_result["loadings"]
    }
    
    return jsonable_encoder(response)

# etape 3: endpoint clustering 

@app.post("/mv/cluster/kmeans")
def kmeans_endpoint(dataset_id: str, k: int = 3, scale: bool = True):
    # Charger le dataset
    df = load_dataset(dataset_id)
    if df is None:
        return {"error": f"Dataset {dataset_id} not found"}

    feature_cols = [c for c in df.columns if c.startswith("x")]
    X = df[feature_cols].copy()

    # Calcul KMeans
    result = kmeans_compute(X, k=k, scale=scale)

    # Ajouter labels au dataset et sauvegarder
    df["kmeans_label"] = result["labels"]
    save_dataset_clean_group(df, dataset_id)

    # Ajouter dataset_id dans le résultat
    result["dataset_id"] = dataset_id

    return jsonable_encoder(result)


## etape 4: mini rapport PCA + clustering 
@app.get("/mv/report/{dataset_id}")
def mv_report_endpoint(dataset_id: str):
    df = load_dataset_clean_group(dataset_id)

    if df is None:
        raise HTTPException(status_code=404, detail="Dataset not found")

    report = mv_report(df)

    return {
        "dataset_id": dataset_id,
        "report": report
    }


####### TP4 : API ML : regression linéaire et classification (phase ml) ############

## Etape 1:

# --- Endpoints ---

ml_service = MLService()
@app.post("/ml/train")
def ml_train(request: MLTrainRequest):
    df = load_dataset_clean(request.dataset_id)  # utiliser l'endpoint de transformation TP1
    if df is None:
        return {"error": "Dataset not found"}
    model_id, metrics, features = ml_service.train(df, request.target_col, request.model_type)
    return {
        "model_id": model_id,
        "metrics": metrics,
        "features_used": features
    }

@app.get("/ml/metrics/{model_id}")
def ml_metrics(model_id: str):
    metrics = ml_service.get_metrics(model_id)
    return {"model_id": model_id, "metrics": metrics}

@app.post("/ml/predict")
def ml_predict(request: MLPredictRequest):
    df_new = pd.DataFrame([row.dict() for row in request.data])
    preds = ml_service.predict(request.model_id, df_new)
    return {"model_id": request.model_id, **preds}

@app.get("/ml/model-info/{model_id}")
def ml_model_info(model_id: str):
    info = ml_service.get_model_info(model_id)
    return {"model_id": model_id, **info}



###### TP5: ML Tuning et interprétabilité (optionnel) ############

## etape 1: endpoint tuning
@app.post("/ml2/tune")
def ml2_tune(request: TuneRequest):
    df = load_dataset_clean(request.dataset_id)
    print(df.head())

    X = df.drop(columns=[request.target_col])
    y = df[request.target_col]

    result = tune_model(
        X=X,
        y=y,
        model_type=request.model_type,
        search=request.search,
        cv=request.cv
    )

    # Correction : sauvegarder le dict structuré avec la clé "model" (pas "best_model")
    model_id = str(uuid.uuid4())
    model_path = f"best_models/{model_id}.joblib"
    # Adapter la clé pour compatibilité avec feature_importance
    model_dict = {
        "model": result["best_model"],
        "model_type": result["model_type"],
        "dataset_columns": result["dataset_columns"],
        "target_col": result["target_col"],
        "best_params": result["best_params"],
        "cv_results": result["cv_results"]
    }
    joblib.dump(model_dict, model_path)

    return {
        "best_model_id": model_id,
        "best_params": result["best_params"],
        "cv_results_summary": [
            {
                "mean_f1": result["cv_results"]["mean_test_score"][i],
                "params": result["cv_results"]["params"][i]
            }
            for i in range(min(5, len(result["cv_results"]["params"])))
        ]
    }


## etape 2: endpoint mesure importance features (SHAP ou coefficients) 

@app.get("/ml2/feature-importance/{model_id}")
def feature_importance_endpoint(model_id: str, top_k: int = 5):
    results, model_type = feature_importance(model_id, top_k)
    print(model_type)
    return {
        "model_id": model_id,
        "model_type": model_type,
        "top_features": [
            {"feature": d["feature"], "importance": float(d["importance"])}
            for d in results
        ]
    }


## etape 3: endpoint permutation importance

@app.post("/ml2/permutation-importance")
def permutation_importance_endpoint(request: PermutationImportanceRequest):

    dataset_path = os.path.join("stored_datasets_clean", f"{request.dataset_id}.parquet")

    # Vérifier que le fichier existe
    if not os.path.exists(dataset_path):
        raise HTTPException(status_code=404, detail="Dataset not found")

    # Charger le dataset
    df = pd.read_parquet(dataset_path)
    print(df.head())

    # Appeler le service
    results = permutation_importance(
        model_id=request.model_id,
        df=df,
        target_col=request.target_col,
        n_repeats=request.n_repeats
    )

    return {
        "model_id": request.model_id,
        "n_repeats": request.n_repeats,
        "permutation_importance": results
    }


## etape 4: endpoint mini rapport 

@app.post("/ml2/explain-instance")
def explain_instance_endpoint(request: ExplainInstanceRequest):
    # Transformer la liste de dict en DataFrame
    try:
        df_row = pd.DataFrame(request.data)
        if df_row.shape[0] != 1:
            raise HTTPException(status_code=400, detail="Only one row allowed")
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Appeler le service
    try:
        result = explain_instance(request.model_id, df_row)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))