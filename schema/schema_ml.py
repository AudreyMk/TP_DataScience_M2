from fastapi import FastAPI
from pydantic import BaseModel
from typing import Literal

app = FastAPI()


# --- Request schemas ---
class MLTrainRequest(BaseModel):
    dataset_id: str  # dataset déjà nettoyé
    target_col: str
    model_type: str  # "logreg" ou "rf"

class ML_DataRow(BaseModel):
    x1: float
    x2: float
    x3: float
    x4: float
    x5: float
    x6: float
    segment_A: float
    segment_B: float
    segment_C: float

class MLPredictRequest(BaseModel):
    model_id: str
    data: list[ML_DataRow]  # liste de nouvelles lignes


## schema pour le tuning
class TuneRequest(BaseModel):
    dataset_id: str
    target_col: str
    model_type: Literal["logreg", "rf"]
    search: Literal["grid", "random"]
    cv: int = 5


## schema pour le permutation importance
class PermutationImportanceRequest(BaseModel):
    model_id: str
    dataset_id: str
    target_col: str
    n_repeats: int = 5

## schema pour le mini rapport
class ExplainInstanceRequest(BaseModel):
    model_id: str
    data: list  # Liste contenant un seul dict (ligne de features)

