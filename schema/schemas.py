from pydantic import BaseModel

class DatasetRequest(BaseModel):
    phase: str
    seed: int
    n: int


class CleanRequest(BaseModel):
    dataset_id: str
    impute_strategy: str = "mean"
    outlier_strategy: str = "clip"
    categorical_strategy: str = "one_hot"


class TransformRequest(BaseModel):
    dataset_id: str        # ID du dataset sale à nettoyer
    cleaner_id: str 

