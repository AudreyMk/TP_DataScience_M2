from pydantic import BaseModel

class PCARequest(BaseModel):
    dataset_id: str
    n_components: int = 2
    scale: bool = True