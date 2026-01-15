from pydantic import BaseModel, Field


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to embed")

class EmbeddingResponse(BaseModel):
    embedding: list[float] = Field(..., description="Generated text embedding")
    dimension: int = Field(..., description="Dimension of the embedding vector")