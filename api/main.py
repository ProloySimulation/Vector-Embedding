from fastapi import FastAPI, HTTPException
from models.bge_model import BGEModel
from core.config import setting
from schemas.request import EmbeddingResponse, TextRequest


bge_model: BGEModel = None

async def lifespan(app: FastAPI):
    global bge_model
    bge_model = BGEModel(model_path=setting.MODEL_PATH, device=setting.DEVICE)
    bge_model.load()

    yield
    bge_model.unload()

app = FastAPI(title="BGE-M3 Embedding API", version="1.0",lifespan=lifespan)

@app.get("/")
async def root():
    return {
        "service": "BGE-M3 Embedding API",
        "version": "1.0",
        "status": "running"
    }

@app.get("/health")
async def health():
    return {
        "status": "healthy" if bge_model and bge_model.is_loaded else "unhealthy",
        "model": "BGE-M3",
        "device": setting.DEVICE
    }

@app.post("/embed", response_model=EmbeddingResponse)
async def embed_text(request: TextRequest):
    
    if not request.text.strip():
        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty"
        )
    
    if not bge_model or not bge_model.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model not available"
        )
    
    try:
        embedding = bge_model.encode(
            request.text,
            max_length=setting.MAX_LENGTH
        )
        
        return EmbeddingResponse(
            embedding=embedding.tolist(),
            dimension=len(embedding)
        )
        
    except Exception as e:
        # logger.error(f"Error generating embedding: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate embedding: {str(e)}"
        )