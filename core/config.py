from pydantic_settings import BaseSettings
import torch

class Settings(BaseSettings):
    MODEL_PATH = ""
    MAX_LENGTH = 1028

    HOST = "0.0.0.0"
    PORT = "22268"

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    class Config:
        env_file = ".env"

setting = Settings()        
