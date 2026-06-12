import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    NODE_CALLBACK_URL: str = "http://localhost:4000/internal"
    MODEL_STORE_PATH: str = "./models"
    UPLOAD_PATH: str = "./uploads"
    MAX_EPOCHS: int = 80
    RANDOM_STATE: int = 42

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"

settings = Settings()

# Ensure directories exist
os.makedirs(settings.MODEL_STORE_PATH, exist_ok=True)
os.makedirs(settings.UPLOAD_PATH, exist_ok=True)
