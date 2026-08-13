import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

# Determine absolute path to the .env file in the workspace root
BASE_DIR = Path(__file__).resolve().parent.parent.parent
ENV_FILE = BASE_DIR / ".env"

class Settings(BaseSettings):
    HOST: str = "127.0.0.1"
    PORT: int = 8000
    MONGO_URI: str = "mongodb://localhost:27017/ambiguity_safe_db"
    JWT_SECRET: str = "super_secret_unbreakable_key_change_me_in_production"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 1440
    UPLOAD_DIR: str = "uploads"
    MAX_FILE_SIZE_MB: int = 10

    # Pydantic settings config to load env variables from the workspace root
    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = Settings()

# Ensure uploads directory is created at the workspace root
UPLOAD_PATH = BASE_DIR / settings.UPLOAD_DIR
os.makedirs(UPLOAD_PATH, exist_ok=True)
