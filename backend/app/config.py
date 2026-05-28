from functools import lru_cache
import json
import os
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()


class Settings:
    def __init__(self) -> None:
        self.app_name = os.getenv("APP_NAME", "AI Face Analysis System")
        self.api_prefix = os.getenv("API_PREFIX", "/api/v1")
        self.upload_dir = Path(os.getenv("UPLOAD_DIR", "backend/app/uploads"))
        self.database_url = os.getenv(
            "DATABASE_URL",
            "postgresql+psycopg://postgres:postgres@localhost:5432/face_ai",
        )
        self.cors_origins = _list_env("CORS_ORIGINS", ["http://localhost:5173", "http://localhost:3000"])
        self.insightface_provider = os.getenv("INSIGHTFACE_PROVIDER", "CPUExecutionProvider")
        self.insightface_ctx_id = int(os.getenv("INSIGHTFACE_CTX_ID", "-1"))
        self.store_unknown_faces = os.getenv("STORE_UNKNOWN_FACES", "true").lower() in {"1", "true", "yes"}


def _list_env(name: str, default: list[str]) -> list[str]:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        value = json.loads(raw)
        if isinstance(value, list):
            return [str(item) for item in value]
    except json.JSONDecodeError:
        pass
    return [item.strip() for item in raw.split(",") if item.strip()]


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    return settings
