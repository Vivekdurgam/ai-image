import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import get_settings
from .db.session import create_db_and_tables
from .routers import analysis, health
from .services.model_registry import model_registry


@asynccontextmanager
async def lifespan(app: FastAPI):
    create_db_and_tables()
    yield


settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description="Production-ready face analysis API with detection, landmarks, embeddings, demographics, and pgvector similarity search.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix=settings.api_prefix, tags=["health"])
app.include_router(analysis.router, prefix=settings.api_prefix, tags=["analysis"])
