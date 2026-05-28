from fastapi import FastAPI
from src.api.routes import router as analyze_router

app = FastAPI(
    title="Human-Like Facial Attribute Analysis",
    description="A robust, failure-aware facial attribute analysis API.",
    version="2.0.0"
)

app.include_router(analyze_router, prefix="/api/v1")

@app.get("/health")
def health_check():
    return {"status": "healthy", "version": "2.0.0"}
