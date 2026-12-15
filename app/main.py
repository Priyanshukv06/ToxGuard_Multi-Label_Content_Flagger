"""
FastAPI application entry point.
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI

from app.model_loader import load_all_models, models_ready
from app.routers import predict, data
from app.routers.data import load_sample_data
from app.keep_alive import keep_alive_loop
from app.models import HealthResponse
from app.security import PublicInferenceGuard

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


async def _load_models_task():
    """Load models off the event loop; never let the task fail silently."""
    try:
        await asyncio.to_thread(load_all_models)
        logger.info("✅ Models loaded and ready.")
    except Exception:
        logger.exception("❌ Model loading failed; /predict will return 503 until fixed.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: load models + sample data. Shutdown: cleanup."""
    logger.info("=" * 60)
    logger.info("  Starting ToxGuard Content Flagger API")
    logger.info("=" * 60)

    # Load ML models in the background so it doesn't block port binding.
    # The wrapper logs any failure instead of dying as an orphaned task.
    asyncio.create_task(_load_models_task())

    # Load sample data for the randomize feature
    load_sample_data()

    # Start keep-alive background task
    keep_alive_task = asyncio.create_task(keep_alive_loop())

    logger.info("  ✅ API Ready — models are loading in the background")

    yield

    # Shutdown
    keep_alive_task.cancel()
    logger.info("API shutting down.")


app = FastAPI(
    title="ToxGuard Content Flagger API",
    description="Multi-label toxicity demo with two BiLSTM pipelines and DistilBERT.",
    version="1.0.0",
    lifespan=lifespan,
)

# The Streamlit frontend calls the API from its server, so cross-origin browser
# access is unnecessary. Guard the public CPU inference endpoints instead.
app.add_middleware(PublicInferenceGuard)

# Mount routers
app.include_router(predict.router)
app.include_router(data.router)


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Health check endpoint — reports real readiness (all models loaded)."""
    from app.model_loader import _models, _load_error
    ready = models_ready()
    return HealthResponse(
        status="healthy" if ready else ("error" if _load_error else "loading"),
        models_loaded=ready,
        models_count=len(_models),
    )


@app.get("/", tags=["System"])
async def root():
    """API root"""
    return {
        "name": "ToxGuard Content Flagger API",
        "docs": "/docs",
        "health": "/health"
    }
