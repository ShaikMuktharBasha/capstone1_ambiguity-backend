from contextlib import asynccontextmanager
from fastapi import FastAPI, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import logging
from backend.app.config import settings
from backend.app.database import init_db
from backend.app.routes import auth, datasets, jobs
from backend.app.utils.security import get_current_user
from backend.app.services.stats import calculate_dashboard_stats

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan events: handles database indices initialization at server startup.
    """
    init_db()
    yield

app = FastAPI(
    title="Ambiguity-Safe Inverse Decoding API",
    description="Backend API to decode one-hot encoded categories safely with strict ambiguity logging.",
    version="1.0.0",
    lifespan=lifespan
)

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc: RequestValidationError):
    logger.error(f"Pydantic Validation Error: {exc.errors()}")
    return JSONResponse(
        status_code=422,
        content={"detail": exc.errors()}
    )

# CORS Configuration
# React app usually runs on localhost:5173 during development.
# Render/Railway backend requires allowing production domains and wildcard fallbacks.
origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For flexible capstone development. Change to specific origins for strict production.
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API Routers under /api prefix
app.include_router(auth.router, prefix="/api")
app.include_router(datasets.router, prefix="/api")
app.include_router(jobs.router, prefix="/api")

@app.get("/api/dashboard/stats")
def get_dashboard_summary(current_user: dict = Depends(get_current_user)):
    """
    Retrieves aggregated dashboard statistics and historic dataset runs for the authenticated user.
    """
    return calculate_dashboard_stats(current_user["_id"])

@app.get("/")
def read_root():
    """
    Root endpoint offering status checks and documentation links.
    """
    return {
        "title": "Ambiguity-Safe Inverse Decoding API",
        "status": "Healthy",
        "documentation": "/docs"
    }
