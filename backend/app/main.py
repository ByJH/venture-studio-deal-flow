from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.routes.deals import router as deals_router
from app.routes.health import router as health_router
from app.routes.ui import router as ui_router

app = FastAPI(title="Venture Studio Deal Flow", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.allowed_origins.split(",")],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

app.include_router(health_router)
app.include_router(deals_router)
app.include_router(ui_router)
app.mount("/static", StaticFiles(directory=str(PROJECT_ROOT / "static")), name="static")
