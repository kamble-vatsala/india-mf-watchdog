"""
Main FastAPI Application Entrypoint — Project 2A: Indian Mutual Fund & Stock Risk Watchdog
Wires all 3 modular routers:
  1. router_meta      (/api/meta/*)      — 10-AMC Directory, Schemes & Lakehouse Health
  2. router_analytics (/api/analytics/*) — 7 Standalone Phase A Financial Analytics Modules
  3. router_models    (/api/models/*)    — 10 Standalone Phase B AI/ML/Quant Models + Watchdog Brief
Also mounts frontend/ for our Dark-Mode 4-Tab Interactive Web Console.
"""

from contextlib import asynccontextmanager
from pathlib import Path
import sys

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.router_meta import _fetch_amc_profiles, _fetch_lakehouse_health, _fetch_schemes, router as meta_router
from src.api.router_analytics import _cached_returns_matrix, _cached_sector_pulse, router as analytics_router
from src.api.router_models import router as models_router

FRONTEND_DIR = PROJECT_ROOT / "frontend"
DB_PATH = PROJECT_ROOT / "data" / "mf_lakehouse.duckdb"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-warms lightweight Metadata & Tab 1 caches on server startup for sub-250ms first clicks."""
    try:
        _fetch_lakehouse_health()
        _fetch_amc_profiles()
        _fetch_schemes("Diversified", None)
        _cached_returns_matrix("Diversified")
        _cached_sector_pulse(20.0)
    except Exception:
        pass
    yield


app = FastAPI(
    title="India MF & Stock Risk Watchdog — Enterprise AI/ML & Six Sigma API",
    description=(
        "Modular FastAPI backend backed by a 2.26 MB Silver-Layer DuckDB Lakehouse covering 10 Indian AMCs "
        "(Top 5 Giants + Quantum AMC & 4 Boutique Peers), 7 Financial Analytics Modules, and 10 AI/ML/Quant Models."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount Modular Routers
app.include_router(meta_router)
app.include_router(analytics_router)
app.include_router(models_router)

# Static Frontend Hosting (Dark-Mode 4-Tab Console in Step 6)
FRONTEND_DIR.mkdir(parents=True, exist_ok=True)
(FRONTEND_DIR / "tabs").mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_console_shell():
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return JSONResponse({
        "app": "India MF & Stock Risk Watchdog API",
        "status": "online",
        "swagger_docs": "/docs",
        "lakehouse_health": "/api/meta/lakehouse-health",
        "note": "Frontend console (frontend/index.html) will be mounted here in Step 6.",
    })


@app.get("/api/health", tags=["System Health"])
def system_health():
    """Lightweight liveness probe for Google Cloud Run & local monitoring."""
    return {
        "status": "online",
        "duckdb_lakehouse_ready": DB_PATH.exists(),
        "frontend_ready": (FRONTEND_DIR / "index.html").exists(),
    }