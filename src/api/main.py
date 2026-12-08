"""FastAPI application entry point."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import router
from src.api.ws_monitor import ws_router
from src.index.pipeline import assess_scenario
from src.network import ScenarioConfig


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    # Warm up pandapower/numba and DAE solvers so interactive UI requests run in <0.3s
    assess_scenario(ScenarioConfig(ires_penetration_pct=50.0), include_time_domain=False)
    yield


app = FastAPI(
    title="ASC-DGSI Weak-Grid Stability Platform",
    version="0.1.0",
    description="Python reproduction of Katkar & Patil ASC-DGSI multidomain grid-strength assessment.",
    lifespan=_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
app.include_router(ws_router)
