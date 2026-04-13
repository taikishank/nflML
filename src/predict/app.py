"""Lightweight FastAPI wrapper around ``Predictor``.

Exposes a single POST /predict endpoint that accepts a ``GameSituation``
JSON body and returns ``PlayProbabilities``.

Usage
-----
    # Start the server (model_path is a directory written by Predictor.save())
    MODEL_PATH=models/predictor uvicorn src.predict.app:app

The server loads the model once at startup from the path in the
``MODEL_PATH`` environment variable (default: ``models/predictor``).

Endpoints
---------
POST /predict
    Body:  GameSituation JSON
    Returns: PlayProbabilities JSON

GET  /health
    Returns: {"status": "ok"}
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException

from .predictor import GameSituation, PlayProbabilities, Predictor

# ---------------------------------------------------------------------------
# Application state — model loaded once at startup
# ---------------------------------------------------------------------------

_state: dict[str, Any] = {}


@asynccontextmanager
async def _lifespan(app: FastAPI):
    model_path = Path(os.environ.get("MODEL_PATH", "models/predictor"))
    if not model_path.exists():
        raise RuntimeError(
            f"MODEL_PATH={model_path!r} does not exist. "
            "Train and save a Predictor first: predictor.save(path)"
        )
    _state["predictor"] = Predictor.load(model_path)
    yield
    _state.clear()


app = FastAPI(
    title="NFL Play Predictor",
    description="Pre-snap play concept probabilities from a two-layer XGBoost model.",
    version="0.1.0",
    lifespan=_lifespan,
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}


@app.post("/predict", response_model=PlayProbabilities)
def predict(situation: GameSituation) -> PlayProbabilities:
    """Return per-concept play probabilities for a pre-snap situation.

    All ``GameSituation`` fields are required.  Callers that cannot
    determine ``defense_db_count`` or ``personnel_grouping`` should pass
    ``-1`` (unknown).
    """
    predictor: Predictor = _state.get("predictor")  # type: ignore[assignment]
    if predictor is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return predictor.predict(situation)
