"""FastAPI boundary for an approved model artifact."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from dsm_project.artifacts import load_bundle
from dsm_project.monitoring.pga import instrument_pga_predictions
from dsm_project.service.pga_cut import PGA_CUT_TASK, cut_prediction_router

LOGGER = logging.getLogger("dsm_project.service")


class PredictionRequest(BaseModel):
    """Validated numerical rows in the artifact's documented feature order."""

    model_config = ConfigDict(extra="forbid")

    rows: list[list[float]] = Field(min_length=1, max_length=1_000)


class PredictionResponse(BaseModel):
    """Predictions tied to one traceable request and artifact."""

    request_id: str
    model_name: str
    predictions: list[Any]


def create_app(artifact_directory: str | Path) -> FastAPI:
    """Create a service whose behavior is fixed by one model bundle."""

    bundle = load_bundle(artifact_directory)
    feature_names = tuple(bundle.metadata["feature_names"])
    is_pga_cut = bundle.metadata["task_name"] == PGA_CUT_TASK
    title = "PGA Cut Forecast API" if is_pga_cut else "DSM Final Project API"
    page_name = "pga_cut.html" if is_pga_cut else "index.html"
    app = FastAPI(title=title, version="0.1.0")

    @app.get("/", response_class=HTMLResponse)
    def analytical_client() -> str:
        """Return the browser client for the loaded artifact."""

        page = Path(__file__).parent / "static" / page_name
        return page.read_text(encoding="utf-8")

    @app.get("/health")
    def health() -> dict[str, str]:
        state = {"status": "ok", "model": str(bundle.metadata["model_name"])}
        if is_pga_cut:
            state["model_version"] = bundle.metadata["model_version"]
        return state

    @app.get("/model")
    def model_metadata() -> dict[str, Any]:
        return dict(bundle.metadata)

    if is_pga_cut:
        instrument_pga_predictions(
            app, artifact_version=bundle.metadata["model_version"]
        )
        app.include_router(cut_prediction_router(bundle))
        return app

    @app.post("/predict", response_model=PredictionResponse)
    def predict(request: PredictionRequest) -> PredictionResponse:
        if any(len(row) != len(feature_names) for row in request.rows):
            raise HTTPException(
                status_code=422,
                detail=f"Every row must contain {len(feature_names)} features",
            )
        request_id = str(uuid4())
        frame = pd.DataFrame(request.rows, columns=feature_names)
        predictions = bundle.estimator.predict(frame).tolist()
        LOGGER.info(
            "prediction completed",
            extra={
                "request_id": request_id,
                "model_name": bundle.metadata["model_name"],
                "row_count": len(frame),
            },
        )
        return PredictionResponse(
            request_id=request_id,
            model_name=str(bundle.metadata["model_name"]),
            predictions=predictions,
        )

    return app
