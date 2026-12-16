"""Capture process-local operational evidence for the PGA prediction endpoint."""

import logging
from collections.abc import Awaitable, Callable
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, Request, Response

LOGGER = logging.getLogger("dsm_project.service")


def instrument_pga_predictions(app: FastAPI, *, artifact_version: str) -> None:
    """Log prediction latency and status, and expose bounded process counters."""
    counters = {
        "prediction_requests": 0,
        "successful_predictions": 0,
        "validation_errors": 0,
        "server_errors": 0,
    }
    total_latency_ms = 0.0

    @app.middleware("http")
    async def record_prediction(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        nonlocal total_latency_ms
        if request.method != "POST" or request.url.path != "/predict":
            return await call_next(request)

        request_id = str(uuid4())
        request.state.request_id = request_id
        start = perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            latency_ms = (perf_counter() - start) * 1_000
            counters["prediction_requests"] += 1
            counters["successful_predictions"] += int(status == 200)
            counters["validation_errors"] += int(status == 422)
            counters["server_errors"] += int(status >= 500)
            total_latency_ms += latency_ms
            LOGGER.log(
                logging.ERROR if status >= 500 else logging.INFO,
                "PGA prediction request",
                extra={
                    "request_id": request_id,
                    "artifact_version": artifact_version,
                    "status_code": status,
                    "latency_ms": round(latency_ms, 2),
                },
            )

    @app.get("/metrics")
    async def metrics() -> dict[str, int | float | str]:
        count = counters["prediction_requests"]
        return {
            "artifact_version": artifact_version,
            **counters,
            "mean_latency_ms": round(total_latency_ms / count, 2) if count else 0.0,
        }
