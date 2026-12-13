from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, Query, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.schemas import (
    ErrorResponse,
    HealthResponse,
    HistoricalResponse,
    MetricsResponse,
    PredictResponse,
    TrainJobResponse,
    TrainRequest,
    TrainStatusResponse,
)
from backend.services import (
    BackendSettings,
    PredictorService,
    ServiceError,
    configure_logging,
    request_id_ctx,
)
from ml_pipeline.config import MODEL_VERSION

logger = logging.getLogger(__name__)


def get_service(request: Request) -> PredictorService:
    """Resolve PredictorService from FastAPI application state."""
    return request.app.state.service


ServiceDep = Annotated[PredictorService, Depends(get_service)]


def create_app(settings: BackendSettings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or BackendSettings()
    configure_logging(cfg.log_level)
    service = PredictorService(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = service
        cfg.models_dir.mkdir(parents=True, exist_ok=True)
        cfg.data_cache_dir.mkdir(parents=True, exist_ok=True)
        yield

    app = FastAPI(
        title="Cross-Market Stock Trend Predictor API",
        description="Next-day directional stock signal using BTC/ETH, USD, rates, and volatility features.",
        version=MODEL_VERSION,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )
    app.state.service = service

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_logging_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        req_id = request.headers.get("X-Request-ID") or uuid4().hex[:12]
        token = request_id_ctx.set(req_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
            duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
            response.headers["X-Request-ID"] = req_id
            logger.info(
                "HTTP request completed",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": duration_ms,
                },
            )
            return response
        finally:
            request_id_ctx.reset(token)

    @app.exception_handler(ServiceError)
    async def service_error_handler(_request: Request, exc: ServiceError) -> JSONResponse:
        body = ErrorResponse(
            error=exc.error_code,
            detail=exc.detail,
            status_code=exc.status_code,
            request_id=request_id_ctx.get(),
            details=exc.details,
        )
        return JSONResponse(status_code=exc.status_code, content=body.model_dump())

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        body = ErrorResponse(
            error="VALIDATION_ERROR",
            detail="Request validation failed.",
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            request_id=request_id_ctx.get(),
            details={"errors": exc.errors()},
        )
        return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, content=body.model_dump())

    @app.exception_handler(Exception)
    async def unhandled_error_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server exception: %s", exc)
        body = ErrorResponse(
            error="INTERNAL_SERVER_ERROR",
            detail="An unexpected internal error occurred.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            request_id=request_id_ctx.get(),
        )
        return JSONResponse(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, content=body.model_dump())

    @app.get("/api/health", response_model=HealthResponse, tags=["System"])
    async def health(svc: ServiceDep) -> HealthResponse:
        """Return API health, cache counts, and active job counts."""
        return HealthResponse(**svc.health_summary())

    @app.post(
        "/api/train",
        response_model=TrainJobResponse,
        status_code=status.HTTP_202_ACCEPTED,
        responses={
            404: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            429: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
        tags=["Training"],
    )
    async def train_model(
        payload: TrainRequest,
        svc: ServiceDep,
    ) -> TrainJobResponse:
        """Queue asynchronous model training for a ticker."""
        return await svc.start_training(payload.ticker, force_refresh=payload.force_refresh)

    @app.get(
        "/api/train/status/{job_id}",
        response_model=TrainStatusResponse,
        responses={404: {"model": ErrorResponse}},
        tags=["Training"],
    )
    async def train_status(
        job_id: str,
        svc: ServiceDep,
    ) -> TrainStatusResponse:
        """Fetch training job status and metrics when completed."""
        return await svc.get_job_status(job_id)

    @app.get(
        "/api/predict/{ticker}",
        response_model=PredictResponse | TrainJobResponse,
        responses={
            202: {"model": TrainJobResponse},
            404: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
        tags=["Prediction"],
    )
    async def predict(
        ticker: str,
        svc: ServiceDep,
    ) -> Response:
        """Return next-day prediction with top-8 SHAP drivers, or queue auto-training (202)."""
        code, result = await svc.predict(ticker)
        return JSONResponse(status_code=code, content=result.model_dump())

    @app.get(
        "/api/metrics/{ticker}",
        response_model=MetricsResponse,
        responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
        tags=["Evaluation"],
    )
    async def metrics(
        ticker: str,
        svc: ServiceDep,
        threshold: float | None = Query(default=None, ge=0.50, le=0.85),
    ) -> MetricsResponse:
        """Return OOF and holdout metrics, optionally recomputed at a custom threshold."""
        return await svc.get_metrics(ticker, threshold=threshold)

    @app.get(
        "/api/historical/{ticker}",
        response_model=HistoricalResponse,
        responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
        tags=["Historical"],
    )
    async def historical(
        ticker: str,
        svc: ServiceDep,
        days: int = Query(default=90, ge=7, le=1000),
    ) -> HistoricalResponse:
        """Return aligned close prices for stock, BTC, DXY and historical out-of-sample signals."""
        return await svc.get_historical(ticker, days=days)

    return app


app = create_app()
