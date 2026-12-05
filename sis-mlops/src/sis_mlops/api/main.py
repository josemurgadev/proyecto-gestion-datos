"""API FastAPI: /health, /model/info, /predict y /model/reload.

Sin `from __future__ import annotations`: FastAPI necesita evaluar las anotaciones de las
dependencias en tiempo de ejecución.

Si `API_KEY` está definida, el endpoint de escritura (/model/reload) exige la cabecera
`X-API-Key`. Los de lectura (/health, /model/info, /predict) quedan abiertos.
"""

import secrets
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import RedirectResponse

from sis_mlops import __version__
from sis_mlops.api.schemas import (
    ForecastItem,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
    ReloadResponse,
)
from sis_mlops.data import PERIOD_COLUMN
from sis_mlops.exceptions import ModelNotFoundError, SisMlopsError
from sis_mlops.inference.predictor import Predictor
from sis_mlops.logging_config import get_logger, setup_logging
from sis_mlops.settings import AppConfig, EnvSettings, get_config, get_settings
from sis_mlops.training import PREDICTION_COLUMN

logger = get_logger(__name__)


class ModelService:
    """Mantiene el champion en memoria y permite recargarlo sin reiniciar."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self.predictor: Predictor | None = None
        self.error: str | None = None

    def load(self) -> None:
        with self._lock:
            try:
                self.predictor = Predictor.from_registry(self.config)
                self.error = None
                logger.info("Modelo cargado desde %s", self.predictor.source)
            except ModelNotFoundError as exc:
                self.predictor = None
                self.error = str(exc)
                logger.warning("API sin modelo: %s", exc)

    def require(self) -> Predictor:
        if self.predictor is None:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, detail=self.error or "Modelo no cargado"
            )
        return self.predictor


def create_app(config: AppConfig | None = None, settings: EnvSettings | None = None) -> FastAPI:
    config = config or get_config()
    settings = settings or get_settings()
    service = ModelService(config)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        setup_logging(settings.log_level, config.paths.logs)
        service.load()
        yield

    app = FastAPI(
        title=config.api.title,
        version=__version__,
        description=(
            "Pronóstico de atenciones mensuales del SIS por región y nivel de establecimiento."
        ),
        lifespan=lifespan,
    )
    app.state.service = service

    def get_service(request: Request) -> ModelService:
        model_service: ModelService = request.app.state.service
        return model_service

    def verify_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
        if settings.api_key is None:
            return
        expected = settings.api_key.get_secret_value()
        if x_api_key is None or not secrets.compare_digest(x_api_key, expected):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="API key inválida o ausente")

    Service = Annotated[ModelService, Depends(get_service)]

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    @app.get("/health", response_model=HealthResponse, tags=["sistema"])
    def health(model_service: Service) -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_loaded=model_service.predictor is not None,
            version=__version__,
            environment=settings.sis_env,
        )

    @app.get("/model/info", response_model=ModelInfoResponse, tags=["modelo"])
    def model_info(model_service: Service) -> dict[str, Any]:
        return model_service.require().info()

    @app.post("/predict", response_model=PredictResponse, tags=["modelo"])
    def predict(request: PredictRequest, model_service: Service) -> PredictResponse:
        predictor = model_service.require()
        horizon = request.horizon or config.inference.default_horizon
        try:
            forecast = predictor.predict(
                horizon=horizon,
                filters={"region": request.region or [], "nivel_eess": request.nivel_eess or []},
            )
        except SisMlopsError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
        forecast[PERIOD_COLUMN] = forecast[PERIOD_COLUMN].dt.strftime("%Y-%m")
        totals = forecast.groupby(PERIOD_COLUMN)[PREDICTION_COLUMN].sum()
        return PredictResponse(
            horizon=horizon,
            rows=len(forecast),
            model_training_end=predictor.bundle.metadata.get("training_end"),
            total_by_period={str(k): float(v) for k, v in totals.items()},
            predictions=[ForecastItem(**row) for row in forecast.to_dict(orient="records")],
        )

    @app.post(
        "/model/reload",
        response_model=ReloadResponse,
        tags=["modelo"],
        dependencies=[Depends(verify_api_key)],
    )
    def reload_model(model_service: Service) -> ReloadResponse:
        model_service.load()
        predictor = model_service.require()
        return ReloadResponse(reloaded=True, model=predictor.info())

    return app


def build_app() -> FastAPI:
    """Fábrica para uvicorn (`--factory`)."""
    return create_app()
