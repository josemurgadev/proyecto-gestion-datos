"""Adaptador de MinIO (patrón Adapter).

Envuelve el SDK `minio` detrás de una interfaz mínima para que el resto del paquete no
dependa de él y las pruebas puedan reemplazarlo.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from sis_mlops.exceptions import ConfigurationError, DataSourceError
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import EnvSettings

logger = get_logger(__name__)


class MinioStorage:
    """Operaciones de lectura y escritura sobre MinIO."""

    def __init__(self, settings: EnvSettings) -> None:
        if settings.minio_access_key is None or settings.minio_secret_key is None:
            raise ConfigurationError("Faltan MINIO_ACCESS_KEY y MINIO_SECRET_KEY en .env")
        from minio import Minio

        self.endpoint = settings.minio_endpoint
        self._client: Any = Minio(
            settings.minio_endpoint,
            access_key=settings.minio_access_key.get_secret_value(),
            secret_key=settings.minio_secret_key.get_secret_value(),
            secure=settings.minio_secure,
        )

    def list_objects(self, bucket: str, prefix: str, suffix: str = "") -> list[str]:
        try:
            objects = self._client.list_objects(bucket, prefix=prefix, recursive=True)
            return sorted(o.object_name for o in objects if o.object_name.endswith(suffix))
        except Exception as exc:
            raise DataSourceError(
                f"No se pudo listar s3://{bucket}/{prefix} en {self.endpoint}: {exc}"
            ) from exc

    def read_bytes(self, bucket: str, name: str) -> bytes:
        response = None
        try:
            response = self._client.get_object(bucket, name)
            data: bytes = response.read()
            return data
        except Exception as exc:
            raise DataSourceError(f"No se pudo leer s3://{bucket}/{name}: {exc}") from exc
        finally:
            if response is not None:
                response.close()
                response.release_conn()

    def ensure_bucket(self, bucket: str) -> None:
        if not self._client.bucket_exists(bucket):
            self._client.make_bucket(bucket)
            logger.info("Bucket creado: %s", bucket)

    def upload_file(self, bucket: str, name: str, path: Path) -> None:
        self.ensure_bucket(bucket)
        self._client.fput_object(bucket, name, str(path))

    def upload_bytes(self, bucket: str, name: str, data: bytes) -> None:
        self.ensure_bucket(bucket)
        self._client.put_object(bucket, name, io.BytesIO(data), length=len(data))

    def upload_directory(self, bucket: str, prefix: str, directory: Path) -> int:
        count = 0
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                name = f"{prefix.rstrip('/')}/{path.relative_to(directory).as_posix()}"
                self.upload_file(bucket, name, path)
                count += 1
        logger.info("Subidos %d archivos a s3://%s/%s", count, bucket, prefix)
        return count
