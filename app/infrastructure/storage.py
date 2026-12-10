import os
import tempfile
from pathlib import Path

import boto3

from app.core.config import get_settings


class ObjectStorage:
    """Local development or S3-compatible object storage adapter (including Tigris)."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.client = None
        if self.settings.storage_backend.lower() == "s3":
            access_key = self.settings.s3_access_key.get_secret_value().strip() if self.settings.s3_access_key else ""
            secret_key = self.settings.s3_secret_key.get_secret_value().strip() if self.settings.s3_secret_key else ""
            self.client = boto3.client(
                "s3", endpoint_url=self.settings.s3_endpoint_url or None,
                region_name=self.settings.s3_region,
                aws_access_key_id=access_key or None,
                aws_secret_access_key=secret_key or None,
            )

    def save(self, key: str, data: bytes, content_type: str) -> str:
        if self.client:
            self.client.put_object(Bucket=self.settings.s3_bucket, Key=key, Body=data, ContentType=content_type)
            return f"s3://{self.settings.s3_bucket}/{key}"
        path = Path(self.settings.upload_directory).resolve() / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return str(path)

    def ensure_local(self, uri: str) -> tuple[str, bool]:
        if not uri.startswith("s3://"):
            return uri, False
        if not self.client:
            raise RuntimeError("S3 object-storage provider is not configured")
        bucket, key = uri[5:].split("/", 1)
        suffix = Path(key).suffix
        handle = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        handle.close()
        obj = self.client.get_object(Bucket=bucket, Key=key)
        Path(handle.name).write_bytes(obj["Body"].read())
        return handle.name, True

    def read(self, uri: str) -> bytes:
        if uri.startswith("s3://"):
            if not self.client:
                raise RuntimeError("S3 object-storage provider is not configured")
            bucket, key = uri[5:].split("/", 1)
            return self.client.get_object(Bucket=bucket, Key=key)["Body"].read()
        return Path(uri).read_bytes()

    def delete(self, uri: str) -> None:
        if uri.startswith("s3://"):
            if not self.client:
                raise RuntimeError("S3 object-storage provider is not configured")
            bucket, key = uri[5:].split("/", 1)
            self.client.delete_object(Bucket=bucket, Key=key)
            return
        Path(uri).unlink(missing_ok=True)


storage = ObjectStorage()
