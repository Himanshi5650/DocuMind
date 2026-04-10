import re
import uuid
import boto3
import io
import logging
from botocore.exceptions import ClientError
from botocore.config import Config
from fastapi import UploadFile, HTTPException, status
from app.core.config import get_settings

settings = get_settings()
logger = logging.getLogger(__name__)


class MinIOStorageService:
    """
    File storage using MinIO — a self-hosted S3-compatible
    object storage server running in Docker.

    API is 100% identical to AWS S3.
    To switch to real AWS S3: change 3 environment variables.
    Zero code changes needed.

    Admin UI: http://localhost:9001
    API port: http://localhost:9000
    """

    def __init__(self):
        protocol = "https" if settings.MINIO_USE_SSL else "http"

        self.client = boto3.client(
            "s3",
            endpoint_url=f"{protocol}://{settings.MINIO_ENDPOINT}",
            aws_access_key_id=settings.MINIO_ACCESS_KEY,
            aws_secret_access_key=settings.MINIO_SECRET_KEY,
            region_name="us-east-1",      # required by boto3, ignored by MinIO
            config=Config(
                signature_version="s3v4",  # MinIO requires v4 signatures
                retries={"max_attempts": 3, "mode": "adaptive"},
            ),
        )
        self.bucket = settings.MINIO_BUCKET_NAME
        self._ensure_bucket_exists()

    def _ensure_bucket_exists(self):
        """Create the bucket if it doesn't exist. Safe to call many times."""
        try:
            self.client.head_bucket(Bucket=self.bucket)
        except ClientError as e:
            error_code = e.response["Error"]["Code"]
            if error_code == "404":
                self.client.create_bucket(Bucket=self.bucket)
                logger.info(f"Created MinIO bucket: {self.bucket}")
            else:
                logger.warning(f"MinIO bucket check warning: {e}")

    def _generate_object_key(self, user_id: int, original_filename: str) -> str:
        """
        Generate a safe, unique object key for MinIO.

        Format: uploads/{user_id}/{uuid}.{sanitized_ext}

        FIX: Sanitize the file extension to prevent path traversal
        attacks. A malicious filename like "../../etc/passwd.pdf"
        could potentially cause issues without sanitization.
        Only lowercase alphanumeric characters allowed in extension.
        """
        ext = ""
        if "." in original_filename:
            raw_ext = original_filename.rsplit(".", 1)[-1].lower()
            # FIX: Only allow safe characters in extension
            ext = "." + re.sub(r"[^a-z0-9]", "", raw_ext)

        return f"uploads/{user_id}/{uuid.uuid4()}{ext}"

    async def save_file(self, file: UploadFile, user_id: int) -> dict:
        """
        Validate and upload a file to MinIO.
        Returns metadata dict for creating the Document DB record.
        """
        allowed_types = {
            "application/pdf",
            "image/jpeg",
            "image/jpg",
            "image/png",
            "image/tiff",
            "image/webp",
        }

        if file.content_type not in allowed_types:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"File type '{file.content_type}' is not supported. "
                       f"Allowed: PDF, JPEG, PNG, TIFF, WebP",
            )

        content = await file.read()

        if len(content) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty",
            )

        max_bytes = 20 * 1024 * 1024  # 20 MB
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File too large ({len(content)/1024/1024:.1f} MB). Max 20 MB.",
            )

        object_key = self._generate_object_key(user_id, file.filename)

        try:
            self.client.upload_fileobj(
                io.BytesIO(content),
                self.bucket,
                object_key,
                ExtraArgs={
                    "ContentType": file.content_type,
                    "Metadata": {
                        "original-filename": file.filename,
                        "uploaded-by": str(user_id),
                    },
                },
            )
            logger.info(f"Uploaded to MinIO: {object_key} ({len(content)} bytes)")
        except ClientError as e:
            logger.error(f"MinIO upload failed: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to upload file to storage: {str(e)}",
            )

        return {
            "object_key": object_key,
            "bucket_name": self.bucket,
            "original_filename": file.filename,
            "file_size_bytes": len(content),
            "content_type": file.content_type,
            "file_path": f"{self.bucket}/{object_key}",
            "stored_filename": object_key.split("/")[-1],
        }

    def read_file(self, object_key: str) -> bytes:
        """Download file bytes from MinIO. Used by Celery workers."""
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=object_key)
            return response["Body"].read()
        except ClientError as e:
            error_code = e.response["Error"]["Code"]
            if error_code == "NoSuchKey":
                raise FileNotFoundError(f"File not found in storage: {object_key}")
            raise Exception(f"Failed to read file: {str(e)}")

    def delete_file(self, object_key: str) -> bool:
        """Delete a file from MinIO. Called when user deletes a document."""
        if object_key.startswith(f"{self.bucket}/"):
            object_key = object_key[len(f"{self.bucket}/"):]
        try:
            self.client.delete_object(Bucket=self.bucket, Key=object_key)
            return True
        except ClientError:
            return False

    def generate_presigned_url(self, object_key: str, expires_in: int = 3600) -> str:
        """
        Generate a time-limited download URL for a private file.

        The file stays private in MinIO — this URL is a signed
        permission that expires after expires_in seconds.
        Perfect for letting users download their own files without
        making the bucket publicly accessible.
        """
        if object_key.startswith(f"{self.bucket}/"):
            object_key = object_key[len(f"{self.bucket}/"):]
        try:
            return self.client.generate_presigned_url(
                "get_object",
                Params={"Bucket": self.bucket, "Key": object_key},
                ExpiresIn=expires_in,
            )
        except ClientError as e:
            raise Exception(f"Could not generate download URL: {str(e)}")

    def get_file_url(self, object_key: str) -> str:
        """Convenience: presigned URL valid for 1 hour."""
        if object_key.startswith(f"{self.bucket}/"):
            object_key = object_key[len(f"{self.bucket}/"):]
        return self.generate_presigned_url(object_key, expires_in=3600)


# Singleton — one boto3 client for the whole FastAPI app
storage_service = MinIOStorageService()
