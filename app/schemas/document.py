from pydantic import BaseModel
from datetime import datetime
from typing import Optional
from app.models.document import DocumentStatus


class DocumentUploadResponse(BaseModel):
    """
    Returned IMMEDIATELY after upload — before processing completes.
    Client gets this in ~200ms and uses celery_task_id to poll for status.
    """
    id: int
    original_filename: str
    stored_filename: str
    file_size_bytes: int
    content_type: str
    status: DocumentStatus
    celery_task_id: Optional[str]
    message: str = "File uploaded successfully. Processing started."

    model_config = {"from_attributes": True}


class DocumentStatusResponse(BaseModel):
    """
    Returned when client polls for processing status.
    Frontend calls GET /documents/{id}/status every 3 seconds
    until status == "completed" or "failed".
    """
    id: int
    original_filename: str
    status: DocumentStatus
    celery_task_id: Optional[str]
    error_message: Optional[str]
    page_count: Optional[int]
    chunk_count: Optional[int]
    created_at: datetime
    processed_at: Optional[datetime]

    model_config = {"from_attributes": True}


class DocumentListResponse(BaseModel):
    """Paginated list of user's documents."""
    documents: list[DocumentStatusResponse]
    total: int
    page: int
    page_size: int


class DocumentDetailResponse(DocumentStatusResponse):
    """Full document details including MinIO storage info."""
    object_key: str
    bucket_name: str

    model_config = {"from_attributes": True}
