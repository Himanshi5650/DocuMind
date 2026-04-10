import enum
from sqlalchemy import String, Integer, ForeignKey, DateTime, Enum, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship
from datetime import datetime
from typing import Optional
from app.core.database import Base


class DocumentStatus(str, enum.Enum):
    """
    Tracks where a document is in the processing pipeline.
    str + enum.Enum means DocumentStatus.PENDING == "pending" is True.
    This makes JSON serialization work automatically with Pydantic.
    """
    PENDING    = "pending"      # uploaded, waiting for worker
    PROCESSING = "processing"   # Celery worker picked it up
    COMPLETED  = "completed"    # fully indexed, ready to query
    FAILED     = "failed"       # something went wrong


class Document(Base):
    """
    Maps to the 'documents' table in PostgreSQL.

    Stores METADATA only:
    - Actual FILE lives in MinIO (referenced by object_key)
    - EMBEDDINGS live in pgvector (document_chunks table)

    This table is the source of truth for job status tracking.
    """
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(primary_key=True, index=True)

    # ── Ownership ──────────────────────────────────────────
    # ondelete="CASCADE" → deleting a user deletes all their documents
    owner_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )
    owner: Mapped["User"] = relationship("User", back_populates="documents")

    # ── File Info ──────────────────────────────────────────
    original_filename: Mapped[str] = mapped_column(String(500), nullable=False)
    stored_filename: Mapped[str] = mapped_column(String(500), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    content_type: Mapped[str] = mapped_column(String(100), nullable=False)

    # ── MinIO Storage Reference ────────────────────────────
    # object_key: path inside the MinIO bucket
    # e.g. "uploads/42/a3f8b2c1-uuid.pdf"
    # We store the KEY, not the full URL.
    # Full URL changes if you move servers — key never changes.
    object_key: Mapped[str] = mapped_column(String(1000), nullable=False)
    bucket_name: Mapped[str] = mapped_column(String(255), nullable=False)

    # ── Processing State ───────────────────────────────────
    # Indexed because frontend polls this frequently
    status: Mapped[DocumentStatus] = mapped_column(
        Enum(DocumentStatus),
        default=DocumentStatus.PENDING,
        index=True
    )
    celery_task_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # ── Processing Results ─────────────────────────────────
    page_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    chunk_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # ── Timestamps ────────────────────────────────────────
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    processed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    def __repr__(self):
        return f"<Document id={self.id} name={self.original_filename} status={self.status}>"
