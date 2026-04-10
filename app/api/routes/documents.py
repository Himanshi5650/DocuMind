from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, status, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func

from app.core.config import get_settings
from app.core.database import get_db
from app.core.security import get_current_user
from app.models.user import User
from app.models.document import Document, DocumentStatus
from app.schemas.document import (
    DocumentUploadResponse,
    DocumentStatusResponse,
    DocumentListResponse,
    DocumentDetailResponse,
)
from app.services.storage_service import storage_service  # ✅ correct import

router = APIRouter(prefix="/documents", tags=["Documents"])
settings = get_settings()


@router.post("/upload", response_model=DocumentUploadResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Upload a document for processing.

    Returns 202 ACCEPTED — not 200 OK — because work isn't done yet.
    202 means: "received and queued, processing in background."

    Flow:
    1. Validate + upload file to MinIO
    2. Create Document record in DB (status=PENDING)
    3. Queue Celery task for background processing
    4. Return immediately with document ID and task ID
    """

    # Step 1: Upload to MinIO
    file_meta = await storage_service.save_file(file, current_user.id)

    # Step 2: Create database record
    document = Document(
        owner_id=current_user.id,
        original_filename=file_meta["original_filename"],
        stored_filename=file_meta["stored_filename"],
        file_size_bytes=file_meta["file_size_bytes"],
        content_type=file_meta["content_type"],
        object_key=file_meta["object_key"],      # ✅ MinIO object key
        bucket_name=file_meta["bucket_name"],    # ✅ MinIO bucket name
        status=DocumentStatus.PENDING,
    )
    db.add(document)
    await db.commit()
    await db.refresh(document)

    # Step 3: Queue Celery background task
    try:
        from app.workers.tasks import process_document
        task = process_document.apply_async(
            args=[document.id],
            queue=settings.CELERY_QUEUE,
        )

        document.celery_task_id = task.id
        document.status = DocumentStatus.PROCESSING
        await db.commit()
        await db.refresh(document)

    except Exception as e:
        # If Celery is not running, document stays PENDING
        print(f"Warning: Could not queue Celery task: {e}")

    return document


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    page: int = Query(1, ge=1),
    page_size: int = Query(10, ge=1, le=100),
    status_filter: DocumentStatus | None = Query(None),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """List all documents for the current user with pagination."""

    query = select(Document).where(Document.owner_id == current_user.id)

    if status_filter:
        query = query.where(Document.status == status_filter)

    count_result = await db.execute(
        select(func.count()).select_from(query.subquery())
    )
    total = count_result.scalar()

    offset = (page - 1) * page_size
    query = query.order_by(Document.created_at.desc()).offset(offset).limit(page_size)

    result = await db.execute(query)
    documents = result.scalars().all()

    return DocumentListResponse(
        documents=documents,
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/{document_id}/status", response_model=DocumentStatusResponse)
async def get_document_status(
    document_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Poll this to check processing status. Call every 3s until completed."""
    result = await db.execute(
        select(Document).where(
            Document.id == document_id,
            Document.owner_id == current_user.id,
        )
    )
    document = result.scalar_one_or_none()

    if not document:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    return document


@router.get("/{document_id}", response_model=DocumentDetailResponse)
async def get_document(
    document_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Get full document details including MinIO storage info."""
    result = await db.execute(
        select(Document).where(
            Document.id == document_id,
            Document.owner_id == current_user.id,
        )
    )
    document = result.scalar_one_or_none()

    if not document:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    return document


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Delete document from DB, MinIO, and pgvector embeddings."""
    result = await db.execute(
        select(Document).where(
            Document.id == document_id,
            Document.owner_id == current_user.id,
        )
    )
    document = result.scalar_one_or_none()

    if not document:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    # Delete from MinIO first
    storage_service.delete_file(document.object_key)  # ✅ correct field

    # Delete embeddings from pgvector
    from sqlalchemy import text
    await db.execute(
        text("DELETE FROM document_chunks WHERE document_id = :doc_id"),
        {"doc_id": document_id}
    )

    # Delete database record
    await db.delete(document)
    await db.commit()
