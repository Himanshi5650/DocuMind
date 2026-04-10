import io
import logging
from datetime import datetime, timezone

from app.workers.celery_app import celery_app

logger = logging.getLogger(__name__)

# ── Module-level singletons ────────────────────────────────
# FIX: These are created ONCE when the Celery worker process starts,
# then reused for every task. Previous code created them inside the
# task function — that meant a new DB engine + new model load on
# every single document, which was slow and wasted resources.

_sync_engine = None          # SQLAlchemy sync engine (psycopg2)
_SessionLocal = None         # Session factory
_embedding_model = None      # Sentence Transformers model


def _get_db_engine(settings):
    """
    Return the shared SQLAlchemy sync engine.
    Created once on first call, reused forever.

    WHY sync (psycopg2) and not async (asyncpg)?
    Celery workers run in their own synchronous process.
    There is no async event loop in a Celery worker.
    FastAPI uses asyncpg (async) — Celery uses psycopg2 (sync).
    Same database, different drivers for different contexts.
    """
    global _sync_engine, _SessionLocal
    if _sync_engine is None:
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker

        sync_url = settings.DATABASE_URL.replace(
            "postgresql+asyncpg", "postgresql+psycopg2"
        )
        # FIX: Set explicit pool limits appropriate for Celery workers.
        # Default pool is too large for a worker with --concurrency=1.
        _sync_engine = create_engine(
            sync_url,
            pool_size=2,
            max_overflow=4,
            pool_pre_ping=True,   # test connection before using it
        )
        _SessionLocal = sessionmaker(bind=_sync_engine)
        logger.info("DB engine initialised for Celery worker")
    return _sync_engine, _SessionLocal


def _get_embedding_model(settings):
    """
    Return the shared Sentence Transformers model.
    Loaded once on first call (~2-3 seconds), then instant.

    FIX: Previous code called SentenceTransformer() inside
    _store_embeddings(), meaning the model was loaded from disk
    on EVERY document. This added 2-3 seconds per document
    unnecessarily.
    """
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL}")
        _embedding_model = SentenceTransformer(settings.EMBEDDING_MODEL)
        logger.info("Embedding model loaded and cached")
    return _embedding_model


# ── Unrecoverable error types ──────────────────────────────
# FIX: Previous code retried ALL exceptions, including ones that
# will never succeed (empty PDF, corrupt file). This wasted 3×60s
# retrying something permanently broken.
# These errors go straight to FAILED without retrying.
PERMANENT_ERRORS = (
    ValueError,      # "No text could be extracted" — retrying won't help
    UnicodeDecodeError,  # corrupt file content
)


@celery_app.task(
    bind=True,
    max_retries=3,
    default_retry_delay=60,
    name="process_document",
)
def process_document(self, document_id: int):
    """
    Core background task — full document processing pipeline.

    Steps:
    1. Load Document record from PostgreSQL
    2. Download file bytes from MinIO
    3. Extract text (PyMuPDF for PDFs, Tesseract for images)
    4. Split text into overlapping chunks
    5. Generate 384-dim embeddings (Sentence Transformers)
    6. Store embeddings in pgvector
    7. Update Document status to COMPLETED

    bind=True → self = task instance, enables self.retry()
    Celery is sync → uses psycopg2, not asyncpg
    """
    from app.core.config import get_settings
    settings = get_settings()

    _, SessionLocal = _get_db_engine(settings)
    db = SessionLocal()

    try:
        import app.models  # noqa: F401 — ensures models are registered
        from app.models.document import Document, DocumentStatus

        # ── Step 1: Load document ──────────────────────────
        document = db.query(Document).filter(Document.id == document_id).first()
        if not document:
            logger.error(f"Document {document_id} not found in DB")
            return {"error": f"Document {document_id} not found"}

        document.status = DocumentStatus.PROCESSING
        db.commit()
        logger.info(f"Processing document {document_id}: {document.original_filename}")

        # ── Step 2: Download from MinIO ────────────────────
        from app.services.storage_service import storage_service
        file_bytes = storage_service.read_file(document.object_key)
        logger.info(f"Downloaded {len(file_bytes)} bytes from MinIO")

        # ── Step 3: Extract text ───────────────────────────
        text_content, page_count = _extract_text(file_bytes, document.content_type)

        if not text_content.strip():
            # PERMANENT error — retrying will never get text from an empty doc
            raise ValueError("No text could be extracted from this document")

        logger.info(f"Extracted {len(text_content)} chars from {page_count} pages")

        # ── Step 4: Chunk the text ─────────────────────────
        chunks = _chunk_text(text_content, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)
        logger.info(f"Split into {len(chunks)} chunks")

        # ── Step 5 & 6: Embed + store ─────────────────────
        chunk_count = _store_embeddings(chunks, document_id, settings)
        logger.info(f"Stored {chunk_count} embeddings in pgvector")

        # ── Step 7: Mark completed ─────────────────────────
        document.status = DocumentStatus.COMPLETED
        document.page_count = page_count
        document.chunk_count = chunk_count
        document.processed_at = datetime.now(timezone.utc)
        db.commit()

        logger.info(f"Document {document_id} processing COMPLETED ✅")
        return {
            "document_id": document_id,
            "status": "completed",
            "pages": page_count,
            "chunks": chunk_count,
        }

    except PERMANENT_ERRORS as exc:
        # FIX: Do NOT retry permanent failures — they will never succeed.
        # Mark as FAILED immediately and surface the error message.
        logger.error(f"Permanent failure for document {document_id}: {exc}")
        _mark_failed(db, document_id, str(exc))
        # Do NOT call self.retry() — just return so task ends as FAILURE
        raise

    except Exception as exc:
        # Transient failure (network, DB connection, etc.) — retry
        logger.warning(f"Transient failure for document {document_id}: {exc}, retrying...")
        _mark_failed(db, document_id, str(exc))
        raise self.retry(exc=exc)

    finally:
        db.close()


def _mark_failed(db, document_id: int, error_msg: str):
    """Mark a document as FAILED with the error message."""
    try:
        from app.models.document import Document, DocumentStatus
        doc = db.query(Document).filter(Document.id == document_id).first()
        if doc:
            doc.status = DocumentStatus.FAILED
            doc.error_message = error_msg[:500]  # truncate long stack traces
            db.commit()
    except Exception as e:
        logger.error(f"Could not mark document {document_id} as failed: {e}")


def _extract_text(file_bytes: bytes, content_type: str) -> tuple[str, int]:
    """
    Extract text from PDF or image.
    Returns (full_text, page_count).

    PDF  → PyMuPDF (fitz) — fast, accurate, handles text PDFs
    Image → Tesseract OCR — reads pixels and converts to text
    """
    if content_type == "application/pdf":
        import fitz  # PyMuPDF — imported as 'fitz' for historical reasons

        doc = fitz.open(stream=file_bytes, filetype="pdf")
        pages_text = []
        for page_num in range(len(doc)):
            page = doc[page_num]
            pages_text.append(page.get_text("text"))

        full_text = "\n\n".join(pages_text)
        page_count = len(doc)
        doc.close()
        return full_text, page_count

    else:
        # Image file → Tesseract OCR
        import pytesseract
        from PIL import Image

        image = Image.open(io.BytesIO(file_bytes))
        if image.mode != "RGB":
            image = image.convert("RGB")

        extracted_text = pytesseract.image_to_string(image, lang="eng")
        return extracted_text, 1


def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Split text into overlapping chunks.

    WHY overlap? If a sentence spans a chunk boundary,
    both adjacent chunks share context from that boundary.
    Without overlap, the RAG system might miss information
    that falls exactly on a split point.

    RecursiveCharacterTextSplitter tries to split at:
    paragraph breaks → sentence breaks → word breaks → characters
    (in that order, preferring the most natural split point)
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(text)
    return [c.strip() for c in chunks if c.strip()]


def _store_embeddings(chunks: list[str], document_id: int, settings) -> int:
    """
    Generate embeddings for all chunks and store in pgvector.

    FIX 1: Uses module-level _get_embedding_model() — model loaded once.
    FIX 2: Uses module-level _get_db_engine() — engine created once.
    FIX 3: HNSW index is now created at startup (main.py lifespan),
           not here per-task. This function just inserts data.

    Each chunk becomes a 384-dimensional vector.
    pgvector stores: (document_id, chunk_index, text, vector)
    Later, similarity search finds which vectors are closest
    to the question vector → returns those text chunks as context.
    """
    from sqlalchemy import text as sql_text

    model = _get_embedding_model(settings)

    # Encode all chunks in one batch — much faster than one at a time
    # batch_size=32 means 32 chunks processed simultaneously
    embeddings = model.encode(
        chunks,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
    )

    engine, _ = _get_db_engine(settings)

    with engine.connect() as conn:
        for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            conn.execute(
                sql_text("""
                    INSERT INTO document_chunks
                        (document_id, chunk_index, content, embedding)
                    VALUES
                        (:doc_id, :idx, :content, :embedding)
                """),
                {
                    "doc_id": document_id,
                    "idx": idx,
                    "content": chunk,
                    # Convert numpy array to PostgreSQL vector string format
                    "embedding": str(embedding.tolist()),
                },
            )
        conn.commit()

    return len(chunks)
