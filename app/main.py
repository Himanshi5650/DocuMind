import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from contextlib import asynccontextmanager
from sqlalchemy import text

from app.core.config import get_settings
from app.core.database import engine, Base
from app.api.routes import auth, documents, chat, extract

settings = get_settings()
logger = logging.getLogger(__name__)

# ── Logging setup ──────────────────────────────────────────
# Replaces all print() calls with structured logging
# INFO level shows normal operations, WARNING shows problems
logging.basicConfig(
    level=logging.DEBUG if settings.DEBUG else logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs on startup (before yield) and shutdown (after yield).

    STARTUP order matters:
    1. Create DB tables first
    2. Enable pgvector extension AFTER tables exist
       (pgvector must be enabled before any embedding queries)
    3. Log what's available
    """

    # ── Step 1: Create all SQLAlchemy tables ──────────────
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables created / verified")

    # ── Step 2: Enable pgvector extension ─────────────────
    # FIX: pgvector extension must be explicitly enabled per database.
    # The Docker image has it installed but not enabled.
    # Without this, the first document processing crashes with:
    # "type 'vector' does not exist"
    # CREATE EXTENSION IF NOT EXISTS = safe to call multiple times
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    logger.info("pgvector extension enabled")

    # ── Step 3: Create document_chunks table with HNSW index ─
    # FIX: We create this here at startup instead of inside the
    # Celery worker. This way the index exists before any document
    # is processed, and it won't be created per-task repeatedly.
    # HNSW index makes similarity search O(log n) instead of O(n).
    async with engine.begin() as conn:
        await conn.execute(text("""
            CREATE TABLE IF NOT EXISTS document_chunks (
                id           SERIAL PRIMARY KEY,
                document_id  INTEGER NOT NULL,
                chunk_index  INTEGER NOT NULL,
                content      TEXT    NOT NULL,
                embedding    vector(384)
            )
        """))
        # HNSW index on embedding column — makes cosine similarity
        # search fast even with hundreds of thousands of chunks.
        # vector_cosine_ops tells pgvector we use cosine distance (<=>)
        await conn.execute(text("""
            CREATE INDEX IF NOT EXISTS document_chunks_embedding_idx
            ON document_chunks
            USING hnsw (embedding vector_cosine_ops)
        """))
        # Index on document_id for fast per-document filtering
        await conn.execute(text("""
            CREATE INDEX IF NOT EXISTS document_chunks_doc_id_idx
            ON document_chunks (document_id)
        """))
    logger.info("document_chunks table and HNSW index ready")

    logger.info(f"✅ {settings.APP_NAME} v{settings.APP_VERSION} started")
    logger.info("📚 Swagger UI : http://localhost:8000/docs")
    logger.info("🗄️  MinIO UI   : http://localhost:9001")
    logger.info("🌸 Flower     : http://localhost:5555")

    yield  # ← App runs here

    # ── SHUTDOWN ───────────────────────────────────────────
    await engine.dispose()
    logger.info(f"👋 {settings.APP_NAME} shut down cleanly")


# ── FastAPI App ────────────────────────────────────────────
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="""
## DocuMind — Multi-Modal AI API Platform

Upload documents and ask questions using AI (RAG pipeline).

### How to authenticate in Swagger:
1. **POST /api/v1/auth/register** — create an account
2. **POST /api/v1/auth/login** — get your JWT token
3. Copy the `access_token` value from the response
4. Click the **Authorize 🔒** button at the top
5. Paste your token in the **Value** field → click Authorize
6. All protected endpoints now work automatically ✅

### Quick flow:
`register` → `login` → `upload document` → `poll status` → `ask question`
    """,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ── CORS ──────────────────────────────────────────────────
# Allows React frontends on port 3000/5173 to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routes ────────────────────────────────────────────────
app.include_router(auth.router,      prefix=settings.API_PREFIX)
app.include_router(documents.router, prefix=settings.API_PREFIX)
app.include_router(chat.router,      prefix=settings.API_PREFIX)
app.include_router(extract.router,   prefix=settings.API_PREFIX)


# ── Custom OpenAPI — Bearer token in Swagger ──────────────
# FIX: Replaces broken OAuth2 flow with simple Bearer input.
# Swagger shows a text box to paste the JWT token directly.
def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema

    openapi_schema = get_openapi(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description=app.description,
        routes=app.routes,
    )

    openapi_schema["components"]["securitySchemes"] = {
        "BearerAuth": {
            "type": "http",
            "scheme": "bearer",
            "bearerFormat": "JWT",
            "description": "Paste your JWT token here (get it from POST /api/v1/auth/login)",
        }
    }

    for path in openapi_schema.get("paths", {}).values():
        for method in path.values():
            method["security"] = [{"BearerAuth": []}]

    app.openapi_schema = openapi_schema
    return app.openapi_schema


app.openapi = custom_openapi


# ── System Endpoints ──────────────────────────────────────
@app.get("/health", tags=["System"])
async def health_check():
    """Health check — used by Docker and monitoring tools."""
    return {
        "status": "healthy",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
    }


@app.get("/", tags=["System"])
async def root():
    """Welcome + links."""
    return {
        "message": f"Welcome to {settings.APP_NAME} API",
        "docs": "http://localhost:8000/docs",
        "health": "http://localhost:8000/health",
    }
