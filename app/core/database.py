from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase
from app.core.config import get_settings

settings = get_settings()

# ── Engine ────────────────────────────────────────────────────────────────────
# create_async_engine gives us a NON-BLOCKING database connection
# pool_pre_ping=True means SQLAlchemy checks if a connection is alive before using it
# This prevents "connection closed" errors after long idle periods
engine = create_async_engine(
    settings.DATABASE_URL,
    echo=settings.DEBUG,       # logs all SQL queries when DEBUG=True — great for development
    pool_pre_ping=True,
    pool_size=10,              # max 10 simultaneous DB connections
    max_overflow=20,           # allow 20 extra connections in bursts
)

# ── Session Factory ───────────────────────────────────────────────────────────
# AsyncSessionLocal is a factory — calling it creates a new session
# expire_on_commit=False means objects stay usable after a commit
# (important in async code where you might access attributes after committing)
AsyncSessionLocal = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)

# ── Base Class ────────────────────────────────────────────────────────────────
# All our SQLAlchemy models will inherit from this Base
# It keeps track of all models for migrations (Alembic)
class Base(DeclarativeBase):
    pass

# ── Dependency ────────────────────────────────────────────────────────────────
# This is a FastAPI dependency — used with Depends(get_db) in route handlers
# It opens a session, yields it to the route, then closes it automatically
# The try/finally guarantees the session closes even if an exception occurs
async def get_db() -> AsyncSession:
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()