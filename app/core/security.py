from datetime import datetime, timedelta, timezone
from typing import Optional

from jose import JWTError, jwt
from passlib.context import CryptContext
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.core.config import get_settings
from app.core.database import get_db

settings = get_settings()

# ── Password Hashing ──────────────────────────────────────
# bcrypt is intentionally slow — makes brute force impractical
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def hash_password(plain_password: str) -> str:
    """Hash a plain password. Call on registration."""
    return pwd_context.hash(plain_password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Check plain password against stored hash. Call on login."""
    return pwd_context.verify(plain_password, hashed_password)


# ── Bearer Token Scheme ───────────────────────────────────
# FIX: HTTPBearer replaces OAuth2PasswordBearer.
#
# OAuth2PasswordBearer caused 422 errors in Swagger because it
# sends username+password as form fields, but our login uses
# email+password as JSON — a format mismatch.
#
# HTTPBearer shows a simple "paste your token" text box instead.
# auto_error=True → FastAPI returns 401 automatically if no token
# is provided, without needing manual None checks.
http_bearer = HTTPBearer(auto_error=True)


# ── JWT Creation ──────────────────────────────────────────
def create_access_token(
    data: dict,
    expires_delta: Optional[timedelta] = None
) -> str:
    """
    Create a signed JWT token.

    Structure: header.payload.signature
    - payload contains: {"sub": "user_id", "exp": timestamp}
    - Anyone can READ the payload (it's base64)
    - Nobody can FORGE it without the SECRET_KEY
    """
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + (
        expires_delta or timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, settings.SECRET_KEY, algorithm=settings.ALGORITHM)


def decode_access_token(token: str) -> Optional[dict]:
    """
    Verify and decode a JWT token.
    Returns payload dict if valid, None if expired or tampered.
    """
    try:
        return jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
    except JWTError:
        return None


# ── Route Protection Dependency ───────────────────────────
async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(http_bearer),
    db: AsyncSession = Depends(get_db)
):
    """
    FastAPI dependency that protects any route.

    Add Depends(get_current_user) to any route handler and it:
    1. Extracts the Bearer token from Authorization header
    2. Verifies JWT signature + expiry
    3. Loads the user from DB
    4. Returns 401 automatically if anything fails
    5. Injects the User object into the route if valid

    HOW TO USE IN SWAGGER:
    1. POST /api/v1/auth/login → copy the access_token
    2. Click Authorize 🔒 at top of /docs
    3. Paste token in Value field (NO "Bearer " prefix needed)
    4. Click Authorize — all routes now work
    """
    invalid_exc = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Token is invalid or has expired. Please login again.",
        headers={"WWW-Authenticate": "Bearer"},
    )

    # credentials.credentials = raw token string
    # HTTPBearer automatically strips "Bearer " prefix
    payload = decode_access_token(credentials.credentials)
    if payload is None:
        raise invalid_exc

    user_id: str = payload.get("sub")
    if user_id is None:
        raise invalid_exc

    # Import inside function to avoid circular imports at module load time
    from app.models.user import User

    result = await db.execute(
        select(User).where(User.id == int(user_id))
    )
    user = result.scalar_one_or_none()

    if user is None:
        raise invalid_exc

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This account has been deactivated.",
        )

    return user
