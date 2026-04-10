from pydantic import BaseModel, EmailStr, field_validator
from datetime import datetime
from typing import Optional


# ── Request Schemas (what CLIENT sends TO us) ─────────────────────────────────

class UserRegister(BaseModel):
    """Validates the registration request body."""
    email: EmailStr                  # pydantic validates email format automatically
    full_name: str
    password: str

    @field_validator("password")
    @classmethod
    def password_strength(cls, v: str) -> str:
        """
        Custom validator — runs automatically when this schema is used.
        Pydantic calls all @field_validators before accepting the data.
        """
        if len(v) < 8:
            raise ValueError("Password must be at least 8 characters")
        if not any(c.isupper() for c in v):
            raise ValueError("Password must contain at least one uppercase letter")
        return v

    @field_validator("full_name")
    @classmethod
    def name_not_empty(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Full name cannot be empty")
        return v


class UserLogin(BaseModel):
    """Login request — just email and password."""
    email: EmailStr
    password: str


# ── Response Schemas (what WE send TO client) ─────────────────────────────────
# These control exactly what fields are exposed in the API response.
# NEVER return the SQLAlchemy model directly — it exposes hashed_password etc.

class UserResponse(BaseModel):
    """Safe user data to return in API responses."""
    id: int
    email: str
    full_name: str
    is_active: bool
    created_at: datetime

    # model_config tells Pydantic: "read data from ORM object attributes"
    # Without this, Pydantic only reads from dicts, not SQLAlchemy model instances
    model_config = {"from_attributes": True}


class TokenResponse(BaseModel):
    """Response after successful login."""
    access_token: str
    token_type: str = "bearer"
    expires_in: int              # seconds until expiry — frontend uses this for auto-logout
    user: UserResponse


class MessageResponse(BaseModel):
    """Generic message response for simple confirmations."""
    message: str
    success: bool = True