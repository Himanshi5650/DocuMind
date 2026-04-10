from sqlalchemy import String, Boolean, DateTime, func
from sqlalchemy.orm import Mapped, mapped_column, relationship
from datetime import datetime
from app.core.database import Base


class User(Base):
    """
    Represents a registered user.
    
    Mapped[] + mapped_column() is SQLAlchemy 2.0 style — 
    it's type-safe and plays well with mypy/pyright.
    Old style was Column(String) — you'll see both in tutorials,
    this newer style is what production codebases use.
    """
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)

    # server_default=func.now() means the DB sets this — not Python
    # This is safer across timezones and distributed systems
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), onupdate=func.now())

    # One user → many documents
    # back_populates creates a two-way link: user.documents and document.owner both work
    # lazy="selectin" means when you load a user, documents are loaded in a separate
    # SELECT query automatically — avoids the N+1 query problem
    documents: Mapped[list["Document"]] = relationship(
        "Document",
        back_populates="owner",
        lazy="selectin"
    )

    def __repr__(self):
        return f"<User id={self.id} email={self.email}>"