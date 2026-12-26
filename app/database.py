"""SQLAlchemy database session management (SQLite default, PostgreSQL/MySQL ready)."""

from typing import Generator
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from app.config import get_settings


settings = get_settings()

# Normalize Render / Heroku PostgreSQL URLs for SQLAlchemy 2.0+ / 2.1+
# SQLAlchemy 2.1 defaults bare 'postgresql://' to psycopg (v3), while we install psycopg2-binary.
db_url = settings.database_url
if db_url.startswith("postgres://"):
    db_url = db_url.replace("postgres://", "postgresql+psycopg2://", 1)
elif db_url.startswith("postgresql://"):
    db_url = db_url.replace("postgresql://", "postgresql+psycopg2://", 1)

connect_args = {}
if db_url.startswith("sqlite"):
    # Required for FastAPI multi-threaded access when using SQLite
    connect_args = {"check_same_thread": False}

engine = create_engine(
    db_url,
    connect_args=connect_args,
    pool_pre_ping=True,
    future=True,
)

# Enforce foreign key constraints in SQLite (off by default in SQLite!)
if db_url.startswith("sqlite"):
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON;")
        cursor.close()


SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
    future=True,
)

Base = declarative_base()


def init_db() -> None:
    """Create database tables if they do not already exist."""
    from app import models  # noqa: F401 - ensures ORM models are registered
    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped DB session per request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
