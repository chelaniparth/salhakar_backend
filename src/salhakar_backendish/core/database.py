"""Database connection and session management."""

import ssl
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from .config import settings


def _process_database_url(database_url: str) -> tuple[str, bool]:
    """
    Process DATABASE_URL to make it compatible with asyncpg.

    Returns:
        Tuple of (processed_url, ssl_required)
    """
    if not database_url:
        raise ValueError("DATABASE_URL environment variable is required")

    # Ensure the URL uses asyncpg driver
    if database_url.startswith("postgresql://"):
        database_url = database_url.replace("postgresql://", "postgresql+asyncpg://", 1)
    elif not database_url.startswith("postgresql+asyncpg://"):
        raise ValueError("Invalid DATABASE_URL format: must start with postgresql://")

    # Remove sslmode from query string - asyncpg doesn't support it as a query param
    parsed = urlparse(database_url)
    query_params = parse_qs(parsed.query)

    ssl_required = False
    if "sslmode" in query_params:
        ssl_mode = query_params["sslmode"][0].lower()
        ssl_required = ssl_mode in ["require", "prefer", "allow", "verify-ca", "verify-full"]
        del query_params["sslmode"]

    # Reconstruct URL without sslmode
    new_query = urlencode(query_params, doseq=True) if query_params else ""
    new_parsed = parsed._replace(query=new_query)
    database_url = urlunparse(new_parsed)

    return database_url, ssl_required


# Lazy engine creation
_engine = None
_async_session = None


def get_engine():
    """Get or create the async engine (lazy initialization)."""
    global _engine
    if _engine is None:
        database_url, ssl_required = _process_database_url(settings.database_url)

        connect_args = {}
        if ssl_required:
            ssl_context = ssl.create_default_context()
            ssl_context.check_hostname = False
            ssl_context.verify_mode = ssl.CERT_NONE
            connect_args["ssl"] = ssl_context

        _engine = create_async_engine(
            database_url,
            echo=settings.debug,
            connect_args=connect_args,
            pool_size=10,
            max_overflow=20,
            pool_pre_ping=True,
        )
    return _engine


def get_async_session():
    """Get or create the async session factory (lazy initialization)."""
    global _async_session
    if _async_session is None:
        _async_session = sessionmaker(
            get_engine(),
            class_=AsyncSession,
            expire_on_commit=False,
        )
    return _async_session


# For backward compatibility
try:
    engine = get_engine()
except ValueError:
    engine = None


async def get_db():
    """Dependency to get database session."""
    session_factory = get_async_session()
    async with session_factory() as session:
        yield session
