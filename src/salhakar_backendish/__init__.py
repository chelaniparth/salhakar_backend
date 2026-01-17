"""Salhakar Backend - Legal Platform API."""

__version__ = "1.0.0"


def main() -> None:
    """Entry point for CLI."""
    import uvicorn
    uvicorn.run(
        "salhakar_backendish.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
