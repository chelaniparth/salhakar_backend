"""API Routers - organized by domain."""

from .auth import router as auth_router
from .judgments import router as judgments_router
from .acts import router as acts_router
from .law_mapping import router as law_mapping_router
from .bookmarks import router as bookmarks_router
from .chat import router as chat_router
from .calendar import router as calendar_router
from .notes import router as notes_router
from .feedback import router as feedback_router
from .user import router as user_router

__all__ = [
    "auth_router",
    "judgments_router",
    "acts_router",
    "law_mapping_router",
    "bookmarks_router",
    "chat_router",
    "calendar_router",
    "notes_router",
    "feedback_router",
    "user_router",
]
