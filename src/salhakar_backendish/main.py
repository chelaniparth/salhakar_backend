"""Main FastAPI application - assembles all routers."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Depends, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from sqlalchemy.ext.asyncio import AsyncSession

from .core.database import get_db

from .routers import (
    acts_router,
    auth_router,
    bookmarks_router,
    calendar_router,
    chat_router,
    feedback_router,
    judgments_router,
    law_mapping_router,
    notes_router,
    user_router,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    print("Starting Salhakar Backend API...")
    yield
    # Shutdown
    print("Shutting down Salhakar Backend API...")


# Create FastAPI app
app = FastAPI(
    title="Salhakar Legal Platform API",
    description="API for Indian Court Judgments, Acts, and Legal Research",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(auth_router)
app.include_router(judgments_router)
app.include_router(acts_router)
app.include_router(law_mapping_router)
app.include_router(bookmarks_router)
app.include_router(chat_router)
app.include_router(calendar_router)
app.include_router(notes_router)
app.include_router(feedback_router)
app.include_router(user_router)


# Health check endpoint
@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "salhakar-backend"}


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Salhakar Legal Platform API",
        "version": "1.0.0",
        "endpoints": {
            "auth": {
                "signup": "POST /api/auth/signup",
                "login": "POST /api/auth/login",
                "refresh": "POST /api/auth/refresh",
                "logout": "POST /api/auth/logout",
                "sessions": "GET /api/auth/sessions",
                "me": "GET /api/auth/me",
            },
            "judgments": {
                "high_court": "GET /api/judgements",
                "high_court_by_id": "GET /api/judgements/{judgement_id}",
                "high_court_summary": "POST /api/judgements/{judgement_id}/summary",
                "high_court_search": "GET /api/judgements_search",
                "supreme_court": "GET /api/supreme-court-judgements",
                "supreme_court_by_id": "GET /api/supreme-court-judgements/{judgement_id}",
                "supreme_court_search": "GET /api/supreme-court-judgements/search",
                "supreme_court_summary": "POST /api/supreme-court-judgements/{judgement_id}/summary",
                "courts": "GET /api/courts",
            },
            "acts": {
                "central_acts": "GET /api/acts/central-acts",
                "central_act_by_id": "GET /api/acts/central-acts/{act_id}",
                "state_acts": "GET /api/acts/state-acts",
                "state_act_by_id": "GET /api/acts/state-acts/{act_id}",
                "search": "GET /api/acts/search",
                "states": "GET /api/acts/states",
                "ministries": "GET /api/acts/ministries",
            },
            "law_mapping": {
                "list": "GET /api/law_mapping",
                "by_id": "GET /api/law_mapping/{mapping_id}",
                "summary": "POST /api/law_mapping/{mapping_id}/summary",
            },
            "bookmarks": {
                "list": "GET /api/bookmarks",
                "folders": "GET /api/bookmarks/folders",
                "create_folder": "POST /api/bookmarks/folders",
            },
            "notes": {
                "list": "GET /api/notes",
                "create": "POST /api/notes",
                "folders": "GET /api/notes/folders",
            },
            "calendar": {
                "events": "GET /api/calendar/events",
                "create_event": "POST /api/calendar/events",
            },
            "chat": {
                "ai_assistant": "POST /api/ai_assistant",
                "sessions": "GET /api/chat/sessions",
            },
            "user": {
                "profile": "GET /api/user/profile",
            },
        },
        "health": "/health",
        "docs": "/docs",
        "redoc": "/redoc",
        "user_types": {
            "1": "Student",
            "2": "Lawyer",
            "3": "Corporate",
            "4": "Other",
        },
    }


# Direct alias endpoints for frontend compatibility (without /acts/ prefix)
@app.get("/api/central_acts/{act_id}", tags=["Acts"])
async def get_central_act_direct(
    act_id: int,
    format: str = Query("json", description="Response format: 'json', 'html', or 'markdown'"),
    db: AsyncSession = Depends(get_db),
):
    """Direct endpoint for central acts (alias for /api/acts/central_acts/{act_id})."""
    from .routers.acts import get_central_act_by_id
    return await get_central_act_by_id(act_id=act_id, format=format, db=db)


@app.get("/api/state_acts/{act_id}", tags=["Acts"])
async def get_state_act_direct(
    act_id: int,
    format: str = Query("json", description="Response format: 'json', 'html', or 'markdown'"),
    db: AsyncSession = Depends(get_db),
):
    """Direct endpoint for state acts (alias for /api/acts/state_acts/{act_id})."""
    from .routers.acts import get_state_act_by_id
    return await get_state_act_by_id(act_id=act_id, format=format, db=db)
