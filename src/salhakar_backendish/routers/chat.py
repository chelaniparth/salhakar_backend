"""Chat routes - AI assistant and conversation management."""

import json
import logging
import os
from typing import Dict, List, Optional

import httpx
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, Query, Body
from sqlalchemy import select, update, func
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.database import get_db
from ..core.security import get_current_user, get_current_user_optional
from ..models import ChatMessage, ChatSession, User, IndianJudgements
from ..schemas.chat import (
    AIAssistantRequest,
    AIAssistantResponse,
    YouTubeSummaryRequest,
    YouTubeSummaryResponse,
    JudgmentAIAssistantRequest,
    TranscriptionResponse,
    AISearchRequest,
    AISearchResponse,
)
from ..services.pdf import get_pdf_url, pdf_url_to_markdown

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Chat"])

# Environment variables for AI services
LLM_AGENT_API_KEY = os.getenv("LLM_AGENT_API_KEY")
LLM_AGENT_BASE_URL = os.getenv("LLM_AGENT_BASE_URL", "https://inference.do-ai.run")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GOOGLE_AI_API_KEY = os.getenv("GOOGLE_AI_API_KEY")

# Base URL for internal API calls (judgment search endpoints)
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8004")


# ===== Helper Functions =====


async def get_or_create_session(
    db: AsyncSession,
    session_id: Optional[int],
    user_id: int,
    first_message: str,
) -> ChatSession:
    """Get existing session or create new one."""
    if session_id:
        result = await db.execute(
            select(ChatSession).where(
                ChatSession.id == session_id,
                ChatSession.user_id == user_id,
            )
        )
        session = result.scalar_one_or_none()
        if session:
            return session

    # Create new session
    session = ChatSession(
        user_id=user_id,
        title=first_message[:50] if first_message else "New Chat",
        status="active",
    )
    db.add(session)
    await db.commit()
    await db.refresh(session)
    return session


async def get_conversation_history(
    db: AsyncSession,
    session_id: int,
    limit: int = 10,
) -> List[Dict]:
    """Get last N messages for context."""
    result = await db.execute(
        select(ChatMessage)
        .where(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at.desc())
        .limit(limit)
    )
    messages = result.scalars().all()
    return [{"role": msg.role, "content": msg.content} for msg in reversed(messages)]


async def save_message(
    db: AsyncSession,
    session_id: int,
    role: str,
    content: str,
    model_used: Optional[str] = None,
    metadata: Optional[Dict] = None,
) -> ChatMessage:
    """Save a message to the database."""
    message = ChatMessage(
        session_id=session_id,
        role=role,
        content=content,
        model_used=model_used,
        message_metadata=metadata,
    )
    db.add(message)
    await db.commit()
    await db.refresh(message)
    return message


async def update_session_timestamp(db: AsyncSession, session_id: int):
    """Update session's last_message_at timestamp."""
    await db.execute(
        update(ChatSession)
        .where(ChatSession.id == session_id)
        .values(last_message_at=func.now())
    )
    await db.commit()


# ===== LangChain ReAct Agent Tools =====


async def search_high_court_judgments_tool(
    query: str,
    court: str = "",
    judge: str = "",
    year: int = None,
    size: int = 10,
    sort_by_date: str = "desc",
) -> str:
    """Search High Court judgments using Elasticsearch. Returns relevant cases with metadata.

    Args:
        query: Search query for High Court cases
        court: Filter by court name (optional)
        judge: Filter by judge name (optional)
        year: Filter by decision year (optional)
        size: Number of results (default: 10, max: 10)
        sort_by_date: Sort order - 'desc' for recent first (default), 'asc' for oldest first.
    """
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            params = {
                "q": query,
                "size": min(size, 10),
                "offset": 0,
                "highlight": True,
            }
            if court:
                params["court_name"] = court
            if judge:
                params["judge"] = judge
            if year:
                params["year"] = year

            response = await client.get(f"{API_BASE_URL}/api/judgements_search", params=params)
            if response.status_code == 200:
                data = response.json()
                results = data.get("results", [])
                formatted = {
                    "success": True,
                    "total_results": data.get("total", 0),
                    "results": [
                        {
                            "id": r.get("id"),
                            "title": r.get("title"),
                            "court": r.get("court_name"),
                            "judge": r.get("judge"),
                            "date": r.get("decision_date"),
                            "cnr": r.get("cnr"),
                            "snippet": r.get("highlights", {}).get("pdf_text", [""])[0][:400]
                            if r.get("highlights")
                            else "",
                            "frontend_url": f"https://salhakar.space/judgment/high-court/{r.get('id')}"
                            if r.get("id")
                            else None,
                            "api_endpoint": f"{API_BASE_URL}/api/judgements/{r.get('id')}"
                            if r.get("id")
                            else None,
                        }
                        for r in results[:10]
                        if r.get("id")
                    ],
                }
                return json.dumps(formatted)
            else:
                return json.dumps({"success": False, "error": f"API returned {response.status_code}"})
    except Exception as e:
        return json.dumps({"success": False, "error": str(e)})


async def search_supreme_court_judgments_tool(
    query: str = "",
    judge: str = "",
    petitioner: str = "",
    respondent: str = "",
    cnr: str = "",
    year: int = None,
    size: int = 10,
    sort_by_date: str = "desc",
) -> str:
    """Search Supreme Court judgments using Elasticsearch. Returns detailed judgments with highlights.

    Args:
        query: Search query (optional)
        judge: Filter by judge name (optional, supports partial matching)
        petitioner: Filter by petitioner (optional)
        respondent: Filter by respondent (optional)
        cnr: Filter by CNR number (optional, exact match)
        year: Filter by decision year (optional)
        size: Number of results (default: 10, max: 10)
        sort_by_date: Sort order - 'desc' for recent first (default), 'asc' for oldest first.
    """
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            params = {
                "size": min(size, 10),
                "offset": 0,
            }
            if query:
                params["q"] = query
            if judge:
                params["judge"] = judge
            if petitioner:
                params["petitioner"] = petitioner
            if respondent:
                params["respondent"] = respondent
            if cnr:
                params["cnr"] = cnr
            if year:
                params["year"] = year

            response = await client.get(
                f"{API_BASE_URL}/api/supreme-court-judgements/search", params=params
            )
            if response.status_code == 200:
                data = response.json()
                results = data.get("results", [])
                formatted = {
                    "success": True,
                    "total_results": data.get("total", 0),
                    "results": [
                        {
                            "id": r.get("id"),
                            "title": r.get("title"),
                            "judge": r.get("judge"),
                            "date": r.get("decision_date"),
                            "cnr": r.get("cnr"),
                            "snippet": r.get("highlights", {}).get("pdf_text", [""])[0][:400]
                            if r.get("highlights")
                            else "",
                            "frontend_url": f"https://salhakar.space/judgment/supreme-court/{r.get('id')}"
                            if r.get("id")
                            else None,
                            "api_endpoint": f"{API_BASE_URL}/api/supreme-court-judgements/search?cnr={r.get('cnr')}",
                        }
                        for r in results[:10]
                        if r.get("id")
                    ],
                }
                return json.dumps(formatted)
            else:
                return json.dumps({"success": False, "error": f"API returned {response.status_code}"})
    except Exception as e:
        return json.dumps({"success": False, "error": str(e)})


async def search_acts_tool(query: str, limit: int = 10) -> str:
    """Search Indian legal acts and statutes (IPC, CrPC, Constitution, BNS, etc.)."""
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            params = {
                "q": query,
                "size": limit,
            }
            response = await client.get(f"{API_BASE_URL}/api/acts/search", params=params)
            if response.status_code == 200:
                data = response.json()
                results = data.get("results", [])
                formatted = {
                    "success": True,
                    "total_results": data.get("total", len(results)),
                    "query": data.get("query", query),
                    "results": [
                        {
                            "act_id": r.get("act_id"),
                            "act_name": r.get("short_title", "Unknown Act"),
                            "year": r.get("year"),
                            "act_number": r.get("act_number"),
                            "ministry": r.get("ministry"),
                            "department": r.get("department"),
                            "content_snippet": " ".join(
                                r.get("highlights", {}).get("content", [""])[:2]
                            )[:600]
                            if r.get("highlights")
                            else "",
                            "highlights": r.get("highlights", {}).get("content", [])[:3]
                            if r.get("highlights")
                            else [],
                            "pdf_url": r.get("pdf_url"),
                            "api_endpoint": f"{API_BASE_URL}/api/central_acts/{r.get('act_id')}"
                            if r.get("act_id")
                            else None,
                        }
                        for r in results[:limit]
                    ],
                }
                return json.dumps(formatted)
            else:
                return json.dumps({"success": False, "error": f"API returned {response.status_code}"})
    except Exception as e:
        return json.dumps({"success": False, "error": str(e)})


async def get_judgment_details_tool(
    judgment_id: int, court_type: str = "high_court", format: str = "markdown"
) -> str:
    """Get full judgment details by ID. Use when user asks to 'explain this judgment'.

    Args:
        judgment_id: The ID of the judgment (from search results)
        court_type: Either 'high_court' or 'supreme_court'
        format: 'markdown' (default, best for AI analysis) or 'json' (metadata only)

    Returns full judgment content in markdown format for AI to analyze and explain.
    """
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            if court_type.lower() == "supreme_court":
                endpoint = f"{API_BASE_URL}/api/supreme-court-judgements/{judgment_id}"
            else:
                endpoint = f"{API_BASE_URL}/api/judgements/{judgment_id}"

            params = {"format": format}
            response = await client.get(endpoint, params=params)

            if response.status_code == 200:
                if format == "markdown":
                    content = response.text
                    return json.dumps(
                        {
                            "success": True,
                            "judgment_id": judgment_id,
                            "court_type": court_type,
                            "format": format,
                            "content": content[:50000],
                            "content_length": len(content),
                            "message": "Full judgment content in markdown format.",
                        }
                    )
                else:
                    data = response.json()
                    return json.dumps(
                        {
                            "success": True,
                            "judgment_id": judgment_id,
                            "court_type": court_type,
                            "metadata": data,
                        }
                    )
            else:
                return json.dumps(
                    {"success": False, "error": f"API returned {response.status_code}: {response.text[:200]}"}
                )
    except Exception as e:
        return json.dumps({"success": False, "error": str(e)})


def create_langchain_tools():
    """Create LangChain tools with proper async support."""
    from langchain.tools import StructuredTool
    from pydantic import BaseModel, Field

    # Define input schemas
    class HighCourtSearchInput(BaseModel):
        query: str = Field(description="Search query for High Court cases")
        court: str = Field(default="", description="Filter by court name")
        judge: str = Field(default="", description="Filter by judge name")
        year: int = Field(default=None, description="Filter by year")
        size: int = Field(default=10, description="Number of results")
        sort_by_date: str = Field(
            default="desc",
            description="Sort order: 'desc' for recent first, 'asc' for oldest first",
        )

    class SupremeCourtSearchInput(BaseModel):
        query: str = Field(default="", description="Search query")
        judge: str = Field(default="", description="Filter by judge name")
        petitioner: str = Field(default="", description="Filter by petitioner")
        respondent: str = Field(default="", description="Filter by respondent")
        cnr: str = Field(default="", description="Filter by CNR number")
        year: int = Field(default=None, description="Filter by year")
        size: int = Field(default=10, description="Number of results")
        sort_by_date: str = Field(
            default="desc",
            description="Sort order: 'desc' for recent first, 'asc' for oldest first",
        )

    class ActsSearchInput(BaseModel):
        query: str = Field(description="Search query for acts")
        limit: int = Field(default=10, description="Number of results")

    class GetJudgmentDetailsInput(BaseModel):
        judgment_id: int = Field(description="The ID of the judgment (from search results)")
        court_type: str = Field(
            default="high_court", description="Either 'high_court' or 'supreme_court'"
        )
        format: str = Field(
            default="markdown",
            description="'markdown' (default, best for AI analysis) or 'json' (metadata only)",
        )

    return [
        StructuredTool.from_function(
            coroutine=search_high_court_judgments_tool,
            name="search_high_court_judgments",
            description="Search High Court judgments using Elasticsearch. Returns relevant cases with highlights, titles, judges, dates, and id field. CRITICAL: For citations, construct URL as https://salhakar.space/judgment/high-court/ID_VALUE by replacing ID_VALUE with the actual 'id' field from results. IMPORTANT: When user asks for 'recent judgments', set sort_by_date='desc' to get newest first.",
            args_schema=HighCourtSearchInput,
        ),
        StructuredTool.from_function(
            coroutine=search_supreme_court_judgments_tool,
            name="search_supreme_court_judgments",
            description="Search Supreme Court of India judgments using Elasticsearch. Returns detailed judgments with parties, citations, and id field. CRITICAL: For citations, construct URL as https://salhakar.space/judgment/supreme-court/ID_VALUE by replacing ID_VALUE with the actual 'id' field from results. IMPORTANT: When user asks for 'recent judgments', set sort_by_date='desc' to get newest first.",
            args_schema=SupremeCourtSearchInput,
        ),
        StructuredTool.from_function(
            coroutine=search_acts_tool,
            name="search_acts",
            description="Search Indian legal acts and statutes (IPC, CrPC, BNS - Bharatiya Nyaya Sanhita, Constitution, etc.). Use this when user asks 'what is section X of Y' or 'explain section X'. Returns act details with highlights showing relevant sections. IMPORTANT: For BNS queries, search for 'Bharatiya Nyaya Sanhita' or 'BNS' along with the section number.",
            args_schema=ActsSearchInput,
        ),
        StructuredTool.from_function(
            coroutine=get_judgment_details_tool,
            name="get_judgment_details",
            description="Get full judgment content by ID in markdown format. CRITICAL: Use this tool when user asks to 'explain this judgment', 'analyze this case', 'what does this judgment say', or needs deep dive into a specific judgment. The judgment_id comes from search results. Returns full markdown content that AI can analyze and explain to the user.",
            args_schema=GetJudgmentDetailsInput,
        ),
    ]


# ===== Chat Session Endpoints =====


@router.get("/chat/sessions")
async def get_user_sessions(
    current_user: Optional[User] = Depends(get_current_user_optional),
    db: AsyncSession = Depends(get_db),
) -> List[Dict]:
    """
    Get all chat sessions for the current authenticated user.
    Returns list of sessions with metadata for sidebar display.

    Sessions are filtered by user_id. If no auth token provided, uses fallback user for testing.
    """
    # Get user_id from authenticated user, or fallback for testing
    if current_user:
        user_id = current_user.userid
    else:
        # Fallback for testing when no auth token provided
        result = await db.execute(select(User).limit(1))
        user = result.scalar_one_or_none()
        user_id = user.userid if user else 14

    # Get all sessions for user, ordered by last message time
    result = await db.execute(
        select(ChatSession)
        .where(ChatSession.user_id == user_id, ChatSession.status == "active")
        .order_by(ChatSession.last_message_at.desc().nullslast(), ChatSession.created_at.desc())
    )
    sessions = result.scalars().all()

    # Get message counts for each session
    sessions_with_counts = []
    for session in sessions:
        # Count messages in this session
        msg_count_result = await db.execute(
            select(func.count(ChatMessage.id))
            .where(ChatMessage.session_id == session.id)
        )
        message_count = msg_count_result.scalar() or 0

        # Get first user message for preview (if title not set)
        if not session.title:
            first_msg_result = await db.execute(
                select(ChatMessage.content)
                .where(ChatMessage.session_id == session.id, ChatMessage.role == "user")
                .order_by(ChatMessage.created_at.asc())
                .limit(1)
            )
            first_message = first_msg_result.scalar_one_or_none()
            if first_message:
                session.title = first_message[:50]  # Auto-generate title from first message

        sessions_with_counts.append({
            "id": session.id,
            "title": session.title or "New Chat",
            "created_at": session.created_at.isoformat() if session.created_at else None,
            "last_message_at": session.last_message_at.isoformat() if session.last_message_at else None,
            "message_count": message_count,
            "status": session.status
        })

    return sessions_with_counts


@router.get("/chat/sessions/{session_id}/messages")
async def get_session_messages(
    session_id: int,
    limit: int = Query(50, ge=1, le=100),
    current_user: Optional[User] = Depends(get_current_user_optional),
    db: AsyncSession = Depends(get_db),
) -> List[Dict]:
    """
    Get all messages for a specific chat session.
    Used to load conversation history when user clicks on a session.

    Only returns messages if the session belongs to the authenticated user.
    """
    # Get user_id from authenticated user, or fallback for testing
    if current_user:
        user_id = current_user.userid
    else:
        # Fallback for testing when no auth token provided
        result = await db.execute(select(User).limit(1))
        user = result.scalar_one_or_none()
        user_id = user.userid if user else 14

    # Check if session exists and belongs to user
    session_result = await db.execute(
        select(ChatSession)
        .where(ChatSession.id == session_id, ChatSession.user_id == user_id)
    )
    session = session_result.scalar_one_or_none()

    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    # Get messages for this session
    result = await db.execute(
        select(ChatMessage)
        .where(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at.asc())
        .limit(limit)
    )
    messages = result.scalars().all()

    return [
        {
            "id": msg.id,
            "role": msg.role,
            "content": msg.content,
            "created_at": msg.created_at.isoformat() if msg.created_at else None
        }
        for msg in messages
    ]


@router.delete("/chat/sessions/{session_id}")
async def delete_session(
    session_id: int,
    current_user: Optional[User] = Depends(get_current_user_optional),
    db: AsyncSession = Depends(get_db),
):
    """
    Delete (archive) a chat session.

    Only allows deletion if the session belongs to the authenticated user.
    """
    # Get user_id from authenticated user, or fallback for testing
    if current_user:
        user_id = current_user.userid
    else:
        # Fallback for testing when no auth token provided
        result = await db.execute(select(User).limit(1))
        user = result.scalar_one_or_none()
        user_id = user.userid if user else 14

    # Verify session belongs to user
    result = await db.execute(
        select(ChatSession)
        .where(ChatSession.id == session_id, ChatSession.user_id == user_id)
    )
    session = result.scalar_one_or_none()

    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    # Soft delete (mark as deleted)
    session.status = "deleted"
    await db.commit()

    return {"message": "Session deleted successfully"}


@router.patch("/chat/sessions/{session_id}")
async def update_session_title(
    session_id: int,
    title: str = Body(..., embed=True),
    current_user: Optional[User] = Depends(get_current_user_optional),
    db: AsyncSession = Depends(get_db),
):
    """
    Update the title of a chat session.

    Only allows update if the session belongs to the authenticated user.
    """
    # Get user_id from authenticated user, or fallback for testing
    if current_user:
        user_id = current_user.userid
    else:
        # Fallback for testing when no auth token provided
        result = await db.execute(select(User).limit(1))
        user = result.scalar_one_or_none()
        user_id = user.userid if user else 14

    # Verify session belongs to user
    result = await db.execute(
        select(ChatSession)
        .where(ChatSession.id == session_id, ChatSession.user_id == user_id)
    )
    session = result.scalar_one_or_none()

    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    session.title = title
    await db.commit()

    return {"message": "Session title updated", "title": title}


# ===== AI Assistant Endpoint =====


@router.post("/ai_assistant", response_model=AIAssistantResponse)
async def ai_assistant(
    request: AIAssistantRequest,
    current_user: Optional[User] = Depends(get_current_user_optional),
    db: AsyncSession = Depends(get_db),
) -> AIAssistantResponse:
    """
    AI assistant using V2 + Maverick Pipeline.

    This uses an improved 2-step pipeline:
    1. V2 Pipeline → Concept extraction + sophisticated ES query building
    2. Maverick Model → Format results into detailed answer with citations

    Benefits over old pipeline:
    - Better search quality (concept extraction vs keyword extraction)
    - Fewer LLM calls (2 instead of 4)
    - More reliable ES queries (deterministic Python building)
    - Auto index selection (V2 picks the right database)

    Total: 2 LLM calls (V2 concept extraction + Maverick answer)
    """
    from ..services.v2_maverick_pipeline import run_v2_maverick_search

    # Get user_id from authenticated user, or fallback for testing
    if current_user:
        user_id = current_user.userid
    else:
        # Fallback for testing when no auth token provided
        result = await db.execute(select(User).limit(1))
        user = result.scalar_one_or_none()
        user_id = user.userid if user else 1

    # Get or create chat session
    session_id_int = (
        int(request.session_id) if request.session_id and request.session_id.isdigit() else None
    )
    session = await get_or_create_session(db, session_id_int, user_id, request.message)

    # Save user message
    await save_message(db, session.id, "user", request.message)

    # Get conversation history for context (last 4 messages)
    history = await get_conversation_history(db, session.id, limit=4)

    try:
        # Run V2 + Maverick pipeline with conversation history
        # Note: db_enabled and web_enabled can be added to request schema later
        pipeline_result = await run_v2_maverick_search(
            query=request.message,
            db_enabled=True,  # Default: search database
            web_enabled=False,  # Default: no web search (can be enabled later)
            target_index=None,  # Auto-select based on query
            k=request.limit or 10,
            history=history,
        )

        reply = pipeline_result["answer"]
        tools_used = pipeline_result.get("tools_used", [])
        target_index = pipeline_result.get("target_index")
        query_type = pipeline_result.get("query_type", "legal_search")
        models_used = pipeline_result.get("models_used", [])

        # Save AI response
        model_used = ", ".join(models_used) if models_used else "v2_maverick_pipeline"
        await save_message(
            db,
            session.id,
            "assistant",
            reply,
            model_used=model_used,
            metadata={
                "agent": "v2_maverick_pipeline",
                "query_type": query_type,
                "target_index": target_index,
                "tools_used": tools_used,
                "models_used": models_used,
                "documents_count": len(pipeline_result.get("documents", [])),
            },
        )
        await update_session_timestamp(db, session.id)

        return AIAssistantResponse(
            reply=reply,
            used_tools=len(tools_used) > 0,
            tool_used=", ".join(tools_used) if tools_used else None,
            search_info={
                "agent": "v2_maverick_pipeline",
                "query_type": query_type,
                "target_index": target_index,
                "models_used": models_used,
                "documents_found": len(pipeline_result.get("documents", [])),
            },
            session_id=session.id,
        )

    except Exception as e:
        logger.exception(f"V2 + Maverick Pipeline failed: {e}")
        raise HTTPException(
            status_code=502,
            detail=f"AI assistant failed to respond: {e}",
        ) from e


# ===== AI Search Endpoint (AI Query Builder) =====


@router.post("/ai_search", response_model=AISearchResponse)
async def ai_search_endpoint(
    request: AISearchRequest,
) -> AISearchResponse:
    """
    AI-powered Elasticsearch search.

    Uses LLM to build complex Elasticsearch queries from natural language.
    Supports:
    - Boolean logic (AND, OR, NOT)
    - Dynamic field boosting
    - Date range filtering
    - Fuzzy matching
    - Smart sorting

    **Examples:**
    - "Bombay or Delhi High Court cases about property disputes by Justice Chandrachud in the last 5 years"
    - "Recent murder cases under Section 302 excluding dismissed cases"
    - "Supreme Court judgments about bail in PMLA cases from 2020 to 2024"
    - "Cases involving Tata vs Mistry decided by Justice Nariman"

    The AI analyzes your query and generates an optimal Elasticsearch query with
    appropriate boosting, filters, and boolean logic.
    """
    from ..services.ai_query_builder import ai_search

    try:
        # Validate target_index
        valid_indices = ["high_court", "supreme_court", "central_acts"]
        target_index = request.target_index.lower()
        if target_index not in valid_indices:
            return AISearchResponse(
                success=False,
                error=f"Invalid target_index. Must be one of: {valid_indices}",
            )

        # Execute AI-powered search
        result = await ai_search(
            query=request.query,
            target_index=target_index,
            size=request.size,
        )

        return AISearchResponse(**result)

    except Exception as e:
        logger.exception(f"AI Search failed: {e}")
        return AISearchResponse(
            success=False,
            error=str(e),
        )


@router.post("/ai_search/query")
async def ai_search_query_preview(
    request: AISearchRequest,
) -> Dict:
    """
    Preview the AI-generated Elasticsearch query without executing it.

    Useful for debugging and understanding what query the AI generates.
    Returns the raw Elasticsearch query JSON.
    """
    from ..services.ai_query_builder import ai_build_query_only

    try:
        valid_indices = ["high_court", "supreme_court", "central_acts"]
        target_index = request.target_index.lower()
        if target_index not in valid_indices:
            return {"error": f"Invalid target_index. Must be one of: {valid_indices}"}

        result = await ai_build_query_only(
            query=request.query,
            target_index=target_index,
        )

        return {
            "success": True,
            "user_query": request.query,
            "target_index": target_index,
            "es_query": result.get("es_query"),
            "explanation": result.get("explanation"),
            "index_name": result.get("index_name"),
            "is_fallback": result.get("fallback", False),
        }

    except Exception as e:
        logger.exception(f"AI Query Build failed: {e}")
        return {"success": False, "error": str(e)}


# ===== AI Search V2 (Two-Stage Pipeline) =====


@router.post("/ai_search_v2", response_model=AISearchResponse)
async def ai_search_v2_endpoint(
    request: AISearchRequest,
) -> AISearchResponse:
    """
    AI-powered Elasticsearch search using the Two-Stage Pipeline (V2).

    This improved version uses a two-stage approach:
    1. **Stage 1 (LLM)**: Extract concepts, synonyms, entities, and filters from natural language
    2. **Stage 2 (Python)**: Build valid ES queries deterministically from extracted concepts

    **Key improvements over V1:**
    - Relationship phrase extraction (e.g., "blood of accused found on body")
    - AI-decided field boosting (1.0-3.0 scale)
    - OR logic for multiple courts/judges
    - Dynamic date calculation (AI interprets "last 3 years", "recent", etc.)

    **Examples:**
    - "recent murder cases where blood of accused was found on dead body"
    - "Bombay or Delhi High Court cases about property disputes in the last 5 years"
    - "Aryan Khan drug case NCB bail 2021"
    - "Section 302 cases with circumstantial evidence"
    """
    from ..services.ai_query_builder_v2 import smart_search

    try:
        valid_indices = ["high_court", "supreme_court", "central_acts"]
        target_index = request.target_index.lower()
        if target_index not in valid_indices:
            return AISearchResponse(
                success=False,
                error=f"Invalid target_index. Must be one of: {valid_indices}",
            )

        # Execute two-stage pipeline search
        result = await smart_search(
            query=request.query,
            target_index=target_index,
            size=request.size,
        )

        if not result.get("success"):
            return AISearchResponse(
                success=False,
                error=result.get("error", "Search failed"),
                es_query=result.get("es_query"),
            )

        # Map results to response schema
        from ..schemas.chat import AISearchResult

        results = []
        for r in result.get("results", []):
            results.append(AISearchResult(
                id=str(r.get("id")) if r.get("id") else None,
                score=r.get("score"),
                title=r.get("title"),
                court_name=r.get("court"),
                judge=r.get("judge"),
                decision_date=r.get("date"),
                content_snippet=r.get("snippet"),
                frontend_url=r.get("url"),
                petitioner=r.get("petitioner"),
                respondent=r.get("respondent"),
                citation=r.get("citation"),
            ))

        # Extract analysis summary for explanation
        analysis = result.get("analysis", {})
        concepts = analysis.get("concepts", [])
        relationship_phrases = analysis.get("relationship_phrases", [])

        explanation_parts = []
        if concepts:
            concept_strs = [f"{c['term']} (boost: {c.get('boost', 1.0)})" for c in concepts[:5]]
            explanation_parts.append(f"Concepts: {', '.join(concept_strs)}")
        if relationship_phrases:
            explanation_parts.append(f"Relationship phrases: {', '.join(relationship_phrases[:3])}")
        if analysis.get("filters", {}).get("date_from"):
            explanation_parts.append(f"Date filter: from {analysis['filters']['date_from']}")

        explanation = "; ".join(explanation_parts) if explanation_parts else "Query executed successfully"

        return AISearchResponse(
            success=True,
            results=results,
            total_count=result.get("total_count", 0),
            returned_count=result.get("returned_count", 0),
            took_ms=result.get("took_ms", 0),
            query_explanation=explanation,
            es_query=result.get("es_query"),
            index_name=result.get("target_index"),
            target_index=target_index,
            is_fallback=False,
        )

    except Exception as e:
        logger.exception(f"AI Search V2 failed: {e}")
        return AISearchResponse(
            success=False,
            error=str(e),
        )


@router.post("/ai_search_v2/analysis")
async def ai_search_v2_analysis(
    request: AISearchRequest,
) -> Dict:
    """
    Get the full concept extraction analysis from the V2 pipeline without executing search.

    Useful for debugging and understanding how the AI interprets your query.
    Shows extracted concepts, synonyms, entities, relationship phrases, and filters.
    """
    from ..services.ai_query_builder_v2 import get_pipeline, INDEX_CONFIG

    try:
        valid_indices = ["high_court", "supreme_court", "central_acts"]
        target_index = request.target_index.lower()
        if target_index not in valid_indices:
            return {"error": f"Invalid target_index. Must be one of: {valid_indices}"}

        pipeline = get_pipeline()

        # Stage 1 only: Extract concepts
        analysis = await pipeline.extract_concepts(request.query)

        # Stage 2: Build query (but don't execute)
        es_query = pipeline.build_query(analysis, target_index, request.size)

        return {
            "success": True,
            "user_query": request.query,
            "target_index": target_index,
            "analysis": analysis,
            "es_query": es_query,
            "index_name": INDEX_CONFIG[target_index]["es_index"],
        }

    except Exception as e:
        logger.exception(f"AI Search V2 analysis failed: {e}")
        return {"success": False, "error": str(e)}


# ===== YouTube Summary Endpoint =====


@router.post("/api/yt_summary", response_model=YouTubeSummaryResponse)
async def summarize_youtube_video(request: YouTubeSummaryRequest):
    """
    Summarize a YouTube video using Google Gemini AI.

    Accepts a YouTube video URL and returns a 5-point summary of the video content.
    Requires GOOGLE_AI_API_KEY environment variable to be set.
    """
    if not GOOGLE_AI_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="GOOGLE_AI_API_KEY is not configured on the server.",
        )

    try:
        import google.generativeai as genai

        genai.configure(api_key=GOOGLE_AI_API_KEY)
        model = genai.GenerativeModel("gemini-1.5-flash")

        # Generate content with Gemini
        response = model.generate_content(
            [
                {
                    "role": "user",
                    "parts": [
                        {"text": "Summarize this YouTube video in 5 bullet points."},
                        {"file_data": {"file_uri": request.url}},
                    ],
                }
            ]
        )

        return YouTubeSummaryResponse(
            success=True,
            url=request.url,
            summary=response.text,
        )
    except ImportError:
        raise HTTPException(
            status_code=500,
            detail="Google Generative AI library is not installed. Run: pip install google-generativeai",
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to summarize video: {str(e)}",
        )


# ===== Speech-to-Text Endpoints =====


@router.post("/transcribe", response_model=TranscriptionResponse)
async def transcribe_audio(
    audio_file: UploadFile = File(..., description="Audio file to transcribe (mp3, wav, m4a, webm, etc.)"),
    language: Optional[str] = Form(None, description="Language code (e.g., 'en', 'hi', 'ta'). Auto-detect if not provided."),
) -> TranscriptionResponse:
    """
    Transcribe audio to text using Whisper.

    Returns ONLY the transcribed text - does NOT pass to AI assistant.
    Use this when you want to:
    - Get transcription only
    - Process the text yourself
    - Use a different AI model

    **Supported Languages (99+):**
    - English (en), Hindi (hi), Bengali (bn), Tamil (ta), Telugu (te)
    - Marathi (mr), Gujarati (gu), Kannada (kn), Malayalam (ml)
    - Punjabi (pa), Odia (or), Urdu (ur), and many more...

    **Supported Audio Formats:**
    - MP3, WAV, M4A, WEBM, MP4, MPEG, MPGA, OGA, OGG, FLAC
    """
    if not GROQ_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="GROQ_API_KEY is not configured on the server.",
        )

    if not audio_file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must include a filename.")

    audio_bytes = await audio_file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    try:
        from groq import Groq

        groq_client = Groq(api_key=GROQ_API_KEY)

        # Build transcription request
        transcription_params = {
            "file": (audio_file.filename, audio_bytes),
            "model": "whisper-large-v3",
            "temperature": 0,
            "response_format": "verbose_json",  # Get more details including language
        }

        # Add language hint if provided (helps with accuracy)
        if language:
            transcription_params["language"] = language

        transcription = groq_client.audio.transcriptions.create(**transcription_params)

    except ImportError:
        raise HTTPException(
            status_code=500,
            detail="Groq library is not installed. Run: pip install groq",
        )
    except Exception as exc:
        logger.exception("Whisper transcription failed")
        raise HTTPException(
            status_code=502,
            detail=f"Audio transcription failed: {exc}",
        ) from exc

    # Parse transcription response
    transcript_text = None
    detected_language = None
    duration = None

    if hasattr(transcription, "text"):
        transcript_text = transcription.text
    if hasattr(transcription, "language"):
        detected_language = transcription.language
    if hasattr(transcription, "duration"):
        duration = transcription.duration

    # Fallback parsing
    if transcript_text is None:
        if isinstance(transcription, dict):
            transcript_text = transcription.get("text", "")
            detected_language = transcription.get("language")
            duration = transcription.get("duration")
        else:
            try:
                transcript_dict = (
                    transcription.model_dump()
                    if hasattr(transcription, "model_dump")
                    else dict(transcription)
                )
                transcript_text = transcript_dict.get("text", "")
                detected_language = transcript_dict.get("language")
                duration = transcript_dict.get("duration")
            except Exception:
                pass

    if not transcript_text:
        logger.error(f"Failed to extract transcript from response: {transcription}")
        raise HTTPException(status_code=502, detail="Audio transcription did not return text.")

    transcript_text = transcript_text.strip()
    logger.info(f"Transcribed audio: lang={detected_language}, duration={duration}s, text='{transcript_text[:100]}...'")

    return TranscriptionResponse(
        success=True,
        text=transcript_text,
        language=detected_language,
        duration_seconds=duration,
        model="whisper-large-v3",
    )


@router.post("/speech", response_model=AIAssistantResponse)
async def speech_to_ai_assistant(
    audio_file: UploadFile = File(...),
    use_tools: Optional[bool] = Form(None),
    limit: int = Form(10),
    current_user: Optional[User] = Depends(get_current_user_optional),
    db: AsyncSession = Depends(get_db),
) -> AIAssistantResponse:
    """
    Speech-to-AI endpoint that transcribes audio files and processes them through the AI assistant.

    Provides the same functionality as /ai_assistant but accepts audio input instead of text.
    Requires GROQ_API_KEY environment variable to be set.
    """
    if not GROQ_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="GROQ_API_KEY is not configured on the server.",
        )

    if not audio_file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must include a filename.")

    audio_bytes = await audio_file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    try:
        from groq import Groq

        groq_client = Groq(api_key=GROQ_API_KEY)

        # Transcribe audio to text using Groq Whisper
        transcription = groq_client.audio.transcriptions.create(
            file=(audio_file.filename, audio_bytes),
            model="whisper-large-v3",
            temperature=0,
            response_format="json",
        )
    except ImportError:
        raise HTTPException(
            status_code=500,
            detail="Groq library is not installed. Run: pip install groq",
        )
    except Exception as exc:
        logger.exception("Groq Whisper transcription failed")
        raise HTTPException(
            status_code=502,
            detail=f"Audio transcription failed: {exc}",
        ) from exc

    # Parse transcription text
    transcript_text = None
    if hasattr(transcription, "text"):
        transcript_text = transcription.text
    elif isinstance(transcription, dict):
        transcript_text = transcription.get("text")
    else:
        try:
            transcript_dict = (
                transcription.model_dump()
                if hasattr(transcription, "model_dump")
                else dict(transcription)
            )
            transcript_text = transcript_dict.get("text")
        except Exception:
            pass

    if not transcript_text:
        logger.error(f"Failed to extract transcript from response: {transcription}")
        raise HTTPException(status_code=502, detail="Audio transcription did not return text.")

    transcript_text = transcript_text.strip()
    logger.info(f"Transcribed audio to text: '{transcript_text}'")

    if not transcript_text:
        raise HTTPException(status_code=400, detail="Transcription resulted in empty text.")

    # Create AIAssistantRequest and call the ai_assistant logic
    ai_request = AIAssistantRequest(
        message=transcript_text,
        use_tools=use_tools,
        limit=limit,
    )

    # Call the ai_assistant function with the transcribed text
    return await ai_assistant(ai_request, current_user=current_user, db=db)


# ===== AI Judgment Assistant Endpoint =====


@router.post("/ai_assistant/judgment/{judgment_id}", response_model=AIAssistantResponse)
async def ai_assistant_judgment(
    judgment_id: int,
    request: JudgmentAIAssistantRequest,
    current_user: Optional[User] = Depends(get_current_user_optional),
    db: AsyncSession = Depends(get_db),
) -> AIAssistantResponse:
    """
    AI assistant for judgment-specific Q&A.

    This endpoint automatically fetches the judgment content and provides it as context
    to the AI assistant, allowing users to ask questions about a specific judgment.

    Flow:
    1. Fetch judgment metadata and markdown content
    2. Create a new chat session for this judgment
    3. Inject judgment context into AI assistant
    4. Answer user's question with full judgment context
    5. Save response and return

    The AI will have access to the full judgment text and can answer detailed questions
    about the case, reasoning, legal principles, parties, etc.
    """
    # Get user_id from authenticated user, or fallback for testing
    if current_user:
        user_id = current_user.userid
    else:
        # Fallback for testing when no auth token provided
        result = await db.execute(select(User).limit(1))
        user = result.scalar_one_or_none()
        user_id = user.userid if user else 1

    # Fetch judgment metadata and markdown content
    try:
        # Query for the specific judgment
        query = select(
            IndianJudgements.judge,
            IndianJudgements.title,
            IndianJudgements.decision_date,
            IndianJudgements.cnr,
            IndianJudgements.date_of_registration,
            IndianJudgements.disposal_nature,
            IndianJudgements.bench,
            IndianJudgements.court,
            IndianJudgements.court_code,
            IndianJudgements.pdf_link,
            IndianJudgements.id,
        ).where(IndianJudgements.id == judgment_id)

        result = await db.execute(query)
        row = result.first()

        if not row:
            raise HTTPException(status_code=404, detail="Judgment not found")

        (
            judge,
            title,
            decision_date,
            cnr,
            date_of_registration,
            disposal_nature,
            bench,
            court,
            court_code,
            pdf_link,
            _id,
        ) = row

        # Extract year from decision_date if available
        year = decision_date.year if decision_date else None

        # Generate PDF URL
        pdf_url = get_pdf_url(
            {
                "pdf_link": pdf_link,
                "year": year,
                "court_code": court_code,
                "bench": bench,
            }
        )

        if not pdf_url:
            raise HTTPException(status_code=404, detail="PDF not available for this judgment")

        # Fetch markdown content (truncate to ~40k chars to avoid token limits)
        markdown_content = await pdf_url_to_markdown(pdf_url)
        if len(markdown_content) > 40000:
            markdown_content = markdown_content[:40000] + "\n\n[Content truncated due to length...]"

        # Format judgment metadata
        judgment_metadata = f"""JUDGMENT CONTEXT:
Case Title: {title}
Court: {court}
Judge: {judge}
Decision Date: {decision_date.strftime("%Y-%m-%d") if decision_date else "N/A"}
CNR: {cnr}
Disposal Nature: {disposal_nature}
Year: {year}
Bench: {bench}
Judgment ID: {_id}
PDF URL: {pdf_url}

FULL JUDGMENT TEXT:
{markdown_content}
"""

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Failed to fetch judgment {judgment_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch judgment content: {str(e)}",
        ) from e

    # Create a new session for this judgment Q&A
    session_title = f"Q&A: {title[:50]}" if title else f"Judgment {judgment_id} Q&A"
    session = ChatSession(
        user_id=user_id,
        title=session_title,
        status="active",
    )
    db.add(session)
    await db.commit()
    await db.refresh(session)

    # Save user message
    await save_message(db, session.id, "user", request.message)

    # Check if LLM Agent is configured
    if not LLM_AGENT_API_KEY:
        # Return placeholder response if LLM is not configured
        reply = (
            f"I have the full text of the judgment '{title}' available. "
            "However, the LLM Agent is not configured. Please set the LLM_AGENT_API_KEY "
            "environment variable to enable AI-powered responses."
        )
        await save_message(
            db,
            session.id,
            "assistant",
            reply,
            model_used="placeholder",
            metadata={"judgment_id": judgment_id},
        )
        await update_session_timestamp(db, session.id)

        return AIAssistantResponse(
            reply=reply,
            used_tools=False,
            tool_used=None,
            search_info={"agent": "judgment_qa", "judgment_id": judgment_id},
            session_id=session.id,
        )

    try:
        from openai import AsyncOpenAI

        # Create LLM client
        llm_client = AsyncOpenAI(
            api_key=LLM_AGENT_API_KEY,
            base_url=f"{LLM_AGENT_BASE_URL}/api/v1",
        )

        # Custom prompt for judgment Q&A
        judgment_prompt = f"""You are an expert Indian legal assistant helping a user understand a specific court judgment.

You have been provided with the FULL TEXT of a judgment below. Answer the user's question based ONLY on the judgment content provided.

CRITICAL FORMATTING RULES:
- Return your answer in well-formatted markdown
- Use proper markdown syntax: headers (#, ##), bullet points (-, *), bold (**text**), italics (*text*)
- Structure your answer clearly with sections and paragraphs
- Use markdown tables, lists, and formatting for better readability

CITATION RULES:
- When mentioning cases, laws, or references, use ONLY the names/titles
- DO NOT include URLs, links, or web addresses
- Simply mention the case name, act name, or section number in plain text

CONTENT RULES:
- Answer based ONLY on the judgment text provided - do not use external knowledge
- If the answer is not in the judgment, say so clearly
- Be precise and cite specific parts of the judgment when relevant

{judgment_metadata}

USER QUESTION: {request.message}

Provide a detailed, well-formatted markdown answer based on the judgment text above:"""

        # Call LLM
        response = await llm_client.chat.completions.create(
            model="llama-3.3-70b",
            messages=[{"role": "user", "content": judgment_prompt}],
            temperature=request.temperature or 0.3,
            max_tokens=request.max_tokens or 20000,
        )

        reply = response.choices[0].message.content

        # Save AI response
        model_used = "llama-3.3-70b-gradient"
        await save_message(
            db,
            session.id,
            "assistant",
            reply,
            model_used=model_used,
            metadata={
                "agent": "judgment_qa",
                "judgment_id": judgment_id,
                "tools_used": [],
                "max_tokens": request.max_tokens or 20000,
                "temperature": request.temperature or 0.3,
            },
        )
        await update_session_timestamp(db, session.id)

        return AIAssistantResponse(
            reply=reply,
            used_tools=False,
            tool_used=None,
            search_info={"agent": "judgment_qa", "judgment_id": judgment_id},
            session_id=session.id,
        )

    except ImportError:
        raise HTTPException(
            status_code=500,
            detail="OpenAI library is not installed. Run: pip install openai",
        )
    except Exception as e:
        logger.exception(f"Judgment Q&A failed: {e}")
        raise HTTPException(
            status_code=502,
            detail=f"AI assistant failed to respond: {str(e)}",
        ) from e
