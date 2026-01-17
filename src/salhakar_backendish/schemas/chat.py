"""Chat and AI assistant related Pydantic schemas."""

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class AIAssistantRequest(BaseModel):
    """Request model for AI assistant."""

    message: str = Field(..., min_length=1, description="User message to send to the AI assistant.")
    use_tools: Optional[bool] = Field(
        None, description="Force tool usage (True) or direct chat (False). If None, auto-decide."
    )
    limit: int = Field(10, ge=1, le=50, description="Max results for tool searches.")
    session_id: Optional[str] = Field(
        None, description="Session ID for conversation memory. If not provided, memory is not used."
    )
    max_tokens: Optional[int] = Field(
        None, ge=100, le=20000, description="Maximum tokens in AI response. Default: 20000"
    )
    temperature: Optional[float] = Field(
        None,
        ge=0.0,
        le=2.0,
        description="AI temperature (creativity). 0.0 = deterministic, 2.0 = creative. Default: 0.3",
    )
    model: Optional[str] = Field(None, description="AI model to use. Default: llama-3.3-70b")


class AIAssistantResponse(BaseModel):
    """Response model for AI assistant."""

    reply: str = Field(..., description="AI assistant response text.")
    used_tools: bool = Field(
        ..., description="Internally whether tools were used. Always false for callers."
    )
    tool_used: Optional[str] = Field(None, description="Name of the tool that was used (if any).")
    search_info: Optional[Dict] = Field(None, description="Search metadata if tools were used.")
    session_id: Optional[int] = Field(None, description="Chat session ID for conversation history.")


class JudgmentSummaryRequest(BaseModel):
    """Request model for judgment summarization."""

    format: str = Field(
        "markdown",
        description="Source format used for summarization. Currently only 'markdown' is supported.",
    )
    focus: Optional[str] = Field(
        None,
        description="Optional instruction to emphasize specific aspects in the summary.",
    )
    max_chars_per_chunk: int = Field(
        15000,
        ge=2000,
        le=60000,
        description="Maximum characters of raw judgment text per chunk.",
    )


class JudgmentSummaryResponse(BaseModel):
    """Response model for judgment summarization."""

    success: bool
    judgement_id: int
    title: Optional[str]
    decision_date: Optional[str]
    summary: str
    chunk_count: int
    model: str
    source_format: str


class LawMappingSummaryRequest(BaseModel):
    """Request model for law mapping summarization."""

    focus: Optional[str] = Field(
        None,
        description="Optional instruction to emphasize specific aspects in the summary.",
    )
    max_chars_per_chunk: int = Field(
        15000,
        ge=2000,
        le=60000,
        description="Maximum characters of raw text per chunk.",
    )


class LawMappingSummaryResponse(BaseModel):
    """Response model for law mapping summarization."""

    success: bool
    mapping_id: int
    mapping_type: str
    source_section: Optional[str]
    target_section: Optional[str]
    subject: Optional[str]
    summary: str
    model: str


class ChatSessionResponse(BaseModel):
    """Response model for chat session."""

    id: int
    title: Optional[str]
    created_at: str
    last_message_at: Optional[str]
    status: str


class ChatMessageResponse(BaseModel):
    """Response model for chat message."""

    id: int
    role: str
    content: str
    created_at: str
    model_used: Optional[str]


class YouTubeSummaryRequest(BaseModel):
    """Request model for YouTube video summarization."""

    url: str = Field(..., description="YouTube video URL to summarize.")


class YouTubeSummaryResponse(BaseModel):
    """Response model for YouTube video summarization."""

    success: bool
    url: str
    summary: str


class TranscriptionResponse(BaseModel):
    """Response model for speech-to-text transcription."""

    success: bool = Field(..., description="Whether transcription succeeded.")
    text: str = Field(..., description="Transcribed text from audio.")
    language: Optional[str] = Field(None, description="Detected language code (e.g., 'en', 'hi').")
    duration_seconds: Optional[float] = Field(None, description="Audio duration in seconds.")
    model: str = Field(default="whisper-large-v3", description="Model used for transcription.")


class JudgmentAIAssistantRequest(BaseModel):
    """Request model for judgment-specific AI assistant."""

    message: str = Field(..., min_length=1, description="User question about the judgment.")
    max_tokens: Optional[int] = Field(
        20000, ge=100, le=20000, description="Maximum tokens in AI response."
    )
    temperature: Optional[float] = Field(
        0.3, ge=0.0, le=2.0, description="AI temperature (creativity)."
    )


# ===== AI Search (AI Query Builder) =====


class AISearchRequest(BaseModel):
    """Request model for AI-powered Elasticsearch search."""

    query: str = Field(..., min_length=1, description="Natural language search query.")
    target_index: str = Field(
        "high_court",
        description="Target index: 'high_court', 'supreme_court', or 'central_acts'.",
    )
    size: int = Field(20, ge=1, le=50, description="Max results to return.")


class AISearchResult(BaseModel):
    """Individual search result."""

    id: Optional[str] = None
    score: Optional[float] = None
    title: Optional[str] = None
    court_name: Optional[str] = None
    judge: Optional[str] = None
    decision_date: Optional[str] = None
    cnr: Optional[str] = None
    content_snippet: Optional[str] = None
    highlights: Optional[Dict] = None
    frontend_url: Optional[str] = None
    petitioner: Optional[str] = None
    respondent: Optional[str] = None
    citation: Optional[str] = None


class AISearchResponse(BaseModel):
    """Response model for AI-powered search."""

    success: bool = Field(..., description="Whether the search was successful.")
    results: List[AISearchResult] = Field(default_factory=list, description="Search results.")
    total_count: int = Field(0, description="Total matching documents.")
    returned_count: int = Field(0, description="Number of results returned.")
    took_ms: int = Field(0, description="Search execution time in milliseconds.")
    query_explanation: Optional[str] = Field(None, description="AI's explanation of the generated query.")
    es_query: Optional[Dict] = Field(None, description="The generated Elasticsearch query (for debugging).")
    index_name: Optional[str] = Field(None, description="Elasticsearch index searched.")
    target_index: Optional[str] = Field(None, description="Target index name.")
    is_fallback: bool = Field(False, description="Whether fallback query was used.")
    error: Optional[str] = Field(None, description="Error message if search failed.")
