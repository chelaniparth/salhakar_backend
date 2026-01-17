"""Search-related Pydantic schemas."""

from typing import List, Optional

from pydantic import BaseModel, Field


class ElasticsearchJudgmentSearchRequest(BaseModel):
    """Request model for Elasticsearch judgment search."""

    query: str = Field(
        ...,
        description="Search query text - can be natural language or specific terms",
    )
    court_name: Optional[str] = Field(
        None, description="Filter by court name (e.g., 'Bombay High Court')"
    )
    judge: Optional[str] = Field(None, description="Filter by judge name")
    year: Optional[int] = Field(None, ge=1900, le=2100, description="Filter by decision year")
    cnr: Optional[str] = Field(None, description="Filter by CNR (Case Number Record) number")
    limit: int = Field(10, ge=1, le=50, description="Maximum number of results to return")
    include_snippet: bool = Field(
        True, description="Whether to include text snippets from matching documents"
    )


class ElasticsearchJudgmentResult(BaseModel):
    """Single judgment result from Elasticsearch."""

    id: int
    title: Optional[str]
    court_name: Optional[str]
    bench: Optional[str]
    judge: Optional[str]
    decision_date: Optional[str]
    year: Optional[int]
    cnr: Optional[str]
    pdf_url: Optional[str]
    snippet: Optional[str] = Field(None, description="Relevant text snippet from the judgment")
    relevance_score: Optional[float] = Field(None, description="Elasticsearch relevance score")


class ElasticsearchJudgmentSearchResponse(BaseModel):
    """Response model for Elasticsearch judgment search."""

    success: bool
    query: str
    total_results: int
    returned_results: int
    results: List[ElasticsearchJudgmentResult]
    search_engine: str = "elasticsearch"
    error: Optional[str] = Field(None, description="Error message if search failed")


class ActSearchResult(BaseModel):
    """Single act search result."""

    id: int
    act_id: Optional[str]
    short_title: Optional[str]
    long_title: Optional[str]
    year: Optional[str]
    act_number: Optional[str]
    ministry: Optional[str]
    department: Optional[str]
    pdf_url: Optional[str]
    highlights: Optional[List[str]] = None
    relevance_score: Optional[float] = None


class ActSearchResponse(BaseModel):
    """Response model for act search."""

    success: bool
    query: str
    total_results: int
    returned_results: int
    results: List[ActSearchResult]
    error: Optional[str] = None


class JudgmentSummaryRequest(BaseModel):
    """Request model for AI-powered judgment summary."""

    format: str = Field(
        "markdown",
        description="Source format used for summarization. Currently only 'markdown' is supported.",
    )
    focus: Optional[str] = Field(
        None,
        description="Optional instruction to emphasize specific aspects in the summary (e.g., relief granted, key statutes).",
    )
    max_chars_per_chunk: int = Field(
        15000,
        ge=2000,
        le=60000,
        description="Maximum characters of raw judgment text to send per chunk. Longer documents are summarized chunk-by-chunk.",
    )


class JudgmentSummaryResponse(BaseModel):
    """Response model for AI-powered judgment summary."""

    success: bool
    judgement_id: int
    title: Optional[str]
    decision_date: Optional[str]
    summary: str
    chunk_count: int
    model: str
    source_format: str


class LawMappingSummaryRequest(BaseModel):
    """Request model for AI-powered law mapping summary."""

    focus: Optional[str] = Field(
        None,
        description="Optional instruction to emphasize specific aspects in the summary (e.g., key differences, practical implications).",
    )
    max_chars_per_chunk: int = Field(
        15000,
        ge=2000,
        le=60000,
        description="Maximum characters of raw text to send per chunk. Longer documents are summarized chunk-by-chunk.",
    )


class LawMappingSummaryResponse(BaseModel):
    """Response model for AI-powered law mapping summary."""

    success: bool
    mapping_id: int
    mapping_type: str
    source_section: Optional[str]
    target_section: Optional[str]
    subject: Optional[str]
    summary: str
    model: str
