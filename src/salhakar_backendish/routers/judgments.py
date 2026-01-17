"""Judgments routes - High Court and Supreme Court judgments with Elasticsearch search."""

import logging
from datetime import datetime, date
from typing import Optional, List, Dict, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Body
from fastapi.responses import HTMLResponse, Response
from sqlalchemy import select, func, or_, and_, update
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.database import get_db
from ..core.security import get_current_user_optional
from ..models import (
    IndianJudgements,
    SuperiorCourtJudgements,
    CourtMapping,
    User,
)
from ..services.pdf import (
    get_pdf_url,
    get_pdf_supreme_court_url,
    pdf_url_to_html,
    pdf_url_to_markdown,
)
from ..services.url_service import (
    generate_supreme_court_markdown_url,
    check_url_exists,
)
from ..services.search_utils import (
    get_elasticsearch_client,
    get_judgments_elasticsearch_client,
    build_improved_elasticsearch_query,
    extract_important_words,
    JUDGMENTS_INDEX_NAME,
    SUPREME_COURT_INDEX_NAME,
)
from ..services.llm import (
    get_llm_agent_client,
    chunk_text,
    JUDGMENT_SUMMARY_PROMPT,
)
from ..schemas.search import JudgmentSummaryRequest, JudgmentSummaryResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["Judgments"])


def parse_title(title: str) -> Dict[str, Optional[str]]:
    """Parse title into party_names and case_info."""
    if title and " of " in title:
        party_names = title.split(" of ", 1)[1]
        case_info = title.split(" of ", 1)[0]
    else:
        party_names = title
        case_info = None
    return {"party_names": party_names, "case_info": case_info}


@router.get("/judgements")
async def get_judgements(
    db: AsyncSession = Depends(get_db),
    limit: int = Query(10, ge=1, le=100),
    offset: int = Query(0, ge=0, description="Offset for pagination (use with Elasticsearch/search queries)"),
    cursor_decision_date: Optional[str] = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$", description="Cursor for pagination (YYYY-MM-DD)"),
    cursor_id: Optional[int] = Query(None, description="Cursor ID for pagination"),
    court_name: Optional[str] = Query(None, description="Filter by court name (uses Elasticsearch)"),
    year: Optional[int] = Query(None, description="Filter by year"),
    judge: Optional[str] = Query(None, description="Filter by judge name (uses Elasticsearch)"),
    disposal_nature: Optional[str] = Query(None, description="Filter by disposal nature"),
    cnr: Optional[str] = Query(None, description="Filter by CNR number"),
    title: Optional[str] = Query(None, description="Filter by title (uses Elasticsearch)"),
    decision_date: Optional[str] = Query(None, description="Filter from this date onwards"),
    decision_date_from: Optional[str] = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$", description="Start date for range filter (YYYY-MM-DD)"),
    decision_date_to: Optional[str] = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$", description="End date for range filter (YYYY-MM-DD)"),
    include_total_count: bool = Query(False, description="Include total count in response (may slow down response)"),
    search: Optional[str] = Query(None, description="Full-text search in PDF content (uses Elasticsearch)"),
    highlight: bool = Query(False, description="Include search highlights"),
):
    """
    Get judgements with optional filtering and full-text search.

    **Smart filtering with Elasticsearch:**
    - **Any filter provided** (judge, title, court_name, search, etc.) uses Elasticsearch
    - **No filters provided** uses fast PostgreSQL queries with cursor-based pagination
    - All filters support fuzzy matching and relevance ranking

    **Pagination:**
    - **With Elasticsearch filters**: Use `offset` parameter
    - **Without filters (PostgreSQL)**: Use `cursor_decision_date` and `cursor_id` for efficient cursor-based pagination

    **Examples:**
    - `?court_name=Bombay` - Fuzzy search Bombay High Court judgments
    - `?judge=kathawalla` - Find judgments by Justice Kathawalla (fuzzy)
    - `?title=contract` - Find judgments with "contract" in title
    - `?search=breach&court_name=Bombay` - Full-text + court filter
    - `?limit=10` - No filters, fast PostgreSQL query with cursor pagination
    """
    try:
        # Parse cursor_decision_date if provided
        parsed_cursor_date = None
        if cursor_decision_date:
            parsed_cursor_date = datetime.strptime(cursor_decision_date, "%Y-%m-%d").date()

        # Track Elasticsearch results
        elasticsearch_judgment_ids = None
        search_metadata = None

        # Check if any filters should trigger Elasticsearch
        has_elasticsearch_filters = any([search, court_name, judge, title, cnr, year])

        if has_elasticsearch_filters:
            try:
                es = get_judgments_elasticsearch_client()

                if es.ping():
                    # Build Elasticsearch query
                    if search:
                        # Free text search - fetch extra for deduplication
                        fetch_size = min(offset + (limit * 10), 1000)
                        es_query = build_improved_elasticsearch_query(
                            search,
                            fields=["title^3", "pdf_text", "court_name", "judge", "cnr"],
                            size=fetch_size,
                            offset=0
                        )
                    else:
                        # Build bool query for individual filters
                        fetch_size = min(offset + (limit * 10), 1000)
                        es_query = {
                            "query": {"bool": {"must": [], "filter": []}},
                            "from": 0,
                            "size": fetch_size
                        }

                        # Add field matches
                        must_clauses = []
                        if title:
                            must_clauses.append({"match": {"title": {"query": title, "operator": "and"}}})
                        if judge:
                            must_clauses.append({"match": {"judge": {"query": judge, "operator": "and"}}})

                        if must_clauses:
                            es_query["query"]["bool"]["must"] = must_clauses

                    # Only fetch IDs from ES
                    es_query["_source"] = ["id"]

                    # Add filter clauses
                    filter_clauses = []
                    if court_name:
                        filter_clauses.append({"match_phrase": {"court_name": court_name}})
                    if cnr and not search:
                        filter_clauses.append({"term": {"cnr": cnr}})
                    if year:
                        filter_clauses.append({
                            "range": {
                                "decision_date": {
                                    "gte": f"{year}-01-01",
                                    "lte": f"{year}-12-31"
                                }
                            }
                        })

                    # Wrap query with filters
                    if filter_clauses:
                        original_query = es_query["query"]
                        es_query["query"] = {
                            "bool": {
                                "must": [original_query],
                                "filter": filter_clauses
                            }
                        }

                    # Add highlighting if requested
                    if highlight:
                        highlight_query = None
                        highlight_fields = []

                        if search:
                            important_words, _, _ = extract_important_words(search)
                            highlight_query = " ".join(important_words) if important_words else search
                            highlight_fields = ["pdf_text", "title"]
                        else:
                            highlight_terms = []
                            if title:
                                highlight_terms.append(title)
                                highlight_fields.append("title")
                            if judge:
                                highlight_terms.append(judge)
                                highlight_fields.append("judge")
                            if court_name:
                                highlight_terms.append(court_name)
                                highlight_fields.append("court_name")

                            if highlight_terms:
                                combined_query = " ".join(highlight_terms)
                                important_words, _, _ = extract_important_words(combined_query)
                                highlight_query = " ".join(important_words) if important_words else combined_query
                                if "pdf_text" not in highlight_fields:
                                    highlight_fields.append("pdf_text")
                                if "title" not in highlight_fields:
                                    highlight_fields.append("title")

                        if highlight_query:
                            es_query["highlight"] = {
                                "max_analyzed_offset": 1000000,
                                "fields": {
                                    "pdf_text": {
                                        "fragment_size": 200,
                                        "number_of_fragments": 3,
                                        "pre_tags": ["<mark>"],
                                        "post_tags": ["</mark>"],
                                        "max_analyzed_offset": 1000000
                                    },
                                    "title": {
                                        "pre_tags": ["<mark>"],
                                        "post_tags": ["</mark>"]
                                    }
                                },
                                "highlight_query": {
                                    "multi_match": {
                                        "query": highlight_query,
                                        "fields": highlight_fields if highlight_fields else ["pdf_text", "title"],
                                        "type": "best_fields"
                                    }
                                }
                            }

                    # Execute Elasticsearch search
                    es_results = es.search(index=JUDGMENTS_INDEX_NAME, body=es_query)

                    # Extract and deduplicate IDs
                    elasticsearch_judgment_ids = list(dict.fromkeys(
                        [int(hit['_source']['id']) for hit in es_results['hits']['hits']]
                    ))

                    # Store highlights and scores
                    highlights_dict = {}
                    scores_dict = {}
                    for hit in es_results['hits']['hits']:
                        hit_id = int(hit['_source']['id'])
                        scores_dict[hit_id] = hit['_score']
                        if 'highlight' in hit:
                            highlights_dict[hit_id] = hit['highlight']

                    total_es = es_results['hits']['total']
                    search_metadata = {
                        "total_es_results": total_es['value'] if isinstance(total_es, dict) else total_es,
                        "took_ms": es_results['took'],
                        "highlights": highlights_dict,
                        "scores": scores_dict
                    }

                    # If no ES results, return empty
                    if not elasticsearch_judgment_ids:
                        return {
                            "data": [],
                            "next_cursor": None,
                            "pagination_info": {
                                "current_page_size": 0,
                                "has_more": False,
                                "total_count": 0
                            },
                            "search_info": {
                                "query": search,
                                "total_matches": 0,
                                "search_engine": "elasticsearch"
                            }
                        }

            except Exception as e:
                print(f"⚠️ Elasticsearch search failed: {e}")
                # Fall back to PostgreSQL - use title filter if search was provided
                if title is None and search:
                    title = search

        # Build PostgreSQL query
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
        )

        # Track ordering direction
        use_ascending_order = False

        filters = []

        # If ES returned IDs, filter by them
        if elasticsearch_judgment_ids:
            filters.append(IndianJudgements.id.in_(elasticsearch_judgment_ids))

        # Apply PostgreSQL filters only if NOT using Elasticsearch
        if not elasticsearch_judgment_ids:
            if court_name:
                # Look up court code from mapping
                court_result = await db.execute(
                    select(CourtMapping.court_code).where(CourtMapping.court_name == court_name)
                )
                court_code = court_result.scalar()
                if court_code:
                    filters.append(IndianJudgements.court_code == court_code)

            if judge:
                filters.append(IndianJudgements.judge.ilike(f"%{judge}%"))

            if disposal_nature:
                filters.append(IndianJudgements.disposal_nature.ilike(f"%{disposal_nature}%"))

            if cnr:
                filters.append(IndianJudgements.cnr == cnr)

            if title:
                filters.append(IndianJudgements.title.ilike(f"%{title}%"))

        # Date filters ALWAYS apply (even with ES) - PostgreSQL handles dates better
        if decision_date:
            try:
                parsed_date = None
                for fmt in ["%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y", "%d/%m/%Y"]:
                    try:
                        parsed_date = datetime.strptime(decision_date, fmt).date()
                        break
                    except ValueError:
                        continue

                if parsed_date:
                    filters.append(IndianJudgements.decision_date >= parsed_date)
                    use_ascending_order = True
                else:
                    raise HTTPException(status_code=400, detail=f"Invalid date format: {decision_date}")
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Date parsing error: {str(e)}")

        if decision_date_from:
            try:
                from_date = datetime.strptime(decision_date_from, "%Y-%m-%d").date()
                filters.append(IndianJudgements.decision_date >= from_date)
                use_ascending_order = True
            except ValueError:
                raise HTTPException(status_code=400, detail=f"Invalid decision_date_from format: {decision_date_from}")

        if decision_date_to:
            try:
                to_date = datetime.strptime(decision_date_to, "%Y-%m-%d").date()
                filters.append(IndianJudgements.decision_date <= to_date)
            except ValueError:
                raise HTTPException(status_code=400, detail=f"Invalid decision_date_to format: {decision_date_to}")

        # Apply filters
        if filters:
            query = query.where(and_(*filters))

        # Ordering and pagination logic
        if elasticsearch_judgment_ids:
            # For ES queries, fetch all matched IDs (up to 100) to re-sort by relevance
            fetch_limit = min(len(elasticsearch_judgment_ids), 100)
            query = query.limit(fetch_limit)
        else:
            # Apply ordering for PostgreSQL queries
            if use_ascending_order:
                query = query.order_by(IndianJudgements.decision_date.asc(), IndianJudgements.id.asc())
            else:
                query = query.order_by(IndianJudgements.decision_date.desc(), IndianJudgements.id.desc())

            # Apply cursor-based pagination for PostgreSQL queries
            if parsed_cursor_date and cursor_id:
                if use_ascending_order:
                    query = query.where(
                        or_(
                            IndianJudgements.decision_date > parsed_cursor_date,
                            and_(
                                IndianJudgements.decision_date == parsed_cursor_date,
                                IndianJudgements.id > cursor_id
                            )
                        )
                    )
                else:
                    query = query.where(
                        or_(
                            IndianJudgements.decision_date < parsed_cursor_date,
                            and_(
                                IndianJudgements.decision_date == parsed_cursor_date,
                                IndianJudgements.id < cursor_id
                            )
                        )
                    )

            # Fetch exactly what's needed - let database handle pagination
            query = query.limit(limit)

        # Get total count (optional)
        total_count = None
        if include_total_count:
            if elasticsearch_judgment_ids and search_metadata:
                total_count = search_metadata["total_es_results"]
            else:
                count_query = select(func.count()).select_from(IndianJudgements)
                if filters:
                    count_query = count_query.where(and_(*filters))
                count_result = await db.execute(count_query)
                total_count = count_result.scalar()

        # Execute query
        result = await db.execute(query)
        rows = result.all()

        # Re-sort by ES relevance score if using Elasticsearch
        if elasticsearch_judgment_ids and search_metadata:
            rows_with_scores = []
            for row in rows:
                row_id = row[10]  # id is at index 10
                score = search_metadata["scores"].get(row_id, 0)
                rows_with_scores.append((row, score))

            # Sort by score descending
            rows_with_scores.sort(key=lambda x: x[1], reverse=True)
            rows = [r[0] for r in rows_with_scores]

        # Apply pagination
        if elasticsearch_judgment_ids:
            # Offset-based for ES queries
            rows = rows[offset:offset + limit]
        else:
            # For PostgreSQL queries, database already applied limit - no slicing needed
            # rows already contains exactly 'limit' rows
            pass

        # Handle empty results
        if not rows:
            pagination_info = {"current_page_size": 0, "has_more": False}
            if total_count is not None:
                pagination_info["total_count"] = total_count

            response = {"data": [], "next_cursor": None, "pagination_info": pagination_info}

            if elasticsearch_judgment_ids and search_metadata:
                response["search_info"] = {
                    "query": search,
                    "total_matches": search_metadata["total_es_results"],
                    "search_engine": "elasticsearch",
                    "took_ms": search_metadata["took_ms"]
                }
            return response

        # Build response data
        data = []
        for row in rows:
            (row_judge, row_title, row_decision_date, row_cnr, row_date_of_registration,
             row_disposal_nature, row_bench, row_court, row_court_code, row_pdf_link, row_id) = row

            # Extract year from decision_date
            row_year = row_decision_date.year if row_decision_date else None

            # Build PDF URL
            pdf_url = get_pdf_url({
                "pdf_link": row_pdf_link,
                "year": row_year,
                "court_code": row_court_code,
                "bench": row_bench
            })

            # Parse title
            title_parts = parse_title(row_title)

            result_item = {
                "id": row_id,
                "judge": row_judge,
                "title": title_parts["party_names"],
                "decision_date": row_decision_date.strftime("%Y-%m-%d") if row_decision_date else None,
                "pdf_link": pdf_url,
                "cnr": row_cnr,
                "date_of_registration": row_date_of_registration,
                "disposal_nature": row_disposal_nature,
                "court_name": row_court,
                "year": row_year,
                "bench": row_bench,
                "case_info": title_parts["case_info"]
            }

            # Add ES metadata if available
            if elasticsearch_judgment_ids and search_metadata:
                if row_id in search_metadata["scores"]:
                    result_item["relevance_score"] = search_metadata["scores"][row_id]
                if highlight and row_id in search_metadata.get("highlights", {}):
                    result_item["highlights"] = search_metadata["highlights"][row_id]

            data.append(result_item)

        # Build pagination info
        next_cursor = None
        next_offset = None

        if elasticsearch_judgment_ids:
            # Offset-based pagination for ES queries
            next_offset = offset + len(data)
            has_more = len(data) >= limit
            if total_count is not None:
                has_more = has_more and (next_offset < total_count)
            if len(data) < limit:
                has_more = False
        else:
            # Cursor-based pagination for PostgreSQL queries
            if rows:
                last_row = rows[-1]
                last_decision_date = last_row[2]  # decision_date at index 2
                last_id = last_row[10]  # id at index 10
                if last_decision_date:
                    next_cursor = {
                        "decision_date": last_decision_date.strftime("%Y-%m-%d"),
                        "id": last_id
                    }
            has_more = next_cursor is not None and len(data) >= limit

        pagination_info = {
            "current_page_size": len(data),
            "has_more": has_more,
            "offset": offset
        }
        if next_offset is not None:
            pagination_info["next_offset"] = next_offset
        if total_count is not None:
            pagination_info["total_count"] = total_count

        response = {"data": data, "next_cursor": next_cursor, "pagination_info": pagination_info}

        # Add search info if ES was used
        if elasticsearch_judgment_ids and search_metadata:
            response["search_info"] = {
                "query": search,
                "total_matches": search_metadata["total_es_results"],
                "search_engine": "elasticsearch",
                "took_ms": search_metadata["took_ms"]
            }

        return response

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/judgements/{judgement_id}")
async def get_judgement_by_id(
    judgement_id: int,
    format: str = Query("json", description="Output format: json, html, or markdown"),
    db: AsyncSession = Depends(get_db),
):
    """Get a specific High Court judgment by ID."""
    result = await db.execute(
        select(IndianJudgements).where(IndianJudgements.id == judgement_id)
    )
    judgement = result.scalar_one_or_none()

    if not judgement:
        raise HTTPException(status_code=404, detail="Judgment not found")

    # Build PDF URL
    pdf_url = None
    if judgement.pdf_link:
        pdf_url = get_pdf_url({
            "pdf_link": judgement.pdf_link,
            "court_code": judgement.court_code,
            "year": judgement.decision_date.year if judgement.decision_date else None,
            "bench": judgement.bench,
        })

    # Return based on format
    if format == "html" and pdf_url:
        try:
            html_content = await pdf_url_to_html(pdf_url)
            return HTMLResponse(content=html_content)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to convert PDF: {str(e)}")

    elif format == "markdown" and pdf_url:
        try:
            markdown_content = await pdf_url_to_markdown(pdf_url)
            return Response(content=markdown_content, media_type="text/markdown")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to convert PDF: {str(e)}")

    # Parse title
    title_parts = parse_title(judgement.title)

    # Default JSON response
    return {
        "id": judgement.id,
        "title": title_parts["party_names"],
        "case_info": title_parts["case_info"],
        "court_code": judgement.court_code,
        "court": judgement.court,
        "judge": judgement.judge,
        "bench": judgement.bench,
        "description": judgement.description,
        "decision_date": judgement.decision_date.isoformat() if judgement.decision_date else None,
        "date_of_registration": judgement.date_of_registration,
        "cnr": judgement.cnr,
        "disposal_nature": judgement.disposal_nature,
        "pdf_url": pdf_url,
        "ai_summary": judgement.ai_summary,
    }


@router.post(
    "/judgements/{judgement_id}/summary",
    response_model=JudgmentSummaryResponse,
    responses={
        404: {"description": "Judgement or its PDF not found"},
        502: {"description": "Failed to extract judgment text or summarize via LLM Agent"},
    },
)
async def summarize_judgement(
    judgement_id: int,
    payload: Optional[JudgmentSummaryRequest] = Body(None),
    db: AsyncSession = Depends(get_db),
):
    """
    Generate a concise AI-powered summary for a specific High Court judgment.

    The endpoint fetches the judgment PDF, converts it to Markdown, optionally chunks the
    text, and asks the LLM agent to produce a final Markdown summary tailored for legal use.
    """
    llm_agent_client = get_llm_agent_client()
    if llm_agent_client is None:
        raise HTTPException(
            status_code=500,
            detail="LLM Agent client is not available: ensure LLM_AGENT_API_KEY is configured.",
        )

    request_data = payload or JudgmentSummaryRequest()
    source_format = (request_data.format or "markdown").lower().strip()
    if source_format != "markdown":
        raise HTTPException(
            status_code=400,
            detail="Only 'markdown' format is currently supported for summarization.",
        )

    chunk_limit = max(2000, min(request_data.max_chars_per_chunk, 60000))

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
        IndianJudgements.ai_summary,
    ).where(IndianJudgements.id == judgement_id)

    result = await db.execute(query)
    row = result.first()
    if not row:
        raise HTTPException(status_code=404, detail="Judgement not found")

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
        ai_summary,
    ) = row

    # Check if we have a cached summary
    if ai_summary and isinstance(ai_summary, dict) and 'summary' in ai_summary:
        # Return cached summary
        party_names = title.split(" of ", 1)[1] if title and " of " in title else title
        return JudgmentSummaryResponse(
            success=True,
            judgement_id=judgement_id,
            title=party_names,
            decision_date=decision_date.strftime("%Y-%m-%d") if decision_date else None,
            summary=ai_summary['summary'],
            chunk_count=ai_summary.get('chunk_count', 1),
            model=f"{ai_summary.get('model', 'unknown')} (cached)",
            source_format=ai_summary.get('format', 'markdown'),
        )

    year = decision_date.year if decision_date else None

    pdf_url = get_pdf_url(
        {
            "pdf_link": pdf_link,
            "year": year,
            "court_code": court_code,
            "bench": bench,
        }
    )

    if not pdf_url:
        raise HTTPException(
            status_code=404, detail="PDF not available for this judgement"
        )

    try:
        markdown_content = await pdf_url_to_markdown(pdf_url)
    except Exception as exc:
        logger.exception(
            "Failed to convert PDF to Markdown for judgement %s", judgement_id
        )
        raise HTTPException(
            status_code=502,
            detail=f"Failed to retrieve judgement text: {exc}",
        ) from exc

    judgement_text = (markdown_content or "").strip()
    if not judgement_text:
        raise HTTPException(
            status_code=502,
            detail="Judgement text extraction returned no content.",
        )

    text_chunks = chunk_text(judgement_text, chunk_limit)
    focus_instruction = ""
    if request_data.focus:
        focus_instruction = f"\nFocus specifically on: {request_data.focus.strip()}."

    def _build_chunk_prompt(chunk: str, idx: int, total: int) -> str:
        return (
            f"{JUDGMENT_SUMMARY_PROMPT}{focus_instruction}\n\n"
            f"Segment {idx} of {total} from the judgment below. "
            "Provide 3-5 concise bullet points capturing key facts, legal issues, arguments, cited provisions, and outcomes mentioned in this segment. "
            "Do not repeat bullet points across segments and avoid speculation.\n\n"
            f"Judgment segment:\n```markdown\n{chunk}\n```"
        )

    try:
        if len(text_chunks) == 1:
            response = llm_agent_client.chat.completions.create(
                model="gpt-oss-120b",
                messages=[
                    {
                        "role": "user",
                        "content": f"{JUDGMENT_SUMMARY_PROMPT}{focus_instruction}\n\n"
                        "Summarize the following judgment in 5-7 concise Markdown bullet points.\n\n"
                        f"Judgment text:\n```markdown\n{text_chunks[0]}\n```"
                    }
                ],
                temperature=0.2,
            )
            final_summary = response.choices[0].message.content.strip()
            if not final_summary:
                raise ValueError("LLM Agent returned an empty summary.")
            partial_summaries: List[str] = [final_summary]
        else:
            partial_summaries = []
            total_segments = len(text_chunks)
            for idx, chunk in enumerate(text_chunks, start=1):
                response = llm_agent_client.chat.completions.create(
                    model="gpt-oss-120b",
                    messages=[
                        {
                            "role": "user",
                            "content": _build_chunk_prompt(chunk, idx, total_segments)
                        }
                    ],
                    temperature=0.2,
                )
                chunk_summary = response.choices[0].message.content.strip()
                if not chunk_summary:
                    raise ValueError(
                        f"LLM Agent returned an empty summary for segment {idx}."
                    )
                partial_summaries.append(chunk_summary)

            combined_prompt = (
                f"{JUDGMENT_SUMMARY_PROMPT}{focus_instruction}\n\n"
                "Combine the following segment summaries into a single cohesive overall summary of the entire judgment. "
                "Remove duplicate points, ensure chronological flow, and keep the final answer within 6-8 bullet points.\n\n"
                "Segment summaries:\n"
                + "\n\n".join(
                    f"Segment {idx + 1}:\n{summary}"
                    for idx, summary in enumerate(partial_summaries)
                )
            )
            combine_response = llm_agent_client.chat.completions.create(
                model="gpt-oss-120b",
                messages=[{"role": "user", "content": combined_prompt}],
                temperature=0.2,
            )
            final_summary = combine_response.choices[0].message.content.strip()
            if not final_summary:
                raise ValueError("LLM Agent returned an empty combined summary.")

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("LLM Agent summarization failed for judgement %s", judgement_id)
        raise HTTPException(
            status_code=502,
            detail=f"LLM Agent summarization failed: {exc}",
        ) from exc

    party_names = title.split(" of ", 1)[1] if title and " of " in title else title
    model_name = "gpt-oss-120b"

    # Prepare summary data for caching
    summary_data = {
        "summary": final_summary.strip(),
        "model": model_name,
        "focus": request_data.focus,
        "format": source_format,
        "generated_at": datetime.utcnow().isoformat(),
        "chunk_count": len(text_chunks)
    }

    # Store the summary in the database for future caching
    try:
        await db.execute(
            update(IndianJudgements)
            .where(IndianJudgements.id == judgement_id)
            .values(ai_summary=summary_data)
        )
        await db.commit()
    except Exception as e:
        # Log the error but don't fail the request - user still gets the summary
        logger.warning(f"Failed to cache summary for judgement {judgement_id}: {e}")

    return JudgmentSummaryResponse(
        success=True,
        judgement_id=judgement_id,
        title=party_names,
        decision_date=decision_date.strftime("%Y-%m-%d") if decision_date else None,
        summary=final_summary.strip(),
        chunk_count=len(text_chunks),
        model=model_name,
        source_format=source_format,
    )


@router.get("/supreme-court-judgements")
async def get_supreme_court_judgements(
    db: AsyncSession = Depends(get_db),
    limit: int = Query(10, ge=1, le=100),
    offset: int = Query(0, ge=0),
    cursor_decision_date: Optional[str] = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    cursor_id: Optional[int] = Query(None),
    judge: Optional[str] = None,
    petitioner: Optional[str] = None,
    respondent: Optional[str] = None,
    year: Optional[int] = None,
    title: Optional[str] = None,
    cnr: Optional[str] = None,
    decision_date_from: Optional[str] = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    decision_date_to: Optional[str] = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    include_total_count: bool = Query(False),
):
    """Get Supreme Court judgments with optional filters and cursor-based pagination."""
    try:
        # Parse cursor
        parsed_cursor_date = None
        if cursor_decision_date:
            parsed_cursor_date = datetime.strptime(cursor_decision_date, "%Y-%m-%d").date()

        query = select(SuperiorCourtJudgements)

        filters = []

        # Apply filters
        if judge:
            filters.append(SuperiorCourtJudgements.judge.ilike(f"%{judge}%"))
        if petitioner:
            filters.append(SuperiorCourtJudgements.petitioner.ilike(f"%{petitioner}%"))
        if respondent:
            filters.append(SuperiorCourtJudgements.respondent.ilike(f"%{respondent}%"))
        if year:
            filters.append(SuperiorCourtJudgements.year == year)
        if title:
            filters.append(SuperiorCourtJudgements.title.ilike(f"%{title}%"))
        if cnr:
            filters.append(SuperiorCourtJudgements.cnr.ilike(f"%{cnr}%"))
        if decision_date_from:
            from_date = datetime.strptime(decision_date_from, "%Y-%m-%d").date()
            filters.append(SuperiorCourtJudgements.decision_date >= from_date)
        if decision_date_to:
            to_date = datetime.strptime(decision_date_to, "%Y-%m-%d").date()
            filters.append(SuperiorCourtJudgements.decision_date <= to_date)

        if filters:
            query = query.where(and_(*filters))

        # Order by latest first
        query = query.order_by(SuperiorCourtJudgements.decision_date.desc().nullslast(), SuperiorCourtJudgements.id.desc())

        # Cursor-based pagination
        if parsed_cursor_date and cursor_id:
            query = query.where(
                or_(
                    SuperiorCourtJudgements.decision_date < parsed_cursor_date,
                    and_(
                        SuperiorCourtJudgements.decision_date == parsed_cursor_date,
                        SuperiorCourtJudgements.id < cursor_id
                    )
                )
            )

        # Get total count if requested
        total_count = None
        if include_total_count:
            count_query = select(func.count()).select_from(SuperiorCourtJudgements)
            if filters:
                count_query = count_query.where(and_(*filters))
            count_result = await db.execute(count_query)
            total_count = count_result.scalar()

        query = query.limit(limit + 1)  # Fetch one extra to check has_more

        result = await db.execute(query)
        judgements = result.scalars().all()

        # Check if there are more results
        has_more = len(judgements) > limit
        judgements = judgements[:limit]

        # Build next cursor
        next_cursor = None
        if has_more and judgements:
            last = judgements[-1]
            if last.decision_date:
                next_cursor = {
                    "decision_date": last.decision_date.strftime("%Y-%m-%d"),
                    "id": last.id
                }

        data = []
        for j in judgements:
            pdf_url = None
            if j.path and j.year:
                pdf_url = get_pdf_supreme_court_url(j.year, j.path)

            data.append({
                "id": j.id,
                "case_id": j.case_id,
                "title": j.title,
                "petitioner": j.petitioner,
                "respondent": j.respondent,
                "judge": j.judge,
                "decision_date": j.decision_date.isoformat() if j.decision_date else None,
                "year": j.year,
                "cnr": j.cnr,
                "citation": j.citation,
                "disposal_nature": j.disposal_nature,
                "pdf_url": pdf_url,
            })

        pagination_info = {
            "current_page_size": len(data),
            "has_more": has_more,
            "offset": offset
        }
        if total_count is not None:
            pagination_info["total_count"] = total_count

        return {
            "data": data,
            "next_cursor": next_cursor,
            "pagination_info": pagination_info
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/supreme-court-judgements/search")
async def search_supreme_court_judgements_elasticsearch(
    q: str = Query(..., description="Search query"),
    db: AsyncSession = Depends(get_db),
    limit: int = Query(10, ge=1, le=100),
    offset: int = Query(0, ge=0),
    year: Optional[int] = Query(None, description="Filter by year"),
    highlight: bool = Query(True, description="Include search highlights"),
    sort_by_date: Optional[str] = Query(None, description="Sort by date: 'asc' or 'desc'"),
    include_total_count: bool = Query(True),
):
    """
    Full-text search Supreme Court judgments using Elasticsearch.

    **Features:**
    - Fast full-text search across titles, parties, judges, and content
    - Relevance ranking
    - Fuzzy matching for typos
    - Highlights matching text
    """
    try:
        # Supreme Court data is on port 9201 (get_elasticsearch_client)
        es = get_elasticsearch_client()

        if not es.ping():
            raise HTTPException(
                status_code=503,
                detail="Supreme Court Elasticsearch cluster is not available."
            )

        # Build search query
        fetch_size = min(offset + (limit * 10), 500)
        search_fields = ["title^3", "petitioner^2", "respondent^2", "judge", "citation", "pdf_text"]
        es_query = build_improved_elasticsearch_query(
            q,
            fields=search_fields,
            size=fetch_size,
            offset=0
        )

        es_query["_source"] = ["id"]

        # Add year filter
        if year:
            original_query = es_query["query"]
            es_query["query"] = {
                "bool": {
                    "must": [original_query],
                    "filter": [{"term": {"year": year}}]
                }
            }

        # Add sorting
        if sort_by_date:
            es_query["sort"] = [
                {"decision_date": {"order": sort_by_date}},
                "_score"
            ]

        # Add highlighting
        if highlight:
            important_words, _, _ = extract_important_words(q)
            highlight_query = " ".join(important_words) if important_words else q

            es_query["highlight"] = {
                "max_analyzed_offset": 1000000,
                "fields": {
                    "pdf_text": {
                        "fragment_size": 200,
                        "number_of_fragments": 3,
                        "pre_tags": ["<mark>"],
                        "post_tags": ["</mark>"]
                    },
                    "title": {
                        "pre_tags": ["<mark>"],
                        "post_tags": ["</mark>"]
                    }
                },
                "highlight_query": {
                    "multi_match": {
                        "query": highlight_query,
                        "fields": ["pdf_text", "title"],
                        "type": "best_fields"
                    }
                }
            }

        # Execute search
        es_results = es.search(index=SUPREME_COURT_INDEX_NAME, body=es_query)

        # Extract IDs and scores
        all_ids = list(dict.fromkeys([int(hit['_source']['id']) for hit in es_results['hits']['hits']]))
        scores_dict = {}
        highlights_dict = {}
        for hit in es_results['hits']['hits']:
            hit_id = int(hit['_source']['id'])
            scores_dict[hit_id] = hit['_score']
            if 'highlight' in hit:
                highlights_dict[hit_id] = hit['highlight']

        total_es = es_results['hits']['total']
        total_es_results = total_es['value'] if isinstance(total_es, dict) else total_es

        # Paginate
        paginated_ids = all_ids[offset:offset + limit]

        if not paginated_ids:
            return {
                "data": [],
                "next_cursor": None,
                "pagination_info": {
                    "current_page_size": 0,
                    "has_more": False,
                    "offset": offset,
                    "total_count": total_es_results if include_total_count else None
                },
                "search_info": {
                    "query": q,
                    "total_matches": total_es_results,
                    "search_engine": "elasticsearch",
                    "took_ms": es_results['took']
                }
            }

        # Fetch from PostgreSQL
        result = await db.execute(
            select(SuperiorCourtJudgements).where(SuperiorCourtJudgements.id.in_(paginated_ids))
        )
        judgements_map = {j.id: j for j in result.scalars().all()}

        # Sort by relevance
        rows_with_scores = [(jid, scores_dict.get(jid, 0)) for jid in paginated_ids if jid in judgements_map]
        rows_with_scores.sort(key=lambda x: x[1], reverse=True)

        data = []
        for jid, score in rows_with_scores:
            j = judgements_map[jid]

            pdf_url = None
            if j.path and j.year:
                pdf_url = get_pdf_supreme_court_url(j.year, j.path)

            result_item = {
                "id": j.id,
                "case_id": j.case_id,
                "title": j.title,
                "petitioner": j.petitioner,
                "respondent": j.respondent,
                "judge": j.judge,
                "decision_date": j.decision_date.isoformat() if j.decision_date else None,
                "year": j.year,
                "citation": j.citation,
                "disposal_nature": j.disposal_nature,
                "pdf_url": pdf_url,
                "relevance_score": score,
            }

            if highlight and jid in highlights_dict:
                result_item["highlights"] = highlights_dict[jid]

            data.append(result_item)

        next_offset = offset + len(data)
        has_more = len(data) >= limit and next_offset < total_es_results

        pagination_info = {
            "current_page_size": len(data),
            "has_more": has_more,
            "offset": offset,
            "next_offset": next_offset if has_more else None,
        }
        if include_total_count:
            pagination_info["total_count"] = total_es_results

        return {
            "data": data,
            "next_cursor": None,
            "pagination_info": pagination_info,
            "search_info": {
                "query": q,
                "total_matches": total_es_results,
                "search_engine": "elasticsearch",
                "took_ms": es_results['took']
            },
            "filters": {"year": year}
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


@router.get("/supreme-court-judgements/{judgement_id}")
async def get_supreme_court_judgement_by_id(
    judgement_id: int,
    format: str = Query("json", description="Output format: json, html, or markdown"),
    db: AsyncSession = Depends(get_db),
):
    """Get a specific Supreme Court judgment by ID."""
    result = await db.execute(
        select(SuperiorCourtJudgements).where(SuperiorCourtJudgements.id == judgement_id)
    )
    judgement = result.scalar_one_or_none()

    if not judgement:
        raise HTTPException(status_code=404, detail="Judgment not found")

    # Build PDF URL
    pdf_url = None
    if judgement.path and judgement.year:
        pdf_url = get_pdf_supreme_court_url(judgement.year, judgement.path)

    # Return based on format
    if format == "html" and pdf_url:
        try:
            html_content = await pdf_url_to_html(pdf_url)
            return HTMLResponse(content=html_content)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to convert PDF: {str(e)}")

    elif format == "markdown" and pdf_url:
        try:
            markdown_content = await pdf_url_to_markdown(pdf_url)
            return Response(content=markdown_content, media_type="text/markdown")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to convert PDF: {str(e)}")

    # Generate markdown URL on the fly for response
    markdown_url = generate_supreme_court_markdown_url(
        year=judgement.year,
        path=judgement.path,
        language="english"  # Default to english, could be enhanced to check available_languages
    )

    # Default JSON response
    return {
        "id": judgement.id,
        "case_id": judgement.case_id,
        "title": judgement.title,
        "petitioner": judgement.petitioner,
        "respondent": judgement.respondent,
        "judge": judgement.judge,
        "author_judge": judgement.author_judge,
        "description": judgement.description,
        "decision_date": judgement.decision_date.isoformat() if judgement.decision_date else None,
        "year": judgement.year,
        "cnr": judgement.cnr,
        "citation": judgement.citation,
        "disposal_nature": judgement.disposal_nature,
        "court": judgement.court,
        "pdf_url": pdf_url,
        "s3_markdown_url": markdown_url,
    }


@router.post(
    "/supreme-court-judgements/{judgement_id}/summary",
    response_model=JudgmentSummaryResponse,
    responses={
        404: {"description": "Supreme Court judgment or its PDF not found"},
        502: {"description": "Failed to extract judgment text or summarize via LLM Agent"},
    },
)
async def summarize_supreme_court_judgement(
    judgement_id: int,
    payload: Optional[JudgmentSummaryRequest] = Body(None),
    db: AsyncSession = Depends(get_db),
):
    """
    Generate a concise AI-powered summary for a specific Supreme Court judgment.

    The endpoint fetches the Supreme Court judgment PDF, converts it to Markdown, optionally chunks the
    text, and asks the LLM agent to produce a final Markdown summary tailored for legal use.
    """
    llm_agent_client = get_llm_agent_client()
    if llm_agent_client is None:
        raise HTTPException(
            status_code=500,
            detail="LLM Agent client is not available: ensure LLM_AGENT_API_KEY is configured.",
        )

    request_data = payload or JudgmentSummaryRequest()
    source_format = (request_data.format or "markdown").lower().strip()
    if source_format != "markdown":
        raise HTTPException(
            status_code=400,
            detail="Only 'markdown' format is currently supported for summarization.",
        )

    chunk_limit = max(2000, min(request_data.max_chars_per_chunk, 60000))

    # Check if ai_summary field exists in the model
    has_ai_summary_field = hasattr(SuperiorCourtJudgements, 'ai_summary')

    # Query for the specific Supreme Court judgment (including ai_summary if field exists)
    ai_summary = None
    try:
        if has_ai_summary_field:
            query = select(
                SuperiorCourtJudgements.id,
                SuperiorCourtJudgements.title,
                SuperiorCourtJudgements.petitioner,
                SuperiorCourtJudgements.respondent,
                SuperiorCourtJudgements.judge,
                SuperiorCourtJudgements.citation,
                SuperiorCourtJudgements.cnr,
                SuperiorCourtJudgements.decision_date,
                SuperiorCourtJudgements.disposal_nature,
                SuperiorCourtJudgements.court,
                SuperiorCourtJudgements.path,
                SuperiorCourtJudgements.year,
                SuperiorCourtJudgements.case_id,
                SuperiorCourtJudgements.ai_summary,
            ).where(SuperiorCourtJudgements.id == judgement_id)
            result = await db.execute(query)
            row = result.first()
            if not row:
                raise HTTPException(status_code=404, detail="Supreme Court judgment not found")
            (
                _id,
                title,
                petitioner,
                respondent,
                judge,
                citation,
                cnr,
                decision_date,
                disposal_nature,
                court,
                path,
                year,
                case_id,
                ai_summary,
            ) = row
        else:
            raise AttributeError("ai_summary field not in model")
    except (AttributeError, Exception) as e:
        # Fall back to query without ai_summary if field doesn't exist
        query = select(
            SuperiorCourtJudgements.id,
            SuperiorCourtJudgements.title,
            SuperiorCourtJudgements.petitioner,
            SuperiorCourtJudgements.respondent,
            SuperiorCourtJudgements.judge,
            SuperiorCourtJudgements.citation,
            SuperiorCourtJudgements.cnr,
            SuperiorCourtJudgements.decision_date,
            SuperiorCourtJudgements.disposal_nature,
            SuperiorCourtJudgements.court,
            SuperiorCourtJudgements.path,
            SuperiorCourtJudgements.year,
            SuperiorCourtJudgements.case_id,
        ).where(SuperiorCourtJudgements.id == judgement_id)
        result = await db.execute(query)
        row = result.first()
        if not row:
            raise HTTPException(status_code=404, detail="Supreme Court judgment not found")
        (
            _id,
            title,
            petitioner,
            respondent,
            judge,
            citation,
            cnr,
            decision_date,
            disposal_nature,
            court,
            path,
            year,
            case_id,
        ) = row
        ai_summary = None
        has_ai_summary_field = False  # Disable caching if field doesn't exist

    # Format title
    if petitioner and respondent:
        formatted_title = f"{petitioner} vs {respondent}"
    else:
        formatted_title = title or "Unknown Case"

    # Check if we have a cached summary (only if ai_summary field exists and has data)
    if has_ai_summary_field and ai_summary and isinstance(ai_summary, dict) and 'summary' in ai_summary:
        # Return cached summary
        return JudgmentSummaryResponse(
            success=True,
            judgement_id=judgement_id,
            title=formatted_title,
            decision_date=decision_date.strftime("%Y-%m-%d") if decision_date else None,
            summary=ai_summary['summary'],
            chunk_count=ai_summary.get('chunk_count', 1),
            model=f"{ai_summary.get('model', 'unknown')} (cached)",
            source_format=ai_summary.get('format', 'markdown'),
        )

    # Try to get pre-rendered markdown from S3 first
    markdown_url = generate_supreme_court_markdown_url(
        year=year,
        path=path,
        language="english"  # Default to english, could be enhanced to check available_languages
    )

    markdown_content = None
    if markdown_url:
        # Check if markdown file exists
        md_exists = await check_url_exists(markdown_url)
        if md_exists:
            # Fetch markdown from S3
            import aiohttp
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.get(markdown_url, timeout=aiohttp.ClientTimeout(total=30)) as response:
                        if response.status == 200:
                            markdown_content = await response.text()
            except Exception:
                pass  # Fall back to PDF conversion

    # Fall back to PDF conversion if S3 markdown not available
    if not markdown_content:
        # Generate PDF URL using get_pdf_supreme_court_url
        pdf_url = None
        if year and path:
            pdf_url = get_pdf_supreme_court_url(year, path)

        if not pdf_url:
            raise HTTPException(
                status_code=404, detail="PDF not available for this Supreme Court judgment"
            )

        try:
            markdown_content = await pdf_url_to_markdown(pdf_url)
        except Exception as exc:
            logger.exception(
                "Failed to convert PDF to Markdown for Supreme Court judgement %s", judgement_id
            )
            raise HTTPException(
                status_code=502,
                detail=f"Failed to retrieve judgment text: {exc}",
            ) from exc

    judgement_text = (markdown_content or "").strip()
    if not judgement_text:
        raise HTTPException(
            status_code=502,
            detail="Judgment text extraction returned no content.",
        )

    text_chunks = chunk_text(judgement_text, chunk_limit)
    focus_instruction = ""
    if request_data.focus:
        focus_instruction = f"\nFocus specifically on: {request_data.focus.strip()}."

    def _build_chunk_prompt(chunk: str, idx: int, total: int) -> str:
        return (
            f"{JUDGMENT_SUMMARY_PROMPT}{focus_instruction}\n\n"
            f"Segment {idx} of {total} from the Supreme Court judgment below. "
            "Provide 3-5 concise bullet points capturing key facts, legal issues, arguments, cited provisions, and outcomes mentioned in this segment. "
            "Do not repeat bullet points across segments and avoid speculation.\n\n"
            f"Judgment segment:\n```markdown\n{chunk}\n```"
        )

    try:
        if len(text_chunks) == 1:
            response = llm_agent_client.chat.completions.create(
                model="gpt-oss-120b",
                messages=[
                    {
                        "role": "user",
                        "content": f"{JUDGMENT_SUMMARY_PROMPT}{focus_instruction}\n\n"
                        "Summarize the following Supreme Court judgment in 5-7 concise Markdown bullet points.\n\n"
                        f"Judgment text:\n```markdown\n{text_chunks[0]}\n```"
                    }
                ],
                temperature=0.2,
            )
            final_summary = response.choices[0].message.content.strip()
            if not final_summary:
                raise ValueError("LLM Agent returned an empty summary.")
            partial_summaries: List[str] = [final_summary]
        else:
            partial_summaries = []
            total_segments = len(text_chunks)
            for idx, chunk in enumerate(text_chunks, start=1):
                response = llm_agent_client.chat.completions.create(
                    model="gpt-oss-120b",
                    messages=[
                        {
                            "role": "user",
                            "content": _build_chunk_prompt(chunk, idx, total_segments)
                        }
                    ],
                    temperature=0.2,
                )
                chunk_summary = response.choices[0].message.content.strip()
                if not chunk_summary:
                    raise ValueError(
                        f"LLM Agent returned an empty summary for segment {idx}."
                    )
                partial_summaries.append(chunk_summary)

            combined_prompt = (
                f"{JUDGMENT_SUMMARY_PROMPT}{focus_instruction}\n\n"
                "Combine the following segment summaries into a single cohesive overall summary of the entire Supreme Court judgment. "
                "Remove duplicate points, ensure chronological flow, and keep the final answer within 6-8 bullet points.\n\n"
                "Segment summaries:\n"
                + "\n\n".join(
                    f"Segment {idx + 1}:\n{summary}"
                    for idx, summary in enumerate(partial_summaries)
                )
            )
            combine_response = llm_agent_client.chat.completions.create(
                model="gpt-oss-120b",
                messages=[{"role": "user", "content": combined_prompt}],
                temperature=0.2,
            )
            final_summary = combine_response.choices[0].message.content.strip()
            if not final_summary:
                raise ValueError("LLM Agent returned an empty combined summary.")

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("LLM Agent summarization failed for Supreme Court judgement %s", judgement_id)
        raise HTTPException(
            status_code=502,
            detail=f"LLM Agent summarization failed: {exc}",
        ) from exc

    model_name = "gpt-oss-120b"

    # Prepare summary data for caching
    summary_data = {
        "summary": final_summary.strip(),
        "model": model_name,
        "focus": request_data.focus,
        "format": source_format,
        "generated_at": datetime.utcnow().isoformat(),
        "chunk_count": len(text_chunks)
    }

    # Store the summary in the database for future caching (if ai_summary field exists)
    if has_ai_summary_field:
        try:
            await db.execute(
                update(SuperiorCourtJudgements)
                .where(SuperiorCourtJudgements.id == judgement_id)
                .values(ai_summary=summary_data)
            )
            await db.commit()
        except Exception as e:
            # Log the error but don't fail the request - user still gets the summary
            logger.warning(f"Failed to cache summary for Supreme Court judgement {judgement_id}: {e}")

    return JudgmentSummaryResponse(
        success=True,
        judgement_id=judgement_id,
        title=formatted_title,
        decision_date=decision_date.strftime("%Y-%m-%d") if decision_date else None,
        summary=final_summary.strip(),
        chunk_count=len(text_chunks),
        model=model_name,
        source_format=source_format,
    )


@router.get("/courts")
async def get_courts(db: AsyncSession = Depends(get_db)):
    """Get list of all court mappings."""
    result = await db.execute(select(CourtMapping))
    courts = result.scalars().all()

    return {
        "total": len(courts),
        "courts": [
            {"court_code": c.court_code, "court_name": c.court_name}
            for c in courts
        ],
    }


# ===== Elasticsearch Search Endpoints =====


@router.get("/judgements_search")
async def search_judgements_elasticsearch(
    q: str = Query(..., description="Search query (searches in title, judge, PDF content)"),
    db: AsyncSession = Depends(get_db),
    limit: int = Query(10, ge=1, le=100),
    offset: int = Query(0, ge=0),
    court_name: Optional[str] = Query(None, description="Filter by court name"),
    year: Optional[int] = Query(None, description="Filter by year"),
    decision_date_from: Optional[str] = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    decision_date_to: Optional[str] = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    highlight: bool = Query(True, description="Include search highlights"),
    sort_by_date: Optional[str] = Query(None, description="Sort by date: 'asc' or 'desc'"),
    include_total_count: bool = Query(True, description="Include total count"),
):
    """
    Full-text search High Court judgments using Elasticsearch.

    **Features:**
    - Fast full-text search across titles, judges, and PDF content
    - Relevance ranking (results sorted by relevance score)
    - Fuzzy matching for typos
    - Highlights matching text
    - Filters by court, year, date range

    **Examples:**
    - `?q=murder section 302` - Find judgments about murder under Section 302
    - `?q=contract breach&court_name=Bombay` - Contract breach in Bombay High Court
    - `?q=property dispute&sort_by_date=desc` - Recent property dispute cases
    """
    try:
        es = get_judgments_elasticsearch_client()

        if not es.ping():
            raise HTTPException(
                status_code=503,
                detail="Elasticsearch is not available."
            )

        # Build search query - fetch extra for deduplication and pagination
        fetch_size = min(offset + (limit * 10), 1000)
        search_fields = ["title^3", "pdf_text", "court_name", "judge", "cnr"]
        es_query = build_improved_elasticsearch_query(
            q,
            fields=search_fields,
            size=fetch_size,
            offset=0
        )

        # Only fetch IDs
        es_query["_source"] = ["id"]

        # Add filters
        filter_clauses = []
        if court_name:
            filter_clauses.append({"match_phrase": {"court_name": court_name}})
        if year:
            filter_clauses.append({
                "range": {
                    "decision_date": {
                        "gte": f"{year}-01-01",
                        "lte": f"{year}-12-31"
                    }
                }
            })
        if decision_date_from:
            filter_clauses.append({"range": {"decision_date": {"gte": decision_date_from}}})
        if decision_date_to:
            filter_clauses.append({"range": {"decision_date": {"lte": decision_date_to}}})

        if filter_clauses:
            original_query = es_query["query"]
            es_query["query"] = {
                "bool": {
                    "must": [original_query],
                    "filter": filter_clauses
                }
            }

        # Add sorting if requested (otherwise sort by relevance)
        if sort_by_date:
            es_query["sort"] = [
                {"decision_date": {"order": sort_by_date}},
                "_score"
            ]

        # Add highlighting
        if highlight:
            important_words, _, _ = extract_important_words(q)
            highlight_query = " ".join(important_words) if important_words else q

            es_query["highlight"] = {
                "max_analyzed_offset": 1000000,
                "fields": {
                    "pdf_text": {
                        "fragment_size": 200,
                        "number_of_fragments": 3,
                        "pre_tags": ["<mark>"],
                        "post_tags": ["</mark>"],
                        "max_analyzed_offset": 1000000
                    },
                    "title": {
                        "pre_tags": ["<mark>"],
                        "post_tags": ["</mark>"]
                    }
                },
                "highlight_query": {
                    "multi_match": {
                        "query": highlight_query,
                        "fields": ["pdf_text", "title"],
                        "type": "best_fields"
                    }
                }
            }

        # Execute search
        es_results = es.search(index=JUDGMENTS_INDEX_NAME, body=es_query)

        # Extract and deduplicate IDs
        all_ids = list(dict.fromkeys([int(hit['_source']['id']) for hit in es_results['hits']['hits']]))

        # Store scores and highlights
        scores_dict = {}
        highlights_dict = {}
        for hit in es_results['hits']['hits']:
            hit_id = int(hit['_source']['id'])
            scores_dict[hit_id] = hit['_score']
            if 'highlight' in hit:
                highlights_dict[hit_id] = hit['highlight']

        total_es = es_results['hits']['total']
        total_es_results = total_es['value'] if isinstance(total_es, dict) else total_es

        # Apply pagination
        paginated_ids = all_ids[offset:offset + limit]

        if not paginated_ids:
            return {
                "data": [],
                "next_cursor": None,
                "pagination_info": {
                    "current_page_size": 0,
                    "has_more": False,
                    "offset": offset,
                    "total_count": total_es_results if include_total_count else None
                },
                "search_info": {
                    "query": q,
                    "total_matches": total_es_results,
                    "search_engine": "elasticsearch",
                    "took_ms": es_results['took']
                }
            }

        # Fetch from PostgreSQL
        result = await db.execute(
            select(IndianJudgements).where(IndianJudgements.id.in_(paginated_ids))
        )
        judgements_map = {j.id: j for j in result.scalars().all()}

        # Build results - sort by ES relevance score
        rows_with_scores = [(jid, scores_dict.get(jid, 0)) for jid in paginated_ids if jid in judgements_map]
        rows_with_scores.sort(key=lambda x: x[1], reverse=True)

        data = []
        for jid, score in rows_with_scores:
            j = judgements_map[jid]

            pdf_url = None
            if j.pdf_link:
                pdf_url = get_pdf_url({
                    "pdf_link": j.pdf_link,
                    "court_code": j.court_code,
                    "year": j.decision_date.year if j.decision_date else None,
                    "bench": j.bench,
                })

            title_parts = parse_title(j.title)

            result_item = {
                "id": j.id,
                "judge": j.judge,
                "title": title_parts["party_names"],
                "case_info": title_parts["case_info"],
                "decision_date": j.decision_date.strftime("%Y-%m-%d") if j.decision_date else None,
                "pdf_link": pdf_url,
                "cnr": j.cnr,
                "date_of_registration": j.date_of_registration,
                "disposal_nature": j.disposal_nature,
                "court_name": j.court,
                "year": j.decision_date.year if j.decision_date else None,
                "bench": j.bench,
                "relevance_score": score,
            }

            if highlight and jid in highlights_dict:
                result_item["highlights"] = highlights_dict[jid]

            data.append(result_item)

        # Build pagination info
        next_offset = offset + len(data)
        has_more = len(data) >= limit and next_offset < total_es_results

        pagination_info = {
            "current_page_size": len(data),
            "has_more": has_more,
            "offset": offset,
            "next_offset": next_offset if has_more else None,
        }
        if include_total_count:
            pagination_info["total_count"] = total_es_results

        return {
            "data": data,
            "next_cursor": None,  # ES uses offset-based pagination
            "pagination_info": pagination_info,
            "search_info": {
                "query": q,
                "total_matches": total_es_results,
                "search_engine": "elasticsearch",
                "took_ms": es_results['took']
            },
            "filters": {
                "court_name": court_name,
                "year": year,
                "decision_date_from": decision_date_from,
                "decision_date_to": decision_date_to
            }
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


@router.get("/judgements/autocomplete")
async def autocomplete_judgements(
    q: str = Query(..., description="Partial search query", min_length=2),
    limit: int = Query(10, ge=1, le=20),
):
    """
    Google-like autocomplete/suggestions for judgment searches.

    Returns suggestions as user types, like:
    - "murder" → ["murder by hanging", "murder case", ...]
    - "section 302" → ["section 302 ipc", "section 302 punishment", ...]

    Uses Elasticsearch prefix matching for fast, real-time suggestions.
    """
    try:
        es = get_judgments_elasticsearch_client()

        if not es.ping():
            return {"query": q, "suggestions": [], "error": "Elasticsearch not available"}

        # Build autocomplete query
        es_query = {
            "query": {
                "bool": {
                    "should": [
                        {
                            "match_phrase_prefix": {
                                "title": {
                                    "query": q,
                                    "max_expansions": limit * 2,
                                    "boost": 5.0
                                }
                            }
                        },
                        {
                            "match_phrase_prefix": {
                                "pdf_text": {
                                    "query": q,
                                    "max_expansions": limit * 2,
                                    "boost": 2.0
                                }
                            }
                        },
                        {
                            "multi_match": {
                                "query": q,
                                "fields": ["title^3", "pdf_text"],
                                "type": "bool_prefix",
                                "fuzziness": "AUTO"
                            }
                        }
                    ],
                    "minimum_should_match": 1
                }
            },
            "size": limit * 3,
            "_source": ["id", "title", "court_name", "judge", "decision_date"]
        }

        es_results = es.search(index=JUDGMENTS_INDEX_NAME, body=es_query)

        # Extract unique suggestions
        suggestions = []
        seen_titles = set()

        for hit in es_results.get("hits", {}).get("hits", []):
            title = hit.get("_source", {}).get("title", "")
            if not title:
                continue

            title_normalized = title.lower().strip()
            if title_normalized not in seen_titles and len(suggestions) < limit:
                seen_titles.add(title_normalized)
                suggestions.append({
                    "text": title,
                    "full_title": title,
                    "id": hit.get("_source", {}).get("id"),
                    "court_name": hit.get("_source", {}).get("court_name"),
                    "score": hit.get("_score")
                })

        return {
            "query": q,
            "suggestions": suggestions
        }

    except Exception as e:
        return {"query": q, "suggestions": [], "error": str(e)}
