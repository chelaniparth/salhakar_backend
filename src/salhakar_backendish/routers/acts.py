"""Acts routes - Central and State Acts/Legislation with Elasticsearch search."""

import logging
from datetime import datetime, date
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import HTMLResponse, Response
from sqlalchemy import select, func, and_
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.database import get_db
from ..models import CentralActs, StateActs
from ..services.pdf import pdf_url_to_html, pdf_url_to_markdown
from ..services.search_utils import (
    get_elasticsearch_client,
    build_improved_elasticsearch_query,
    extract_important_words,
    ES_INDEX_NAME,
)
from ..services.url_service import (
    generate_central_act_markdown_url,
    generate_central_act_pdf_url,
    generate_state_act_markdown_url,
    generate_state_act_pdf_url,
    check_url_exists,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/acts", tags=["Acts"])

# Legal abbreviation mapping for common searches
LEGAL_ABBREVIATIONS = {
    'bns': 'Bharatiya Nyaya Sanhita',
    'bnss': 'Bharatiya Nagarik Suraksha Sanhita',
    'bsa': 'Bharatiya Sakshya Adhiniyam',
    'ipc': 'Indian Penal Code',
    'crpc': 'Code of Criminal Procedure',
    'iea': 'Indian Evidence Act',
    'cpc': 'Code of Civil Procedure',
    'hma': 'Hindu Marriage Act',
    'nda': 'National Defence Act',
    'upa': 'Unlawful Activities Prevention Act',
    'ndps': 'Narcotic Drugs and Psychotropic Substances Act',
    'mva': 'Motor Vehicles Act',
    'fcra': 'Foreign Contribution Regulation Act'
}


async def get_postgres_metadata_for_act(act_id: str, db: AsyncSession) -> Optional[dict]:
    """Fetch PostgreSQL metadata for an act by act_id."""
    result = await db.execute(
        select(CentralActs).where(CentralActs.act_id == act_id)
    )
    act = result.scalar_one_or_none()

    if act:
        return {
            "postgres_id": act.id,
            "short_title": act.short_title,
            "year": act.year,
            "act_number": act.act_number,
            "ministry": act.ministry,
            "department": act.department,
            "enactment_date": act.enactment_date.isoformat() if act.enactment_date else None,
            "pdf_url": act.pdf_url or act.s3_pdf_url,
        }
    return None


@router.get("/central-acts")
async def get_central_acts(
    db: AsyncSession = Depends(get_db),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    act_id: Optional[str] = Query(None, description="Search by act_id"),
    short_title: Optional[str] = Query(None, description="Search by title"),
    year: Optional[str] = Query(None, description="Search by year"),
    ministry: Optional[str] = Query(None, description="Search by ministry"),
    department: Optional[str] = Query(None, description="Search by department"),
    search: Optional[str] = Query(None, description="Full-text search in PDF content (uses Elasticsearch)"),
    highlight: bool = Query(False, description="Include search highlights (only when 'search' is used)"),
):
    """
    Get Central Acts with optional filtering and full-text search.

    **Two modes:**
    1. **Traditional filtering** (no 'search' param): Uses PostgreSQL ILIKE queries
       - Fast for exact matches on metadata (act_id, title, year, ministry, department)
       - Example: ?year=2020&ministry=Law

    2. **Full-text search** (with 'search' param): Uses Elasticsearch
       - Searches entire PDF content, not just metadata
       - Relevance-ranked results
       - Can combine with other filters (year, ministry, etc.)
       - Example: ?search=Section%20302&year=1976
    """
    # If 'search' is provided, use Elasticsearch to find matching act_ids first
    elasticsearch_act_ids = None
    search_metadata = None

    if search:
        # Check if the search term is a legal abbreviation and expand it
        search_lower = search.lower().strip()
        expanded_search = LEGAL_ABBREVIATIONS.get(search_lower, search)

        # If it was an abbreviation, search for both abbreviation and full name
        if expanded_search != search:
            actual_search = f"{search} {expanded_search}"
            search_metadata = {"expanded_from": search, "expanded_to": actual_search}
        else:
            actual_search = search

        try:
            es = get_elasticsearch_client()

            if es.ping():
                # Build improved Elasticsearch query with phrase matching
                es_query = build_improved_elasticsearch_query(
                    actual_search,
                    fields=["short_title^8", "content^3", "ministry", "department"],
                    size=min(limit * 20, 1000)
                )
                # Override _source to only get act_id
                es_query["_source"] = ["act_id"]

                # Add year filter if provided
                if year:
                    try:
                        year_int = int(year)
                        original_query = es_query["query"]
                        es_query["query"] = {
                            "bool": {
                                "must": [original_query],
                                "filter": [{"term": {"year": year_int}}]
                            }
                        }
                    except ValueError:
                        pass

                # Add highlighting if requested
                if highlight:
                    important_words, _, _ = extract_important_words(actual_search)
                    highlight_query = " ".join(important_words) if important_words else actual_search

                    es_query["highlight"] = {
                        "max_analyzed_offset": 1000000,
                        "fields": {
                            "content": {
                                "fragment_size": 200,
                                "number_of_fragments": 3,
                                "pre_tags": ["<mark>"],
                                "post_tags": ["</mark>"],
                                "max_analyzed_offset": 1000000
                            },
                            "short_title": {
                                "pre_tags": ["<mark>"],
                                "post_tags": ["</mark>"]
                            }
                        },
                        "highlight_query": {
                            "multi_match": {
                                "query": highlight_query,
                                "fields": ["content", "short_title"],
                                "type": "best_fields"
                            }
                        }
                    }

                # Search Elasticsearch
                es_results = es.search(index=ES_INDEX_NAME, body=es_query)

                # Extract act_ids
                elasticsearch_act_ids = [str(hit['_source']['act_id']) for hit in es_results['hits']['hits']]

                # Store highlights and scores
                highlights_dict = {}
                for hit in es_results['hits']['hits']:
                    hit_act_id = hit['_source']['act_id']
                    if 'highlight' in hit:
                        highlights_dict[hit_act_id] = hit['highlight']

                search_metadata = {
                    "total_es_results": es_results['hits']['total']['value'],
                    "took_ms": es_results['took'],
                    "highlights": highlights_dict,
                    "scores": {str(hit['_source']['act_id']): hit['_score']
                              for hit in es_results['hits']['hits']}
                }

                # If no results from Elasticsearch, return empty
                if not elasticsearch_act_ids:
                    return {
                        "data": [],
                        "pagination_info": {
                            "current_page_size": 0,
                            "has_more": False,
                            "total_count": 0,
                            "limit": limit,
                            "offset": offset
                        },
                        "search_info": {
                            "query": search,
                            "total_matches": 0,
                            "search_engine": "elasticsearch"
                        }
                    }
        except Exception as e:
            logger.warning(f"Elasticsearch search failed: {e}")
            # Fall back to PostgreSQL search in short_title
            if short_title is None:
                short_title = search

    # Build PostgreSQL query
    query = select(
        CentralActs.id,
        CentralActs.act_id,
        CentralActs.short_title,
        CentralActs.long_title,
        CentralActs.year,
        CentralActs.enactment_date,
        CentralActs.enforcement_date,
        CentralActs.ministry,
        CentralActs.department,
        CentralActs.ref_act_id,
        CentralActs.s3_pdf_url,
        CentralActs.source,
    )

    filters = []

    # If Elasticsearch found act_ids, filter by them
    if elasticsearch_act_ids:
        filters.append(CentralActs.act_id.in_([str(aid) for aid in elasticsearch_act_ids]))

    if act_id:
        filters.append(CentralActs.act_id.ilike(f"%{act_id}%"))
    if short_title:
        filters.append(CentralActs.short_title.ilike(f"%{short_title}%"))
    if year:
        try:
            if not elasticsearch_act_ids:
                filters.append(CentralActs.year == int(year))
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Invalid year format: {year}")
    if ministry:
        filters.append(CentralActs.ministry.ilike(f"%{ministry}%"))
    if department:
        filters.append(CentralActs.department.ilike(f"%{department}%"))

    if filters:
        query = query.where(and_(*filters))

    # If using Elasticsearch, maintain relevance order
    if elasticsearch_act_ids:
        fetch_limit = min(len(elasticsearch_act_ids), 100)
        query = query.limit(fetch_limit)
    else:
        query = query.order_by(CentralActs.enactment_date.desc().nullslast())
        query = query.limit(limit).offset(offset)

    result = await db.execute(query)
    rows = result.all()

    # If using Elasticsearch, sort by relevance score
    if elasticsearch_act_ids and search_metadata:
        rows_with_scores = []
        for row in rows:
            act_id_val = str(row[1])
            score = search_metadata["scores"].get(act_id_val, 0)
            rows_with_scores.append((row, score))

        rows_with_scores.sort(key=lambda x: x[1], reverse=True)
        sorted_rows = [r[0] for r in rows_with_scores]

        if offset > 0:
            rows = sorted_rows[offset:offset + limit] if len(sorted_rows) > offset else []
        else:
            rows = sorted_rows[:limit] if len(sorted_rows) >= limit else sorted_rows
    elif elasticsearch_act_ids:
        if offset > 0:
            rows = list(rows)[offset:offset + limit]
        else:
            rows = list(rows)[:limit]

    # Get total count
    count_query = select(func.count()).select_from(CentralActs)
    if filters:
        count_query = count_query.where(and_(*filters))
    count_result = await db.execute(count_query)
    total_count = count_result.scalar()

    if elasticsearch_act_ids and search_metadata:
        total_count = min(search_metadata["total_es_results"], len(elasticsearch_act_ids))

    data = []
    for row in rows:
        (row_id, row_act_id, row_short_title, row_long_title, row_year,
         row_enactment_date, row_enforcement_date, row_ministry, row_department,
         row_ref_act_id, row_s3_pdf_url, row_source) = row

        result_item = {
            "id": row_id,
            "act_id": row_act_id,
            "short_title": row_short_title,
            "long_title": row_long_title,
            "year": row_year,
            "enactment_date": row_enactment_date.isoformat() if row_enactment_date else None,
            "enforcement_date": row_enforcement_date,
            "ministry": row_ministry,
            "department": row_department,
            "ref_act_id": row_ref_act_id,
            "pdf_url": row_s3_pdf_url,
            "source": row_source,
        }

        # Add search metadata if available
        if elasticsearch_act_ids and search_metadata:
            if row_act_id in search_metadata["scores"]:
                result_item["relevance_score"] = search_metadata["scores"][row_act_id]
            if highlight and row_act_id in search_metadata.get("highlights", {}):
                result_item["highlights"] = search_metadata["highlights"][row_act_id]

        data.append(result_item)

    response = {
        "data": data,
        "pagination_info": {
            "current_page_size": len(data),
            "has_more": offset + limit < total_count,
            "total_count": total_count,
            "limit": limit,
            "offset": offset
        }
    }

    # Add search info if Elasticsearch was used
    if elasticsearch_act_ids and search_metadata:
        response["search_info"] = {
            "query": search,
            "total_matches": search_metadata["total_es_results"],
            "search_engine": "elasticsearch",
            "took_ms": search_metadata["took_ms"]
        }

    return response


@router.get("/central-acts/{act_id}")
async def get_central_act_by_id(
    act_id: int,
    format: str = Query("json", description="Response format: 'json' (default), 'html' (returns HTML), or 'markdown' (returns Markdown)"),
    db: AsyncSession = Depends(get_db),
):
    """
    Get a specific Central Act by ID.

    Parameters:
    - act_id: The ID of the central act
    - format: Set to 'html' to get HTML representation, 'markdown' for Markdown format,
              or 'json' (default) which returns metadata.
    """
    result = await db.execute(select(CentralActs).where(CentralActs.id == act_id))
    act = result.scalar_one_or_none()

    if not act:
        raise HTTPException(status_code=404, detail="Act not found")

    # Get PDF URL - generate on the fly if not stored
    pdf_url = act.s3_pdf_url or act.pdf_url or generate_central_act_pdf_url(
        year=str(act.year) if act.year else None,
        act_number=str(act.act_number) if act.act_number else None,
        short_title=act.short_title
    )

    # If HTML or Markdown format is requested
    if format in ("html", "markdown"):
        if format == "markdown":
            # Try to get pre-rendered markdown from S3 first
            markdown_url = generate_central_act_markdown_url(
                year=str(act.year) if act.year else None,
                act_number=str(act.act_number) if act.act_number else None,
                short_title=act.short_title
            )

            if markdown_url:
                # Check if markdown file exists
                md_exists = await check_url_exists(markdown_url)
                if md_exists:
                    # Redirect to or return the S3 URL
                    import aiohttp
                    try:
                        async with aiohttp.ClientSession() as session:
                            async with session.get(markdown_url, timeout=aiohttp.ClientTimeout(total=30)) as response:
                                if response.status == 200:
                                    markdown_content = await response.text()
                                    return Response(content=markdown_content, media_type="text/markdown")
                    except Exception:
                        pass  # Fall back to PDF conversion

            # Fall back to PDF conversion if S3 markdown not available
            if not pdf_url:
                raise HTTPException(status_code=404, detail="PDF not available for this act")
            try:
                markdown_content = await pdf_url_to_markdown(pdf_url)
                return Response(content=markdown_content, media_type="text/markdown")
            except Exception as e:
                raise HTTPException(
                    status_code=500,
                    detail=f"Failed to convert PDF to Markdown: {str(e)}"
                )
        else:  # format == "html"
            if not pdf_url:
                raise HTTPException(status_code=404, detail="PDF not available for this act")
            try:
                html_content = await pdf_url_to_html(pdf_url)
                return HTMLResponse(content=html_content)
            except Exception as e:
                raise HTTPException(
                    status_code=500,
                    detail=f"Failed to convert PDF to HTML: {str(e)}"
                )

    # Generate PDF URL on the fly for response
    generated_pdf_url = generate_central_act_pdf_url(
        year=str(act.year) if act.year else None,
        act_number=str(act.act_number) if act.act_number else None,
        short_title=act.short_title
    )

    # Generate markdown URL on the fly for response
    markdown_url = generate_central_act_markdown_url(
        year=str(act.year) if act.year else None,
        act_number=str(act.act_number) if act.act_number else None,
        short_title=act.short_title
    )

    # Default: Return JSON response with metadata
    return {
        "id": act.id,
        "act_id": act.act_id,
        "ref_act_id": act.ref_act_id,
        "act_number": act.act_number,
        "short_title": act.short_title,
        "long_title": act.long_title,
        "year": act.year,
        "enactment_date": act.enactment_date.isoformat() if act.enactment_date else None,
        "enforcement_date": act.enforcement_date,
        "ministry": act.ministry,
        "department": act.department,
        "pdf_url": pdf_url or generated_pdf_url,
        "pdf_urls": act.pdf_urls,
        "s3_pdf_url": act.s3_pdf_url or generated_pdf_url,
        "s3_markdown_url": markdown_url,
        "s3_metadata_url": act.s3_metadata_url,
        "source": act.source,
    }


# Alias endpoint with underscore for frontend compatibility
@router.get("/central_acts/{act_id}")
async def get_central_act_by_id_alias(
    act_id: int,
    format: str = Query("json", description="Response format: 'json', 'html', or 'markdown'"),
    db: AsyncSession = Depends(get_db),
):
    """Alias for /central-acts/{act_id} with underscore for frontend compatibility."""
    return await get_central_act_by_id(act_id=act_id, format=format, db=db)


@router.get("/state-acts")
async def get_state_acts(
    db: AsyncSession = Depends(get_db),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    state: Optional[str] = Query(None, description="Search by state"),
    act_number: Optional[str] = Query(None, description="Search by act number"),
    short_title: Optional[str] = Query(None, description="Search by short title"),
    year: Optional[str] = Query(None, description="Search by year"),
    department: Optional[str] = Query(None, description="Search by department"),
    search: Optional[str] = Query(None, description="Full-text search in metadata (uses Elasticsearch)"),
    highlight: bool = Query(False, description="Include search highlights (only when 'search' is used)"),
):
    """
    Get State Acts with optional filtering and full-text search.

    **Two modes:**
    1. **Traditional filtering** (no 'search' param): Uses PostgreSQL ILIKE queries
       - Fast for exact matches on metadata (state, act_number, title, year, department)
       - Example: ?state=Gujarat&year=2020

    2. **Full-text search** (with 'search' param): Uses Elasticsearch
       - Searches in titles, state, department, and other metadata
       - Relevance-ranked results
       - Can combine with other filters (state, year, etc.)
       - Example: ?search=prohibition&state=Gujarat
    """
    # If 'search' is provided, use Elasticsearch to find matching act_ids first
    elasticsearch_act_ids = None
    search_metadata = None

    if search:
        try:
            es = get_elasticsearch_client()

            if es.ping():
                # Build Elasticsearch query for state acts
                es_query = build_improved_elasticsearch_query(
                    search,
                    fields=["short_title^6", "pdf_content^8", "state^6", "department", "act_type"],
                    size=min(limit * 20, 1000)
                )
                # Override _source to only get act_id
                es_query["_source"] = ["act_id"]

                # Add state and year filters if provided
                filter_clauses = []
                if state:
                    filter_clauses.append({"match": {"state": {"query": state, "operator": "and"}}})
                if year:
                    try:
                        year_int = int(year)
                        filter_clauses.append({"term": {"year": year_int}})
                    except ValueError:
                        pass

                # Wrap query with filters if any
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
                    important_words, _, _ = extract_important_words(search)
                    highlight_query = " ".join(important_words) if important_words else search

                    es_query["highlight"] = {
                        "max_analyzed_offset": 1000000,
                        "fields": {
                            "pdf_content": {
                                "fragment_size": 200,
                                "number_of_fragments": 3,
                                "pre_tags": ["<mark>"],
                                "post_tags": ["</mark>"],
                                "max_analyzed_offset": 1000000
                            },
                            "short_title": {
                                "pre_tags": ["<mark>"],
                                "post_tags": ["</mark>"]
                            }
                        },
                        "highlight_query": {
                            "multi_match": {
                                "query": highlight_query,
                                "fields": ["pdf_content", "short_title"],
                                "type": "best_fields"
                            }
                        }
                    }

                # Search Elasticsearch with state_acts index
                es_results = es.search(index="state_acts", body=es_query)

                # Extract act_ids
                elasticsearch_act_ids = [str(hit['_source']['act_id']) for hit in es_results['hits']['hits']]

                # Store highlights and scores
                highlights_dict = {}
                for hit in es_results['hits']['hits']:
                    hit_act_id = hit['_source']['act_id']
                    if 'highlight' in hit:
                        highlights_dict[hit_act_id] = hit['highlight']

                search_metadata = {
                    "total_es_results": es_results['hits']['total']['value'],
                    "took_ms": es_results['took'],
                    "highlights": highlights_dict,
                    "scores": {str(hit['_source']['act_id']): hit['_score']
                              for hit in es_results['hits']['hits']}
                }

                # If no results from Elasticsearch, return empty
                if not elasticsearch_act_ids:
                    return {
                        "data": [],
                        "pagination_info": {
                            "current_page_size": 0,
                            "has_more": False,
                            "total_count": 0,
                            "limit": limit,
                            "offset": offset
                        },
                        "search_info": {
                            "query": search,
                            "total_matches": 0,
                            "search_engine": "elasticsearch"
                        }
                    }
        except Exception as e:
            logger.warning(f"Elasticsearch state acts search failed: {e}")
            # Fall back to PostgreSQL search in short_title
            if short_title is None:
                short_title = search

    # Build PostgreSQL query
    query = select(
        StateActs.id,
        StateActs.act_id,
        StateActs.act_number,
        StateActs.short_title,
        StateActs.long_title,
        StateActs.year,
        StateActs.state,
        StateActs.enactment_date,
        StateActs.ministry,
        StateActs.department,
        StateActs.s3_pdf_url,
        StateActs.pdf_url,
    )

    filters = []

    # If Elasticsearch found act_ids, filter by them
    if elasticsearch_act_ids:
        filters.append(StateActs.act_id.in_([str(aid) for aid in elasticsearch_act_ids]))

    if state:
        filters.append(StateActs.state.ilike(f"%{state}%"))
    if act_number:
        filters.append(StateActs.act_number == act_number)
    if short_title:
        filters.append(StateActs.short_title.ilike(f"%{short_title}%"))
    if year:
        try:
            if not elasticsearch_act_ids:
                filters.append(StateActs.year == int(year))
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Invalid year format: {year}")
    if department:
        filters.append(StateActs.department.ilike(f"%{department}%"))

    if filters:
        query = query.where(and_(*filters))

    # If using Elasticsearch, maintain relevance order
    if elasticsearch_act_ids:
        fetch_limit = min(len(elasticsearch_act_ids), 100)
        query = query.limit(fetch_limit)
    else:
        query = query.order_by(StateActs.year.desc().nullslast())
        query = query.limit(limit).offset(offset)

    result = await db.execute(query)
    rows = result.all()

    # If using Elasticsearch, sort by relevance score
    if elasticsearch_act_ids and search_metadata:
        rows_with_scores = []
        for row in rows:
            act_id_val = str(row[1])
            score = search_metadata["scores"].get(act_id_val, 0)
            rows_with_scores.append((row, score))

        rows_with_scores.sort(key=lambda x: x[1], reverse=True)
        sorted_rows = [r[0] for r in rows_with_scores]

        if offset > 0:
            rows = sorted_rows[offset:offset + limit] if len(sorted_rows) > offset else []
        else:
            rows = sorted_rows[:limit] if len(sorted_rows) >= limit else sorted_rows
    elif elasticsearch_act_ids:
        if offset > 0:
            rows = list(rows)[offset:offset + limit]
        else:
            rows = list(rows)[:limit]

    # Get total count
    count_query = select(func.count()).select_from(StateActs)
    if filters:
        count_query = count_query.where(and_(*filters))
    count_result = await db.execute(count_query)
    total_count = count_result.scalar()

    if elasticsearch_act_ids and search_metadata:
        total_count = min(search_metadata["total_es_results"], len(elasticsearch_act_ids))

    data = []
    for row in rows:
        (row_id, row_act_id, row_act_number, row_short_title, row_long_title,
         row_year, row_state, row_enactment_date, row_ministry, row_department,
         row_s3_pdf_url, row_pdf_url) = row

        result_item = {
            "id": row_id,
            "act_id": row_act_id,
            "act_number": row_act_number,
            "short_title": row_short_title,
            "long_title": row_long_title,
            "year": row_year,
            "state": row_state,
            "enactment_date": str(row_enactment_date) if row_enactment_date else None,
            "ministry": row_ministry,
            "department": row_department,
            "pdf_url": row_s3_pdf_url or row_pdf_url,
        }

        # Add search metadata if available
        if elasticsearch_act_ids and search_metadata:
            if row_act_id in search_metadata["scores"]:
                result_item["relevance_score"] = search_metadata["scores"][row_act_id]
            if highlight and row_act_id in search_metadata.get("highlights", {}):
                result_item["highlights"] = search_metadata["highlights"][row_act_id]

        data.append(result_item)

    response = {
        "data": data,
        "pagination_info": {
            "current_page_size": len(data),
            "has_more": offset + limit < total_count,
            "total_count": total_count,
            "limit": limit,
            "offset": offset
        }
    }

    # Add search info if Elasticsearch was used
    if elasticsearch_act_ids and search_metadata:
        response["search_info"] = {
            "query": search,
            "total_matches": search_metadata["total_es_results"],
            "took_ms": search_metadata["took_ms"],
            "search_engine": "elasticsearch"
        }

    return response


@router.get("/state-acts/{act_id}")
async def get_state_act_by_id(
    act_id: int,
    format: str = Query("json", description="Response format: 'json' (default), 'html' (returns HTML), or 'markdown' (returns Markdown)"),
    db: AsyncSession = Depends(get_db),
):
    """
    Get a specific State Act by ID.

    Parameters:
    - act_id: The ID of the state act
    - format: Set to 'html' to get HTML representation, 'markdown' for Markdown format,
              or 'json' (default) which returns metadata.
    """
    result = await db.execute(select(StateActs).where(StateActs.id == act_id))
    act = result.scalar_one_or_none()

    if not act:
        raise HTTPException(status_code=404, detail="Act not found")

    # Get PDF URL - generate on the fly if not stored
    pdf_url = act.s3_pdf_url or act.pdf_url or generate_state_act_pdf_url(
        state=act.state,
        year=str(act.year) if act.year else None,
        act_number=str(act.act_number) if act.act_number else None,
        short_title=act.short_title
    )

    # If HTML or Markdown format is requested
    if format in ("html", "markdown"):
        if format == "markdown":
            # Try to get pre-rendered markdown from S3 first
            markdown_url = generate_state_act_markdown_url(
                state=act.state,
                year=str(act.year) if act.year else None,
                act_number=str(act.act_number) if act.act_number else None,
                short_title=act.short_title
            )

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
                                    return Response(content=markdown_content, media_type="text/markdown")
                    except Exception:
                        pass  # Fall back to PDF conversion

            # Fall back to PDF conversion if S3 markdown not available
            if not pdf_url:
                raise HTTPException(status_code=404, detail="PDF not available for this act")
            try:
                markdown_content = await pdf_url_to_markdown(pdf_url)
                return Response(content=markdown_content, media_type="text/markdown")
            except Exception as e:
                raise HTTPException(
                    status_code=500,
                    detail=f"Failed to convert PDF to Markdown: {str(e)}"
                )
        else:  # format == "html"
            if not pdf_url:
                raise HTTPException(status_code=404, detail="PDF not available for this act")
            try:
                html_content = await pdf_url_to_html(pdf_url)
                return HTMLResponse(content=html_content)
            except Exception as e:
                raise HTTPException(
                    status_code=500,
                    detail=f"Failed to convert PDF to HTML: {str(e)}"
                )

    # Generate PDF URL on the fly for response
    generated_pdf_url = generate_state_act_pdf_url(
        state=act.state,
        year=str(act.year) if act.year else None,
        act_number=str(act.act_number) if act.act_number else None,
        short_title=act.short_title
    )

    # Generate markdown URL on the fly for response
    markdown_url = generate_state_act_markdown_url(
        state=act.state,
        year=str(act.year) if act.year else None,
        act_number=str(act.act_number) if act.act_number else None,
        short_title=act.short_title
    )

    # Default: Return JSON response with metadata
    return {
        "id": act.id,
        "act_id": act.act_id,
        "ref_act_id": act.ref_act_id,
        "act_number": act.act_number,
        "short_title": act.short_title,
        "long_title": act.long_title,
        "year": act.year,
        "state": act.state,
        "enactment_date": str(act.enactment_date) if act.enactment_date else None,
        "enforcement_date": act.enforcement_date,
        "ministry": act.ministry,
        "department": act.department,
        "act_type": act.act_type,
        "location": act.location,
        "pdf_url": pdf_url or generated_pdf_url,
        "pdf_urls": act.pdf_urls,
        "s3_pdf_url": act.s3_pdf_url or generated_pdf_url,
        "s3_markdown_url": markdown_url,
        "s3_metadata_url": act.s3_metadata_url,
        "source": act.source,
    }


# Alias endpoint with underscore for frontend compatibility
@router.get("/state_acts/{act_id}")
async def get_state_act_by_id_alias(
    act_id: int,
    format: str = Query("json", description="Response format: 'json', 'html', or 'markdown'"),
    db: AsyncSession = Depends(get_db),
):
    """Alias for /state-acts/{act_id} with underscore for frontend compatibility."""
    return await get_state_act_by_id(act_id=act_id, format=format, db=db)


@router.get("/states")
async def get_states(db: AsyncSession = Depends(get_db)):
    """Get list of unique states from State Acts."""
    result = await db.execute(
        select(StateActs.state)
        .distinct()
        .where(StateActs.state.isnot(None))
        .order_by(StateActs.state)
    )
    states = [row[0] for row in result.fetchall()]

    return {"total": len(states), "states": states}


@router.get("/ministries")
async def get_ministries(db: AsyncSession = Depends(get_db)):
    """Get list of unique ministries from Central Acts."""
    result = await db.execute(
        select(CentralActs.ministry)
        .distinct()
        .where(CentralActs.ministry.isnot(None))
        .order_by(CentralActs.ministry)
    )
    ministries = [row[0] for row in result.fetchall()]

    return {"total": len(ministries), "ministries": ministries}


@router.get("/search")
async def search_acts_elasticsearch(
    q: str = Query(..., description="Search query (searches in act titles and full PDF content)"),
    size: int = Query(10, ge=1, le=100, description="Number of results to return"),
    year_from: Optional[int] = Query(None, description="Filter: acts from this year onwards"),
    year_to: Optional[int] = Query(None, description="Filter: acts up to this year"),
    highlight: bool = Query(True, description="Include highlighted text snippets"),
    db: AsyncSession = Depends(get_db),
):
    """
    Search Central Acts using Elasticsearch (full-text search)

    This endpoint:
    1. Searches Elasticsearch for fast, ranked full-text search
    2. Links results with PostgreSQL for complete metadata
    3. Returns enriched results with both search data and database metadata

    **Features:**
    - Fast full-text search across all acts
    - Searches in: titles, full PDF content, ministry, department
    - Relevance ranking (most relevant first)
    - Highlights matching text
    - Complete PostgreSQL metadata included

    **Example queries:**
    - "Section 302" - Find acts mentioning Section 302
    - "Gujarat High Court" - Find acts mentioning Gujarat High Court
    - "consumer protection" - Find consumer protection acts
    - "punishment for murder" - Semantic search for related concepts
    """
    try:
        es = get_elasticsearch_client()

        if not es.ping():
            raise HTTPException(
                status_code=503,
                detail="Elasticsearch is not available. Please ensure Elasticsearch is running."
            )

        # Build improved Elasticsearch query with phrase matching
        es_query = build_improved_elasticsearch_query(q, size=size)

        # Add year filter if provided
        if year_from or year_to:
            year_filter = {}
            if year_from:
                year_filter["gte"] = year_from
            if year_to:
                year_filter["lte"] = year_to

            # Wrap existing query in bool with filter
            original_query = es_query["query"]
            es_query["query"] = {
                "bool": {
                    "must": [original_query],
                    "filter": [{"range": {"year": year_filter}}]
                }
            }

        # Add highlighting if requested
        if highlight:
            important_words, _, _ = extract_important_words(q)
            highlight_query = " ".join(important_words) if important_words else q

            es_query["highlight"] = {
                "fields": {
                    "content": {
                        "fragment_size": 200,
                        "number_of_fragments": 3,
                        "pre_tags": ["<mark>"],
                        "post_tags": ["</mark>"],
                        "require_field_match": False
                    },
                    "short_title": {
                        "pre_tags": ["<mark>"],
                        "post_tags": ["</mark>"]
                    }
                },
                "highlight_query": {
                    "multi_match": {
                        "query": highlight_query,
                        "fields": ["content", "short_title"],
                        "type": "best_fields"
                    }
                }
            }

        # For acts, limit _source fields to keep payloads small
        es_query["_source"] = ["act_id", "short_title", "year", "act_number", "ministry", "department"]

        # Search Elasticsearch
        es_results = es.search(index=ES_INDEX_NAME, body=es_query)

        # Enrich with PostgreSQL metadata
        enriched_results = []
        for hit in es_results['hits']['hits']:
            es_data = hit['_source']
            act_id = es_data.get('act_id')

            # Fetch PostgreSQL metadata
            pg_metadata = await get_postgres_metadata_for_act(act_id, db)

            # Build result
            result = {
                "score": hit['_score'],
                "act_id": act_id,
                "short_title": pg_metadata['short_title'] if pg_metadata else es_data.get('short_title'),
                "year": pg_metadata['year'] if pg_metadata else es_data.get('year'),
                "act_number": pg_metadata['act_number'] if pg_metadata else es_data.get('act_number'),
                "ministry": pg_metadata['ministry'] if pg_metadata else es_data.get('ministry'),
                "department": pg_metadata['department'] if pg_metadata else es_data.get('department'),
                "enactment_date": pg_metadata['enactment_date'] if pg_metadata else None,
                "pdf_url": pg_metadata['pdf_url'] if pg_metadata else None,
                "postgres_id": pg_metadata['postgres_id'] if pg_metadata else None,
            }

            # Add highlights if available
            if highlight and 'highlight' in hit:
                result["highlights"] = hit['highlight']

            enriched_results.append(result)

        return {
            "query": q,
            "total": es_results['hits']['total']['value'],
            "took_ms": es_results['took'],
            "results": enriched_results,
            "filters": {
                "year_from": year_from,
                "year_to": year_to
            }
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Search failed: {str(e)}"
        )
