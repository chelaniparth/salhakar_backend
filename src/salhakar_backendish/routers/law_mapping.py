"""Law Mapping routes - BNS/IPC, BSA/IEA, BNSS/CrPC mappings with Elasticsearch search."""

import logging
from datetime import datetime
from typing import Optional, List

from fastapi import APIRouter, Depends, HTTPException, Query, Body
from sqlalchemy import select, func, and_, or_, update
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.database import get_db
from ..models import BnsIpcEnhanced, BsaIeaEnhanced, BnssCrpcEnhanced
from ..services.search_utils import (
    get_elasticsearch_client,
    build_improved_elasticsearch_query,
    build_highlight_config,
    extract_important_words,
    LAW_MAPPINGS_INDEX_BNS_IPC,
    LAW_MAPPINGS_INDEX_BSA_IEA,
    LAW_MAPPINGS_INDEX_BNSS_CRPC,
)
from ..services.llm import (
    get_llm_agent_client,
    chunk_text,
    LAW_MAPPING_SUMMARY_PROMPT,
)
from ..schemas.search import LawMappingSummaryRequest, LawMappingSummaryResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/law_mapping", tags=["Law Mappings"])


def _get_mapping_config(mapping_type: str):
    """Get mapping model and field configuration based on mapping type."""
    if mapping_type == "bsa_iea":
        return {
            "model": BsaIeaEnhanced,
            "source_field": "bsa_section",
            "target_field": "iea_section",
            "es_index": LAW_MAPPINGS_INDEX_BSA_IEA,
            "section_fields": ["bsa_section^4", "iea_section^4"],
        }
    elif mapping_type == "bns_ipc":
        return {
            "model": BnsIpcEnhanced,
            "source_field": "bns_section",
            "target_field": "ipc_section",
            "es_index": LAW_MAPPINGS_INDEX_BNS_IPC,
            "section_fields": ["bns_section^4", "ipc_section^4"],
        }
    elif mapping_type == "bnss_crpc":
        return {
            "model": BnssCrpcEnhanced,
            "source_field": "bnss_section",
            "target_field": "crpc_section",
            "es_index": LAW_MAPPINGS_INDEX_BNSS_CRPC,
            "section_fields": ["bnss_section^4", "crpc_section^4"],
        }
    else:
        raise HTTPException(
            status_code=400,
            detail="Invalid mapping_type. Must be 'bsa_iea', 'bns_ipc', or 'bnss_crpc'"
        )


@router.get("")
async def get_law_mapping(
    db: AsyncSession = Depends(get_db),
    mapping_type: str = Query(..., description="Type of mapping: 'bsa_iea', 'bns_ipc', or 'bnss_crpc'"),
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    section: Optional[str] = Query(None, description="Filter by section (e.g., '1', '2(1)', etc.)"),
    subject: Optional[str] = Query(None, description="Filter by subject keywords"),
    source_section: Optional[str] = Query(None, description="Filter by source law section"),
    target_section: Optional[str] = Query(None, description="Filter by target law section"),
    search: Optional[str] = Query(None, description="Full-text search across subject, summary, and text content (uses Elasticsearch)"),
    highlight: bool = Query(False, description="Include search highlights (only when 'search' is used)")
):
    """
    Get law mapping data with hybrid search capabilities.

    **Two search modes:**
    1. **Full-text search** (with 'search' param): Uses Elasticsearch for fast, ranked full-text search
       - Searches across subject, summary, section text, and all content
       - Supports fuzzy matching and relevance scoring
    2. **Traditional filtering** (no 'search' param): Uses PostgreSQL for exact/metadata filtering
       - Fast for section numbers, exact subject matches

    Supports filtering by section, subject, and source/target sections in both modes.
    """
    try:
        config = _get_mapping_config(mapping_type)
        MappingModel = config["model"]
        source_field = config["source_field"]
        target_field = config["target_field"]
        es_index = config["es_index"]
        section_fields = config["section_fields"]

        elasticsearch_mapping_ids = None
        search_metadata = None

        if search:
            # Use Elasticsearch for full-text search
            try:
                es = get_elasticsearch_client()

                if es.ping():
                    # Build search fields
                    search_fields = section_fields + ["searchable_text^3", "subject^2", "summary"]
                    es_query = build_improved_elasticsearch_query(
                        search,
                        fields=search_fields,
                        size=min(limit * 3, 300)
                    )

                    # Build filters
                    final_must_clauses = []
                    final_should_clauses = es_query["query"]["bool"]["should"]

                    # Section filters
                    if section:
                        section_filters = [
                            {"wildcard": {source_field: f"*{section}*"}},
                            {"wildcard": {target_field: f"*{section}*"}}
                        ]
                        final_must_clauses.append({"bool": {"should": section_filters}})

                    if source_section:
                        final_must_clauses.append({"wildcard": {source_field: f"*{source_section}*"}})

                    if target_section:
                        final_must_clauses.append({"wildcard": {target_field: f"*{target_section}*"}})

                    if subject:
                        final_must_clauses.append({"match": {"subject": subject}})

                    # Always filter by mapping type
                    final_must_clauses.append({"term": {"mapping_type": mapping_type}})

                    # Update query with filters
                    es_query["query"]["bool"] = {
                        "must": final_must_clauses,
                        "should": final_should_clauses,
                        "minimum_should_match": 1
                    }

                    # Add highlighting
                    if highlight:
                        important_words, _, _ = extract_important_words(search)
                        highlight_query = " ".join(important_words) if important_words else search

                        highlight_fields = {
                            "searchable_text": {
                                "fragment_size": 200,
                                "number_of_fragments": 3,
                                "pre_tags": ["<mark>"],
                                "post_tags": ["</mark>"],
                                "max_analyzed_offset": 1000000
                            },
                            "subject": {"pre_tags": ["<mark>"], "post_tags": ["</mark>"]},
                            "summary": {
                                "fragment_size": 200,
                                "number_of_fragments": 2,
                                "pre_tags": ["<mark>"],
                                "post_tags": ["</mark>"]
                            },
                            source_field: {"pre_tags": ["<mark>"], "post_tags": ["</mark>"]},
                            target_field: {"pre_tags": ["<mark>"], "post_tags": ["</mark>"]},
                        }

                        # Add text_exact fields
                        source_text_field = source_field.replace("_section", "_text_exact")
                        target_text_field = target_field.replace("_section", "_text_exact")
                        highlight_fields[source_text_field] = {
                            "fragment_size": 200,
                            "number_of_fragments": 2,
                            "pre_tags": ["<mark>"],
                            "post_tags": ["</mark>"]
                        }
                        highlight_fields[target_text_field] = {
                            "fragment_size": 200,
                            "number_of_fragments": 2,
                            "pre_tags": ["<mark>"],
                            "post_tags": ["</mark>"]
                        }

                        highlight_query_fields = [
                            "searchable_text", "subject", "summary",
                            source_field, target_field, source_text_field, target_text_field
                        ]

                        es_query["highlight"] = {
                            "max_analyzed_offset": 1000000,
                            "fields": highlight_fields,
                            "highlight_query": {
                                "multi_match": {
                                    "query": highlight_query,
                                    "fields": highlight_query_fields,
                                    "type": "best_fields"
                                }
                            }
                        }

                    # Execute search
                    es_query["size"] = min(limit + offset + 100, 1000)
                    es_results = es.search(index=es_index, body=es_query)
                    all_es_ids = [int(hit['_source']['id']) for hit in es_results['hits']['hits']]

                    # Store highlights
                    highlights_dict = {}
                    if highlight:
                        for hit in es_results['hits']['hits']:
                            hit_id = hit['_source']['id']
                            if 'highlight' in hit:
                                highlights_dict[hit_id] = hit['highlight']

                    search_metadata = {
                        "total_es_results": es_results['hits']['total']['value'],
                        "search_engine": "elasticsearch",
                        "es_took_ms": es_results.get('took', 0),
                        "highlights": highlights_dict if highlight else None
                    }

                    if not all_es_ids:
                        return {
                            "data": [],
                            "pagination": {
                                "total_count": 0,
                                "limit": limit,
                                "offset": offset,
                                "has_more": False
                            },
                            "mapping_type": mapping_type,
                            "filters_applied": {
                                "section": section,
                                "subject": subject,
                                "source_section": source_section,
                                "target_section": target_section,
                                "search": search
                            },
                            "search_metadata": search_metadata
                        }

                    # Apply pagination to ES results
                    elasticsearch_mapping_ids = all_es_ids[offset:offset + limit]

            except Exception as e:
                print(f"⚠️ Elasticsearch search failed: {e}, falling back to PostgreSQL")

        # Build PostgreSQL query
        query = select(MappingModel)
        filters = []

        if section and not elasticsearch_mapping_ids:
            filters.append(
                or_(
                    getattr(MappingModel, source_field).ilike(f"%{section}%"),
                    getattr(MappingModel, target_field).ilike(f"%{section}%")
                )
            )

        if subject and not elasticsearch_mapping_ids:
            filters.append(MappingModel.subject.ilike(f"%{subject}%"))

        if source_section and not elasticsearch_mapping_ids:
            filters.append(getattr(MappingModel, source_field).ilike(f"%{source_section}%"))

        if target_section and not elasticsearch_mapping_ids:
            filters.append(getattr(MappingModel, target_field).ilike(f"%{target_section}%"))

        if elasticsearch_mapping_ids:
            filters.append(MappingModel.id.in_(elasticsearch_mapping_ids))

        if filters:
            query = query.where(and_(*filters))

        query = query.offset(offset).limit(limit)
        result = await db.execute(query)
        mappings = result.scalars().all()

        # Get total count
        if elasticsearch_mapping_ids:
            total_count = min(search_metadata["total_es_results"], len(elasticsearch_mapping_ids))
        else:
            count_query = select(func.count()).select_from(MappingModel)
            if filters:
                count_query = count_query.where(and_(*filters))
            count_result = await db.execute(count_query)
            total_count = count_result.scalar()

        # Build response data
        data = []
        for mapping in mappings:
            if mapping_type == "bnss_crpc":
                mapping_data = {
                    "id": mapping.id,
                    "bnss_section": mapping.bnss_section,
                    "crpc_section": mapping.crpc_section,
                    "subject": mapping.subject,
                    "summary": mapping.summary,
                    "bnss_text_exact": mapping.bnss_text_exact,
                    "crpc_text_exact": mapping.crpc_text_exact,
                    "ai_summary": mapping.ai_summary,
                }
            elif mapping_type == "bns_ipc":
                mapping_data = {
                    "id": mapping.id,
                    "bns_section": mapping.bns_section,
                    "ipc_section": mapping.ipc_section,
                    "subject": mapping.subject,
                    "summary": mapping.summary,
                    "bns_text_exact": mapping.bns_text_exact,
                    "ipc_text_exact": mapping.ipc_text_exact,
                    "ai_summary": mapping.ai_summary,
                }
            elif mapping_type == "bsa_iea":
                mapping_data = {
                    "id": mapping.id,
                    "bsa_section": mapping.bsa_section,
                    "iea_section": mapping.iea_section,
                    "subject": mapping.subject,
                    "summary": mapping.summary,
                    "bsa_text_exact": mapping.bsa_text_exact,
                    "iea_text_exact": mapping.iea_text_exact,
                    "ai_summary": mapping.ai_summary,
                }

            # Add highlights
            if (highlight and search_metadata and search_metadata.get("highlights")
                    and mapping.id in search_metadata["highlights"]):
                mapping_data["highlights"] = search_metadata["highlights"][mapping.id]

            data.append(mapping_data)

        return {
            "data": data,
            "pagination": {
                "total_count": total_count,
                "limit": limit,
                "offset": offset,
                "has_more": offset + limit < total_count
            },
            "mapping_type": mapping_type,
            "filters_applied": {
                "section": section,
                "subject": subject,
                "source_section": source_section,
                "target_section": target_section,
                "search": search
            },
            "search_metadata": search_metadata
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{mapping_id}")
async def get_law_mapping_by_id(
    mapping_id: int,
    mapping_type: str = Query(..., description="Type of mapping: 'bsa_iea', 'bns_ipc', or 'bnss_crpc'"),
    db: AsyncSession = Depends(get_db),
):
    """Get a specific law mapping by ID."""
    config = _get_mapping_config(mapping_type)
    MappingModel = config["model"]

    result = await db.execute(select(MappingModel).where(MappingModel.id == mapping_id))
    mapping = result.scalar_one_or_none()

    if not mapping:
        raise HTTPException(status_code=404, detail="Law mapping not found")

    if mapping_type == "bnss_crpc":
        return {
            "id": mapping.id,
            "bnss_section": mapping.bnss_section,
            "crpc_section": mapping.crpc_section,
            "subject": mapping.subject,
            "summary": mapping.summary,
            "bnss_text_exact": mapping.bnss_text_exact,
            "crpc_text_exact": mapping.crpc_text_exact,
            "ai_summary": mapping.ai_summary,
        }
    elif mapping_type == "bns_ipc":
        return {
            "id": mapping.id,
            "bns_section": mapping.bns_section,
            "ipc_section": mapping.ipc_section,
            "subject": mapping.subject,
            "summary": mapping.summary,
            "bns_text_exact": mapping.bns_text_exact,
            "ipc_text_exact": mapping.ipc_text_exact,
            "ai_summary": mapping.ai_summary,
        }
    elif mapping_type == "bsa_iea":
        return {
            "id": mapping.id,
            "bsa_section": mapping.bsa_section,
            "iea_section": mapping.iea_section,
            "subject": mapping.subject,
            "summary": mapping.summary,
            "bsa_text_exact": mapping.bsa_text_exact,
            "iea_text_exact": mapping.iea_text_exact,
            "ai_summary": mapping.ai_summary,
        }


@router.post(
    "/{mapping_id}/summary",
    response_model=LawMappingSummaryResponse,
    responses={
        404: {"description": "Law mapping not found"},
        502: {"description": "Failed to generate summary via LLM Agent"},
    },
)
async def summarize_law_mapping(
    mapping_id: int,
    mapping_type: str = Query(..., description="Type of mapping: 'bsa_iea', 'bns_ipc', or 'bnss_crpc'"),
    payload: Optional[LawMappingSummaryRequest] = Body(None),
    db: AsyncSession = Depends(get_db),
):
    """
    Generate a concise AI-powered summary for a specific law mapping.

    The endpoint fetches all metadata (sections, subject, summary, text content) from the mapping
    and asks the LLM agent to produce a comprehensive summary that explains
    the relationship between the source and target law sections.
    """
    llm_agent_client = get_llm_agent_client()
    if llm_agent_client is None:
        raise HTTPException(
            status_code=500,
            detail="LLM Agent client is not available: ensure LLM_AGENT_API_KEY is configured.",
        )

    request_data = payload or LawMappingSummaryRequest()
    chunk_limit = max(2000, min(request_data.max_chars_per_chunk, 60000))

    # Choose the appropriate mapping model based on mapping_type
    if mapping_type == "bsa_iea":
        MappingModel = BsaIeaEnhanced
        source_field = "bsa_section"
        target_field = "iea_section"
        source_text_field = "bsa_text_exact"
        target_text_field = "iea_text_exact"
    elif mapping_type == "bns_ipc":
        MappingModel = BnsIpcEnhanced
        source_field = "bns_section"
        target_field = "ipc_section"
        source_text_field = "bns_text_exact"
        target_text_field = "ipc_text_exact"
    elif mapping_type == "bnss_crpc":
        MappingModel = BnssCrpcEnhanced
        source_field = "bnss_section"
        target_field = "crpc_section"
        source_text_field = "bnss_text_exact"
        target_text_field = "crpc_text_exact"
    else:
        raise HTTPException(
            status_code=400,
            detail="Invalid mapping_type. Must be 'bsa_iea', 'bns_ipc', or 'bnss_crpc'"
        )

    # Query the mapping record (try with ai_summary, fallback without)
    ai_summary = None
    try:
        query = select(
            MappingModel.id,
            getattr(MappingModel, source_field),
            getattr(MappingModel, target_field),
            MappingModel.subject,
            MappingModel.summary,
            getattr(MappingModel, source_text_field),
            getattr(MappingModel, target_text_field),
            MappingModel.ai_summary,
        ).where(MappingModel.id == mapping_id)

        result = await db.execute(query)
        row = result.first()
        if not row:
            raise HTTPException(status_code=404, detail="Law mapping not found")

        (
            _id,
            source_section,
            target_section,
            subject,
            existing_summary,
            source_text,
            target_text,
            ai_summary,
        ) = row

        # Check if we have a cached summary
        if ai_summary and isinstance(ai_summary, dict) and 'summary' in ai_summary:
            # Return cached summary if focus matches (or no focus was requested)
            cached_focus = ai_summary.get('focus')
            if (not request_data.focus and not cached_focus) or (request_data.focus == cached_focus):
                return LawMappingSummaryResponse(
                    success=True,
                    mapping_id=mapping_id,
                    mapping_type=mapping_type,
                    source_section=source_section,
                    target_section=target_section,
                    subject=subject,
                    summary=ai_summary['summary'],
                    model=f"{ai_summary.get('model', 'unknown')} (cached)",
                )
    except HTTPException:
        raise
    except Exception as e:
        # If ai_summary column doesn't exist, query without it
        if "ai_summary" in str(e):
            query = select(
                MappingModel.id,
                getattr(MappingModel, source_field),
                getattr(MappingModel, target_field),
                MappingModel.subject,
                MappingModel.summary,
                getattr(MappingModel, source_text_field),
                getattr(MappingModel, target_text_field),
            ).where(MappingModel.id == mapping_id)

            result = await db.execute(query)
            row = result.first()
            if not row:
                raise HTTPException(status_code=404, detail="Law mapping not found")

            (
                _id,
                source_section,
                target_section,
                subject,
                existing_summary,
                source_text,
                target_text,
            ) = row

            ai_summary = None  # No cached summary available
        else:
            raise  # Re-raise if it's a different error

    # Build comprehensive text content for summarization
    content_parts = []

    # Add section information
    if source_section:
        content_parts.append(f"Source Section ({source_field.replace('_', ' ').upper()}): {source_section}")
    if target_section:
        content_parts.append(f"Target Section ({target_field.replace('_', ' ').upper()}): {target_section}")

    # Add subject
    if subject:
        content_parts.append(f"\nSubject: {subject}")

    # Add existing summary if available
    if existing_summary:
        content_parts.append(f"\nExisting Summary: {existing_summary}")

    # Add source text
    if source_text:
        content_parts.append(f"\nSource Law Text:\n{source_text}")

    # Add target text
    if target_text:
        content_parts.append(f"\nTarget Law Text:\n{target_text}")

    mapping_text = "\n".join(content_parts).strip()
    if not mapping_text:
        raise HTTPException(
            status_code=502,
            detail="No content available for summarization.",
        )

    # Chunk the text if needed
    text_chunks = chunk_text(mapping_text, chunk_limit)
    focus_instruction = ""
    if request_data.focus:
        focus_instruction = f"\nFocus specifically on: {request_data.focus.strip()}."

    def _build_chunk_prompt(chunk: str, idx: int, total: int) -> str:
        return (
            f"{LAW_MAPPING_SUMMARY_PROMPT}{focus_instruction}\n\n"
            f"Segment {idx} of {total} from the law mapping below. "
            "Provide 3-5 concise bullet points capturing key legal concepts, differences, similarities, "
            "and practical implications mentioned in this segment. "
            "Do not repeat bullet points across segments and avoid speculation.\n\n"
            f"Law mapping segment:\n```markdown\n{chunk}\n```"
        )

    try:
        if len(text_chunks) == 1:
            response = llm_agent_client.chat.completions.create(
                model="gpt-oss-120b",
                messages=[
                    {
                        "role": "user",
                        "content": f"{LAW_MAPPING_SUMMARY_PROMPT}{focus_instruction}\n\n"
                        "Summarize the following law mapping in 5-7 concise Markdown bullet points.\n\n"
                        f"Law mapping data:\n```markdown\n{text_chunks[0]}\n```"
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
                f"{LAW_MAPPING_SUMMARY_PROMPT}{focus_instruction}\n\n"
                "Combine the following segment summaries into a single cohesive overall summary of the entire law mapping. "
                "Remove duplicate points, ensure logical flow, and keep the final answer within 6-8 bullet points.\n\n"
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
        logger.exception("LLM Agent summarization failed for law mapping %s", mapping_id)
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
        "generated_at": datetime.utcnow().isoformat(),
        "chunk_count": len(text_chunks)
    }

    # Store the summary in the database for future caching (only if ai_summary column exists)
    try:
        await db.execute(
            update(MappingModel)
            .where(MappingModel.id == mapping_id)
            .values(ai_summary=summary_data)
        )
        await db.commit()
    except Exception as e:
        # Log the error but don't fail the request - user still gets the summary
        logger.warning(f"Failed to cache summary for law mapping {mapping_id}: {e}")

    return LawMappingSummaryResponse(
        success=True,
        mapping_id=mapping_id,
        mapping_type=mapping_type,
        source_section=source_section,
        target_section=target_section,
        subject=subject,
        summary=final_summary.strip(),
        model=model_name,
    )
