"""
AI-Powered Elasticsearch Query Builder.

This module uses LLM to generate complex Elasticsearch queries from natural language,
enabling advanced boolean logic, field boosting, date filtering, and more.

Replaces the simple keyword-based BM25 search with intelligent query construction.
"""

import json
import logging
import re
from datetime import datetime, timedelta
from typing import Any, Dict, List, Literal, Optional

from elasticsearch import Elasticsearch
from langchain_groq import ChatGroq
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate

from ..core.config import settings

logger = logging.getLogger(__name__)

# =============================================================================
# CONFIGURATION
# =============================================================================

TargetIndex = Literal["high_court", "supreme_court", "central_acts"]

# Index-specific field configurations (actual fields from ES mappings)
INDEX_FIELD_CONFIG = {
    "indian_judgments": {
        "text_fields": ["title", "pdf_text", "court_name", "judge"],
        "keyword_fields": ["bench", "cnr", "court_code"],
        "date_field": "decision_date",
        "id_field": "id",
        "default_boosts": {
            "title": 3.0,
            "pdf_text": 2.0,
            "court_name": 2.0,
            "judge": 1.5,
        },
    },
    "supreme_court_judgments": {
        "text_fields": ["title", "pdf_text", "description", "petitioner", "respondent", "judge", "court", "citation", "cnr"],
        "keyword_fields": ["case_id"],
        "date_field": "decision_date",
        "year_field": "year",
        "id_field": "id",
        "default_boosts": {
            "title": 3.0,
            "pdf_text": 2.0,
            "description": 2.0,
            "petitioner": 1.5,
            "respondent": 1.5,
            "judge": 2.0,
            "citation": 2.5,
        },
    },
    "central_acts": {
        "text_fields": ["content", "short_title", "long_title"],
        "keyword_fields": ["act_id", "act_number", "department", "ministry"],
        "date_field": "enactment_date",
        "year_field": "year",
        "id_field": "act_id",
        "default_boosts": {
            "short_title": 4.0,
            "long_title": 2.0,
            "content": 1.5,
        },
    },
}

INDEX_MAP = {
    "high_court": "indian_judgments",
    "supreme_court": "supreme_court_judgments",
    "central_acts": "central_acts",
}

FRONTEND_BASE_URL = "https://salhakar-original-git-main-captain0731s-projects.vercel.app"

# =============================================================================
# LLM CONFIGURATION
# =============================================================================

def get_query_builder_llm():
    """Get LLM for query building - using fast, accurate model."""
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,  # Deterministic for consistent query generation
        groq_api_key=settings.groq_api_key,
        max_tokens=2000,
    )


# =============================================================================
# QUERY BUILDER PROMPT
# =============================================================================

QUERY_BUILDER_PROMPT = ChatPromptTemplate.from_template(
    '''You are an expert Elasticsearch query builder for Indian legal search.

Your task: Convert the user's natural language query into a precise Elasticsearch query JSON.

## Available Index: {index_name}

## Available Fields:
{field_info}

## Today's Date: {today_date}

## Query Capabilities You Can Use:

### 1. Bool Query Structure
```json
{{
  "bool": {{
    "must": [],      // AND - all must match, affects score
    "should": [],    // OR - optional, boosts score
    "must_not": [],  // NOT - excludes matches
    "filter": []     // AND - must match, NO scoring (use for dates!)
  }}
}}
```

### 2. Match Queries
- `{{"match": {{"field": {{"query": "text", "boost": 2.0}}}}}}`
- `{{"match_phrase": {{"field": "exact phrase"}}}}`
- `{{"multi_match": {{"query": "text", "fields": ["f1^2", "f2"], "type": "best_fields"}}}}`

### 3. Fuzziness (typo tolerance)
- `{{"match": {{"field": {{"query": "text", "fuzziness": "AUTO"}}}}}}`

### 4. Date Ranges (ALWAYS use in "filter", not "must")
- `{{"range": {{"decision_date": {{"gte": "2020-01-01", "lte": "2024-12-31"}}}}}}`
- Relative: "now-1y" (1 year ago), "now-6M" (6 months ago)

### 5. Boosting
- Field boost: `"title^3"` means title is 3x more important
- Query boost: `{{"match": {{"field": {{"query": "x", "boost": 2.0}}}}}}`

### 6. Minimum Should Match
- In bool.should: `"minimum_should_match": 1` means at least 1 should clause must match

## User Query: "{user_query}"

## Instructions:
1. Analyze the user's intent carefully
2. Identify entities: courts, judges, dates, legal terms, case types
3. Use OR logic (should) when user mentions alternatives (e.g., "Bombay or Delhi")
4. Use AND logic (must) for required conditions
5. Use must_not for exclusions ("but not", "excluding", "except")
6. ALWAYS put date/year filters in "filter", not "must"
7. Boost fields based on what user is searching for:
   - Searching for judge? Boost judge field
   - Searching for case name? Boost title field
   - Searching for legal concept? Boost pdf_text/content
8. Add appropriate fuzziness for names (judges, parties)
9. Detect time expressions:
   - "recent", "latest", "last year" → date filter + sort desc
   - "2020-2023" → date range filter
   - "landmark", "old" → sort asc

## Output Format:
Return ONLY a valid JSON object with this structure:
{{
  "query": {{ /* the bool query */ }},
  "sort": [ /* sorting criteria */ ],
  "size": 20,
  "highlight": {{
    "fields": {{
      "pdf_text": {{"fragment_size": 200, "number_of_fragments": 3}},
      "title": {{}}
    }}
  }},
  "_source": true,
  "explanation": "Brief explanation of query logic"
}}

Generate the Elasticsearch query JSON:'''
)


# =============================================================================
# ELASTICSEARCH CLIENTS
# =============================================================================

_judgments_client: Optional[Elasticsearch] = None
_acts_client: Optional[Elasticsearch] = None


def get_judgments_client() -> Elasticsearch:
    """Get ES client for judgments (port 9200)."""
    global _judgments_client
    if _judgments_client is None:
        _judgments_client = Elasticsearch(
            hosts=[settings.judgments_elasticsearch_url],
            basic_auth=(settings.judgments_elasticsearch_user, settings.judgments_elasticsearch_password),
            verify_certs=False,
            ssl_show_warn=False,
            request_timeout=30,
        )
    return _judgments_client


def get_acts_client() -> Elasticsearch:
    """Get ES client for acts/supreme court (port 9201)."""
    global _acts_client
    if _acts_client is None:
        _acts_client = Elasticsearch(
            hosts=[settings.elasticsearch_url],
            basic_auth=(settings.elasticsearch_user, settings.elasticsearch_password),
            verify_certs=False,
            ssl_show_warn=False,
            request_timeout=30,
        )
    return _acts_client


def get_client_for_index(target_index: TargetIndex) -> tuple[Elasticsearch, str]:
    """Get appropriate ES client and index name."""
    index_name = INDEX_MAP[target_index]
    if target_index == "high_court":
        return get_judgments_client(), index_name
    else:
        return get_acts_client(), index_name


# =============================================================================
# QUERY BUILDER CLASS
# =============================================================================

class AIQueryBuilder:
    """
    AI-powered Elasticsearch query builder.

    Converts natural language to complex ES queries with:
    - Boolean logic (AND, OR, NOT)
    - Dynamic field boosting
    - Date range filtering
    - Fuzzy matching
    - Smart sorting
    """

    def __init__(self):
        self.llm = get_query_builder_llm()
        self.chain = QUERY_BUILDER_PROMPT | self.llm | JsonOutputParser()

    def _get_field_info(self, index_name: str) -> str:
        """Generate field documentation for the prompt."""
        config = INDEX_FIELD_CONFIG.get(index_name, {})

        lines = []
        lines.append("### Text Fields (searchable with full-text):")
        for field in config.get("text_fields", []):
            boost = config.get("default_boosts", {}).get(field, 1.0)
            lines.append(f"  - {field} (default boost: {boost})")

        lines.append("\n### Keyword Fields (exact match only):")
        for field in config.get("keyword_fields", []):
            lines.append(f"  - {field}")

        date_field = config.get("date_field")
        if date_field:
            lines.append(f"\n### Date Field: {date_field} (format: YYYY-MM-DD)")

        year_field = config.get("year_field")
        if year_field:
            lines.append(f"### Year Field: {year_field} (integer)")

        return "\n".join(lines)

    def _validate_query(self, query: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and sanitize the generated ES query."""
        # Ensure required structure
        if "query" not in query:
            query["query"] = {"match_all": {}}

        # Ensure size is reasonable
        if "size" not in query or query["size"] > 100:
            query["size"] = 20

        # Ensure _source is included
        if "_source" not in query:
            query["_source"] = True

        # Remove explanation before sending to ES
        explanation = query.pop("explanation", None)

        return query, explanation

    def _extract_json_from_response(self, response: Any) -> Dict[str, Any]:
        """Extract JSON from LLM response, handling various formats."""
        if isinstance(response, dict):
            return response

        # If string, try to parse
        if isinstance(response, str):
            # Remove markdown code blocks if present
            response = re.sub(r'^```json?\s*', '', response.strip())
            response = re.sub(r'\s*```$', '', response)
            return json.loads(response)

        raise ValueError(f"Unexpected response type: {type(response)}")

    async def build_query(
        self,
        user_query: str,
        target_index: TargetIndex = "high_court",
    ) -> Dict[str, Any]:
        """
        Build an ES query from natural language.

        Args:
            user_query: Natural language search query
            target_index: Target index (high_court, supreme_court, central_acts)

        Returns:
            Dict with:
                - es_query: The Elasticsearch query
                - explanation: AI's explanation of the query
                - index_name: Actual ES index name
        """
        index_name = INDEX_MAP[target_index]
        field_info = self._get_field_info(index_name)
        today_date = datetime.now().strftime("%Y-%m-%d")

        try:
            # Generate query using LLM
            logger.info(f"AIQueryBuilder: Building query for '{user_query[:50]}...'")

            response = await self.chain.ainvoke({
                "user_query": user_query,
                "index_name": index_name,
                "field_info": field_info,
                "today_date": today_date,
            })

            # Parse and validate
            query_dict = self._extract_json_from_response(response)
            es_query, explanation = self._validate_query(query_dict)

            logger.info(f"AIQueryBuilder: Generated query with explanation: {explanation}")

            return {
                "es_query": es_query,
                "explanation": explanation,
                "index_name": index_name,
                "target_index": target_index,
            }

        except Exception as e:
            logger.error(f"AIQueryBuilder: Failed to build query: {e}")
            # Fallback to simple query
            return {
                "es_query": {
                    "query": {
                        "multi_match": {
                            "query": user_query,
                            "fields": ["title^3", "pdf_text^2"],
                            "type": "best_fields",
                            "fuzziness": "AUTO",
                        }
                    },
                    "size": 20,
                    "_source": True,
                },
                "explanation": f"Fallback query due to error: {e}",
                "index_name": index_name,
                "target_index": target_index,
                "fallback": True,
            }

    async def execute_query(
        self,
        user_query: str,
        target_index: TargetIndex = "high_court",
        size: int = 20,
    ) -> Dict[str, Any]:
        """
        Build and execute an ES query from natural language.

        Args:
            user_query: Natural language search query
            target_index: Target index
            size: Max results to return

        Returns:
            Dict with query results and metadata
        """
        # Build the query
        build_result = await self.build_query(user_query, target_index)
        es_query = build_result["es_query"]
        index_name = build_result["index_name"]

        # Override size if specified
        es_query["size"] = min(size, 50)

        # Get client and execute
        client, _ = get_client_for_index(target_index)

        try:
            logger.info(f"AIQueryBuilder: Executing query on {index_name}")
            logger.debug(f"Query: {json.dumps(es_query, indent=2)}")

            response = client.search(index=index_name, body=es_query)

            hits = response.get("hits", {})
            total = hits.get("total", {})
            total_count = total.get("value", 0) if isinstance(total, dict) else total

            # Process results
            results = []
            for hit in hits.get("hits", []):
                source = hit.get("_source", {})
                doc_id = source.get("id") or hit.get("_id")

                result = {
                    "id": doc_id,
                    "score": hit.get("_score"),
                    "title": source.get("title") or source.get("short_title", ""),
                    "court_name": source.get("court_name") or source.get("court", ""),
                    "judge": source.get("judge", ""),
                    "decision_date": source.get("decision_date", ""),
                    "cnr": source.get("cnr", ""),
                    "highlights": hit.get("highlight", {}),
                    "frontend_url": f"{FRONTEND_BASE_URL}/judgment/{doc_id}" if doc_id else None,
                }

                # Add content snippet
                content = source.get("pdf_text") or source.get("content", "")
                if content:
                    result["content_snippet"] = content[:500] + "..." if len(content) > 500 else content

                # Add petitioner/respondent for supreme court
                if target_index == "supreme_court":
                    result["petitioner"] = source.get("petitioner", "")
                    result["respondent"] = source.get("respondent", "")
                    result["citation"] = source.get("citation", "")

                results.append(result)

            return {
                "success": True,
                "results": results,
                "total_count": total_count,
                "returned_count": len(results),
                "took_ms": response.get("took", 0),
                "query_explanation": build_result.get("explanation"),
                "es_query": es_query,  # Include for debugging
                "index_name": index_name,
                "target_index": target_index,
                "is_fallback": build_result.get("fallback", False),
            }

        except Exception as e:
            logger.error(f"AIQueryBuilder: Query execution failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "es_query": es_query,
                "query_explanation": build_result.get("explanation"),
                "results": [],
                "total_count": 0,
            }


# =============================================================================
# SINGLETON AND HELPER FUNCTIONS
# =============================================================================

_query_builder: Optional[AIQueryBuilder] = None


def get_query_builder() -> AIQueryBuilder:
    """Get or create query builder singleton."""
    global _query_builder
    if _query_builder is None:
        _query_builder = AIQueryBuilder()
    return _query_builder


async def ai_search(
    query: str,
    target_index: TargetIndex = "high_court",
    size: int = 20,
) -> Dict[str, Any]:
    """
    Execute an AI-powered search.

    This is the main entry point for AI query building.

    Args:
        query: Natural language search query
        target_index: Where to search (high_court, supreme_court, central_acts)
        size: Max results

    Returns:
        Search results with metadata
    """
    builder = get_query_builder()
    return await builder.execute_query(query, target_index, size)


async def ai_build_query_only(
    query: str,
    target_index: TargetIndex = "high_court",
) -> Dict[str, Any]:
    """
    Build an ES query without executing it.

    Useful for debugging or previewing queries.
    """
    builder = get_query_builder()
    return await builder.build_query(query, target_index)
