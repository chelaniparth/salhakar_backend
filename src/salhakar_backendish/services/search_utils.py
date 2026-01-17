"""Elasticsearch search utilities - query builders and text processing."""

import logging
from typing import List, Optional, Tuple

from elasticsearch import Elasticsearch

from ..core.config import settings

logger = logging.getLogger(__name__)

# ===== Index Names =====

ES_INDEX_NAME = "central_acts"
JUDGMENTS_INDEX_NAME = "indian_judgments"
SUPREME_COURT_INDEX_NAME = "supreme_court_judgments"

# Law Mappings Elasticsearch indexes
LAW_MAPPINGS_INDEX_BNS_IPC = "law_mappings_bns_ipc"
LAW_MAPPINGS_INDEX_BSA_IEA = "law_mappings_bsa_iea"
LAW_MAPPINGS_INDEX_BNSS_CRPC = "law_mappings_bnss_crpc"

# Singleton clients
_es_client: Optional[Elasticsearch] = None
_judgments_es_client: Optional[Elasticsearch] = None


def get_elasticsearch_client() -> Elasticsearch:
    """Get or create Elasticsearch client for Central Acts, Supreme Court, Law Mappings (port 9201)."""
    global _es_client
    if _es_client is None:
        if not settings.elasticsearch_url:
            logger.warning("ELASTICSEARCH_URL not configured")
            raise RuntimeError("Elasticsearch URL not configured")

        kwargs = {
            "request_timeout": 30,
            "max_retries": 3,
            "retry_on_timeout": True
        }

        # Use API key if available, otherwise use basic auth
        if settings.elasticsearch_api_key:
            kwargs["api_key"] = settings.elasticsearch_api_key
        elif settings.elasticsearch_user and settings.elasticsearch_password:
            kwargs["basic_auth"] = (
                settings.elasticsearch_user,
                settings.elasticsearch_password
            )

        _es_client = Elasticsearch(settings.elasticsearch_url, **kwargs)
        logger.info("Elasticsearch client initialized for Central Acts/Supreme Court/Law Mappings")
    return _es_client


def get_judgments_elasticsearch_client() -> Elasticsearch:
    """Get or create Judgments Elasticsearch client for High Court (port 9200)."""
    global _judgments_es_client
    if _judgments_es_client is None:
        if not settings.judgments_elasticsearch_url:
            logger.warning("JUDGMENTS_ELASTICSEARCH_URL not configured")
            raise RuntimeError("Judgments Elasticsearch URL not configured")

        kwargs = {
            "request_timeout": 30,
            "max_retries": 3,
            "retry_on_timeout": True
        }

        # Use API key if available, otherwise use basic auth
        if settings.judgments_elasticsearch_api_key:
            kwargs["api_key"] = settings.judgments_elasticsearch_api_key
        elif settings.judgments_elasticsearch_user and settings.judgments_elasticsearch_password:
            kwargs["basic_auth"] = (
                settings.judgments_elasticsearch_user,
                settings.judgments_elasticsearch_password
            )

        _judgments_es_client = Elasticsearch(settings.judgments_elasticsearch_url, **kwargs)
        logger.info("Judgments Elasticsearch client initialized for High Court")
    return _judgments_es_client


# ===== Text Processing Utilities =====

# Common stop words (prepositions, articles, conjunctions)
STOP_WORDS = {
    'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with',
    'by', 'from', 'as', 'is', 'was', 'are', 'were', 'be', 'been', 'being', 'have',
    'has', 'had', 'do', 'does', 'did', 'will', 'would', 'should', 'could', 'may',
    'might', 'must', 'can', 'this', 'that', 'these', 'those', 'it', 'its', 'they',
    'them', 'their', 'there', 'then', 'than', 'when', 'where', 'what', 'which',
    'who', 'whom', 'whose', 'why', 'how', 'if', 'else', 'while', 'until', 'unless'
}


def extract_important_words(query: str) -> Tuple[List[str], List[str], List[str]]:
    """
    Extract important words from query, filtering out stop words and common words.

    Returns tuple: (important_words, stop_words_found, all_words)
    """
    words = query.strip().lower().split()
    important_words = [w for w in words if w not in STOP_WORDS and len(w) > 2]
    stop_words_found = [w for w in words if w in STOP_WORDS]

    return important_words, stop_words_found, words


# ===== Elasticsearch Query Builders =====

# Text fields that support phrase queries
TEXT_FIELDS = ["short_title", "content", "pdf_content", "long_title", "pdf_text", "title", "subject", "summary"]
# Keyword fields that don't support phrase queries
KEYWORD_FIELDS = ["ministry", "department", "state", "act_type", "court_name", "judge", "cnr"]


def build_improved_elasticsearch_query(
    query: str,
    fields: Optional[List[str]] = None,
    size: int = 10,
    offset: int = 0
) -> dict:
    """
    Build improved Elasticsearch query with smart phrase matching and reduced false positives.

    Features:
    - Phrase matching for exact phrases (e.g., "section 302")
    - Reduced fuzziness to prevent false matches (e.g., "murder" won't match "order")
    - Paragraph support for long queries
    - Multi-strategy ranking (exact phrases rank highest)
    - Stop word filtering (common words like "by", "the" have less weight)
    - Important word boosting (nouns, verbs get higher priority)

    Args:
        query: Search query string
        fields: List of fields to search (default: ["short_title^3", "content", "ministry", "department"])
        size: Number of results to return
        offset: Offset for pagination

    Returns:
        Elasticsearch query dictionary
    """
    if fields is None:
        fields = ["short_title^3", "content", "ministry", "department"]

    # Extract important words (filter stop words)
    important_words, stop_words_found, all_words = extract_important_words(query)
    important_query = " ".join(important_words) if important_words else query

    # Detect query type based on length and word count
    word_count = len(all_words)
    important_word_count = len(important_words)
    is_paragraph = word_count > 10 or len(query) > 100

    # Build query with multiple strategies (bool query with should clauses)
    should_clauses = []

    if is_paragraph:
        # For long queries (paragraphs), use phrase matching with large slop
        # Strategy 1: Exact phrase match (highest priority) - only on text fields
        for field in fields:
            field_name = field.split('^')[0]
            if field_name in TEXT_FIELDS:
                should_clauses.append({
                    "match_phrase": {
                        field_name: {
                            "query": query,
                            "slop": 50,
                            "boost": 10.0
                        }
                    }
                })

        # Strategy 2: High word overlap (80%+ words must match)
        for field in fields:
            field_name = field.split('^')[0]
            boost = float(field.split('^')[1]) if '^' in field else 1.0
            should_clauses.append({
                "match": {
                    field_name: {
                        "query": query,
                        "operator": "and",
                        "minimum_should_match": "80%",
                        "boost": 5.0 * boost
                    }
                }
            })

        # Strategy 3: Medium word overlap (60%+ words must match)
        for field in fields:
            field_name = field.split('^')[0]
            boost = float(field.split('^')[1]) if '^' in field else 1.0
            should_clauses.append({
                "match": {
                    field_name: {
                        "query": query,
                        "operator": "and",
                        "minimum_should_match": "60%",
                        "boost": 2.0 * boost
                    }
                }
            })
    else:
        # For short queries, prioritize exact phrases and important words

        # Strategy 1: Exact phrase match (highest priority) - only on text fields
        for field in fields:
            field_name = field.split('^')[0]
            if field_name in TEXT_FIELDS:
                boost = float(field.split('^')[1]) if '^' in field else 1.0
                should_clauses.append({
                    "match_phrase": {
                        field_name: {
                            "query": query,
                            "slop": 5,
                            "boost": 10.0 * boost
                        }
                    }
                })

        # Strategy 1.5: Phrase match with IMPORTANT WORDS ONLY (very high priority)
        if important_word_count >= 2 and important_word_count < word_count:
            for field in fields:
                field_name = field.split('^')[0]
                if field_name in TEXT_FIELDS:
                    boost = float(field.split('^')[1]) if '^' in field else 1.0
                    should_clauses.append({
                        "match_phrase": {
                            field_name: {
                                "query": important_query,
                                "slop": 10,
                                "boost": 12.0 * boost
                            }
                        }
                    })

        # Strategy 2: Phrase prefix (for partial phrases like "section 30") - only on text fields
        for field in fields:
            field_name = field.split('^')[0]
            if field_name in TEXT_FIELDS:
                boost = float(field.split('^')[1]) if '^' in field else 1.0
                should_clauses.append({
                    "match_phrase_prefix": {
                        field_name: {
                            "query": query,
                            "max_expansions": 10,
                            "boost": 5.0 * boost
                        }
                    }
                })

        # Strategy 3: IMPORTANT WORDS ONLY - All important words must appear
        if important_word_count > 0:
            for field in fields:
                field_name = field.split('^')[0]
                boost = float(field.split('^')[1]) if '^' in field else 1.0
                should_clauses.append({
                    "match": {
                        field_name: {
                            "query": important_query,
                            "operator": "and",
                            "boost": 8.0 * boost
                        }
                    }
                })

        # Strategy 4: All words must appear (AND operator)
        for field in fields:
            field_name = field.split('^')[0]
            boost = float(field.split('^')[1]) if '^' in field else 1.0
            should_clauses.append({
                "match": {
                    field_name: {
                        "query": query,
                        "operator": "and",
                        "boost": 3.0 * boost
                    }
                }
            })

        # Strategy 5: Most words must appear (75%+)
        for field in fields:
            field_name = field.split('^')[0]
            boost = float(field.split('^')[1]) if '^' in field else 1.0
            should_clauses.append({
                "match": {
                    field_name: {
                        "query": query,
                        "operator": "or",
                        "minimum_should_match": "75%",
                        "boost": 2.0 * boost
                    }
                }
            })

        # Strategy 6: Limited fuzzy match (only for typos, 1 character max)
        if word_count <= 3:
            for field in fields:
                field_name = field.split('^')[0]
                if field_name in TEXT_FIELDS:
                    boost = float(field.split('^')[1]) if '^' in field else 1.0
                    should_clauses.append({
                        "match": {
                            field_name: {
                                "query": query,
                                "fuzziness": 1,
                                "boost": 0.5 * boost
                            }
                        }
                    })

    # Build final bool query
    es_query = {
        "query": {
            "bool": {
                "should": should_clauses,
                "minimum_should_match": 1
            }
        },
        "from": offset,
        "size": size,
        "_source": ["act_id", "short_title", "year", "act_number", "ministry", "department", "id"]
    }

    return es_query


def build_highlight_config(
    query: str,
    fields: Optional[List[str]] = None,
    fragment_size: int = 200,
    number_of_fragments: int = 3
) -> dict:
    """
    Build Elasticsearch highlight configuration.

    Args:
        query: Search query for highlighting
        fields: Fields to highlight
        fragment_size: Size of each highlight fragment
        number_of_fragments: Number of fragments per field

    Returns:
        Elasticsearch highlight configuration dictionary
    """
    if fields is None:
        fields = ["content", "short_title"]

    # Extract important words for better highlighting
    important_words, _, _ = extract_important_words(query)
    highlight_query = " ".join(important_words) if important_words else query

    highlight_fields = {}
    for field in fields:
        if field in ["content", "pdf_text", "pdf_content", "summary", "searchable_text"]:
            highlight_fields[field] = {
                "fragment_size": fragment_size,
                "number_of_fragments": number_of_fragments,
                "pre_tags": ["<mark>"],
                "post_tags": ["</mark>"],
                "max_analyzed_offset": 1000000
            }
        else:
            highlight_fields[field] = {
                "pre_tags": ["<mark>"],
                "post_tags": ["</mark>"]
            }

    return {
        "max_analyzed_offset": 1000000,
        "fields": highlight_fields,
        "highlight_query": {
            "multi_match": {
                "query": highlight_query,
                "fields": fields,
                "type": "best_fields"
            }
        }
    }
