"""Elasticsearch service - search functionality for judgments and acts."""

import logging
from typing import Optional

from elasticsearch import Elasticsearch

from ..core.config import settings

logger = logging.getLogger(__name__)

# Cached client instances
_es_client: Optional[Elasticsearch] = None
_judgments_es_client: Optional[Elasticsearch] = None


def get_elasticsearch_client() -> Optional[Elasticsearch]:
    """Get Elasticsearch client for Central Acts, Supreme Court, Law Mappings (port 9201)."""
    global _es_client

    if _es_client is not None:
        return _es_client

    if not settings.elasticsearch_url:
        logger.warning("ELASTICSEARCH_URL not configured")
        return None

    try:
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
        logger.info("Elasticsearch client initialized")
        return _es_client
    except Exception as e:
        logger.error(f"Failed to initialize Elasticsearch client: {e}")
        return None


def get_judgments_elasticsearch_client() -> Optional[Elasticsearch]:
    """Get Elasticsearch client for High Court judgments (port 9200)."""
    global _judgments_es_client

    if _judgments_es_client is not None:
        return _judgments_es_client

    if not settings.judgments_elasticsearch_url:
        logger.warning("JUDGMENTS_ELASTICSEARCH_URL not configured")
        return None

    try:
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
        logger.info("Judgments Elasticsearch client initialized")
        return _judgments_es_client
    except Exception as e:
        logger.error(f"Failed to initialize Judgments Elasticsearch client: {e}")
        return None


def extract_important_words(query: str) -> list[str]:
    """Extract important words from query for search."""
    stop_words = {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
        "being", "have", "has", "had", "do", "does", "did", "will", "would",
        "could", "should", "may", "might", "must", "shall", "can", "need",
        "what", "which", "who", "whom", "this", "that", "these", "those",
        "i", "you", "he", "she", "it", "we", "they", "me", "him", "her",
        "us", "them", "my", "your", "his", "its", "our", "their", "about",
        "into", "through", "during", "before", "after", "above", "below",
    }

    words = query.lower().split()
    important_words = [w for w in words if w not in stop_words and len(w) > 2]
    return important_words


def build_improved_elasticsearch_query(
    query: str,
    fields: list = None,
    size: int = 10,
    offset: int = 0,
) -> dict:
    """Build improved Elasticsearch query with highlighting."""
    if fields is None:
        fields = ["content", "short_title", "long_title"]

    important_words = extract_important_words(query)

    es_query = {
        "size": size,
        "from": offset,
        "query": {
            "bool": {
                "should": [
                    {
                        "multi_match": {
                            "query": query,
                            "fields": fields,
                            "type": "best_fields",
                            "fuzziness": "AUTO",
                        }
                    },
                    {
                        "multi_match": {
                            "query": query,
                            "fields": fields,
                            "type": "phrase",
                            "boost": 2.0,
                        }
                    },
                ],
                "minimum_should_match": 1,
            }
        },
        "highlight": {
            "fields": {field: {"number_of_fragments": 3} for field in fields},
            "pre_tags": ["<mark>"],
            "post_tags": ["</mark>"],
        },
    }

    if important_words:
        es_query["query"]["bool"]["should"].append(
            {
                "terms": {
                    "content": important_words,
                    "boost": 0.5,
                }
            }
        )

    return es_query
