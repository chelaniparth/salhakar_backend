"""
Legal Search Pipeline with Multi-Model Architecture.

Models Used:
1. llama-3.3-70b-versatile - Query analysis, routing, keyword extraction (fast, accurate)
2. groq/compound - Web search for current events, news, external info
3. llama-4-maverick-17b-128e-instruct - Final answer generation (detailed explanations)

Flow:
1. Query Analyzer → Detect: legal_search | web_search | general_chat
2. IF web_search → Use compound model with built-in web search
   ELSE → Router → Keywords → ES BM25 Search
3. Maverick model → Generate final detailed answer

This prevents hallucinations by using specialized models for each task.
"""

import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional

from elasticsearch import Elasticsearch
from langchain_groq import ChatGroq
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage

from ..core.config import settings

logger = logging.getLogger(__name__)

# Type definitions
TargetIndex = Literal["high_court", "supreme_court", "central_acts"]
SortOrder = Literal["relevance", "newest", "oldest"]
QueryType = Literal["legal_search", "web_search", "general_chat"]


@dataclass(frozen=True)
class ESConfig:
    url: str
    user: str
    password: str


# Elasticsearch configurations
ACTS_ES = ESConfig(
    url=settings.elasticsearch_url,
    user=settings.elasticsearch_user,
    password=settings.elasticsearch_password,
)

JUDGMENTS_ES = ESConfig(
    url=settings.judgments_elasticsearch_url,
    user=settings.judgments_elasticsearch_user,
    password=settings.judgments_elasticsearch_password,
)


def _create_es_client(cfg: ESConfig) -> Elasticsearch:
    """Create Elasticsearch client."""
    return Elasticsearch(
        hosts=[cfg.url],
        basic_auth=(cfg.user, cfg.password),
        verify_certs=False,
        ssl_show_warn=False,
        request_timeout=30,
        max_retries=3,
        retry_on_timeout=True,
    )


# Lazy-loaded ES clients
_acts_client: Optional[Elasticsearch] = None
_judgments_client: Optional[Elasticsearch] = None


def get_acts_client() -> Elasticsearch:
    global _acts_client
    if _acts_client is None:
        _acts_client = _create_es_client(ACTS_ES)
    return _acts_client


def get_judgments_client() -> Elasticsearch:
    global _judgments_client
    if _judgments_client is None:
        _judgments_client = _create_es_client(JUDGMENTS_ES)
    return _judgments_client


# Index mapping
INDEX_MAP: Dict[TargetIndex, tuple] = {
    "high_court": (get_judgments_client, "indian_judgments"),
    "supreme_court": (get_acts_client, "supreme_court_judgments"),
    "central_acts": (get_acts_client, "central_acts"),
}

# BM25 configuration
BM25_FIELD_CANDIDATES = [
    "title^2", "pdf_text^3", "heading^2", "content",
    "court^2", "court_name^2", "bench", "judge",
    "case_number^2", "citation^2", "short_title^2", "long_title",
]
BM25_FIELDS_DEFAULT = ["title^2", "pdf_text^3", "court_name^2"]

DEFAULT_TOP_K = 10
MAX_DOCS_TO_LLM = 5  # Reduced for maverick token limits
MAX_CHARS_PER_DOC = 800  # Reduced for maverick token limits
FRONTEND_BASE_URL = "https://salhakar-original-git-main-captain0731s-projects.vercel.app"


def _snip(text: str, limit: int) -> str:
    """Truncate text with ellipsis."""
    if not text:
        return ""
    text = str(text).strip()
    return text[:limit].rstrip() + "..." if len(text) > limit else text


def _resolve_bm25_fields(client: Elasticsearch, index_name: str) -> List[str]:
    """Get valid BM25 fields from index mapping."""
    try:
        mapping = client.indices.get_mapping(index=index_name)
        idx_map = mapping.get(index_name, {}) or next(iter(mapping.values()))
        props = (idx_map.get("mappings", {}) or {}).get("properties", {}) or {}
        existing = set(props.keys())
        resolved = [f for f in BM25_FIELD_CANDIDATES if f.split("^", 1)[0] in existing]
        return resolved or BM25_FIELDS_DEFAULT
    except Exception as e:
        logger.warning(f"Failed to resolve BM25 fields: {e}")
        return BM25_FIELDS_DEFAULT


def bm25_search(
    target_index: TargetIndex,
    keywords: str,
    k: int = DEFAULT_TOP_K,
    sort_order: SortOrder = "relevance",
) -> List[Dict[str, Any]]:
    """Execute BM25 search in Elasticsearch."""
    client_fn, index_name = INDEX_MAP[target_index]
    client = client_fn()
    fields = _resolve_bm25_fields(client, index_name)

    # Build query
    if not keywords or not keywords.strip() or keywords == "*":
        query_clause = {"match_all": {}}
    else:
        query_clause = {
            "multi_match": {
                "query": keywords,
                "fields": fields,
                "type": "best_fields",
                "fuzziness": "AUTO",
            }
        }

    # Sort clause
    if sort_order == "newest":
        sort_clause = [{"decision_date": {"order": "desc", "missing": "_last"}}, {"_score": {"order": "desc"}}]
    elif sort_order == "oldest":
        sort_clause = [{"decision_date": {"order": "asc", "missing": "_last"}}, {"_score": {"order": "desc"}}]
    else:
        sort_clause = [{"_score": {"order": "desc"}}, {"decision_date": {"order": "desc", "missing": "_last"}}]

    body = {"query": query_clause, "size": k, "_source": True, "sort": sort_clause}

    try:
        res = client.search(index=index_name, body=body)
        hits = res.get("hits", {}).get("hits", []) or []
    except Exception as e:
        logger.error(f"Elasticsearch search failed: {e}")
        return []

    results = []
    for h in hits:
        src = h.get("_source", {}) or {}
        doc_id = h.get("_id")
        content = src.get("pdf_text", "") or src.get("content", "")
        results.append({
            "score": h.get("_score"),
            "id": doc_id,
            "index": h.get("_index"),
            "title": src.get("title", "") or src.get("short_title", ""),
            "court_name": src.get("court_name", "") or src.get("court", ""),
            "judge": src.get("judge", ""),
            "decision_date": src.get("decision_date", ""),
            "cnr": src.get("cnr", ""),
            "content_snippet": _snip(content, MAX_CHARS_PER_DOC),
            "frontend_url": f"{FRONTEND_BASE_URL}/judgment/{doc_id}" if doc_id else None,
        })
    return results[:MAX_DOCS_TO_LLM]


# ============================================================================
# LLM MODELS
# ============================================================================

def get_analyzer_llm():
    """Fast model for query analysis and routing."""
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        groq_api_key=settings.groq_api_key,
        max_tokens=500,
    )


def get_compound_llm():
    """Compound model with built-in web search."""
    return ChatGroq(
        model="compound-beta",
        temperature=0.3,
        groq_api_key=settings.groq_api_key,
        max_tokens=4000,
    )


def get_maverick_llm():
    """Maverick model for detailed explanations (no tool calls)."""
    return ChatGroq(
        model="meta-llama/llama-4-maverick-17b-128e-instruct",
        temperature=0.3,
        groq_api_key=settings.groq_api_key,
        max_tokens=2000,  # Reduced for rate limits
    )


# ============================================================================
# PROMPTS
# ============================================================================

# Step 1: Query Analyzer - Detect what type of search is needed
QUERY_ANALYZER_PROMPT = ChatPromptTemplate.from_template(
    """Analyze this query and determine what type of search is needed.

QUERY TYPES:
- legal_search: Questions about Indian court cases, judgments, legal precedents, acts, sections, IPC, CrPC, BNS, Constitution
- web_search: Questions about current events, news, recent developments, general knowledge NOT in legal database, comparisons with other countries
- general_chat: Greetings, thanks, simple questions that don't need search

EXAMPLES:
- "find murder cases from Delhi" → legal_search
- "what is section 302 IPC" → legal_search
- "recent Supreme Court judgment on privacy" → legal_search
- "what are the latest legal news in India" → web_search
- "how does Indian law compare to US law on bail" → web_search
- "what is the current Chief Justice of India" → web_search
- "hello" → general_chat
- "thank you" → general_chat

Return ONLY JSON (no markdown):
{{"query_type": "legal_search" | "web_search" | "general_chat", "reason": "brief reason"}}

Query: {query}"""
)

# Step 2a: Router for legal search
ROUTER_PROMPT = ChatPromptTemplate.from_template(
    """Route this legal query to ONE target corpus.

Targets:
- high_court: High Court judgments
- supreme_court: Supreme Court of India judgments
- central_acts: Acts / statutes / IPC / CrPC / BNS / Constitution

Rules:
- "Supreme Court" or "SC" → supreme_court
- "High Court" or state court names → high_court
- Act / Section / statute questions → central_acts
- Default: high_court

Return ONLY JSON: {{"target_index": "high_court" | "supreme_court" | "central_acts"}}

Query: {query}"""
)

# Step 2b: Keyword extractor with sort detection
KEYWORD_PROMPT = ChatPromptTemplate.from_template(
    """Extract search keywords AND detect sort intent.

RULES:
- Keep legal terms (murder, bail, Section 302, etc.)
- Keep specific court names (Delhi, Gujarat, etc.)
- Remove fillers (find, show, search, please, me)
- Detect time intent: latest/recent → newest, oldest/landmark → oldest

Return ONLY JSON:
{{"keywords": ["keyword1", "keyword2"], "sort_order": "relevance" | "newest" | "oldest"}}

Query: {query}"""
)

# Step 3a: Web search prompt for compound model
WEB_SEARCH_SYSTEM_PROMPT = """You are a legal research assistant with web search capabilities.
Search the web to find current, accurate information about the user's query.
Focus on reliable sources like government websites, news agencies, and legal publications.
Always cite your sources with URLs when available.
If the query is about Indian law, prioritize Indian legal sources."""

# Step 3b: Final answer prompt for maverick (legal search)
LEGAL_ANSWER_PROMPT = ChatPromptTemplate.from_template(
    """You are an expert Indian legal research assistant. Provide a detailed, accurate answer.

STRICT RULES:
1. Use ONLY the search results provided - do NOT invent facts
2. Every case MUST be a clickable link: [Case Title](frontend_url) - Court, Date
3. Use the exact 'frontend_url' from results
4. If results are insufficient, say so clearly
5. Structure your answer with clear sections if needed
6. Explain legal concepts in simple terms

User Question: {query}

Search Target: {target_index}
Keywords: {keywords}
Sort Order: {sort_order}

Search Results:
{documents_json}

Provide a comprehensive, well-structured answer:"""
)

# Step 3c: Final answer prompt for maverick (web search)
WEB_ANSWER_PROMPT = ChatPromptTemplate.from_template(
    """You are an expert legal assistant. Synthesize the web search results into a clear answer.

RULES:
1. Use ONLY information from the web search results
2. Cite sources with URLs when available
3. If information seems outdated or conflicting, note it
4. Focus on accuracy over completeness
5. For legal topics, emphasize Indian law context

User Question: {query}

Web Search Results:
{web_results}

Provide a clear, well-sourced answer:"""
)

# General chat response
GENERAL_CHAT_PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful legal assistant for Indian law. Respond naturally.

User: {query}

Respond briefly and helpfully:"""
)


# ============================================================================
# PIPELINE CLASS
# ============================================================================

class LegalSearchPipeline:
    """
    Multi-model pipeline for legal search.

    Models:
    - llama-3.3-70b: Query analysis, routing, keywords (fast)
    - compound-beta: Web search when needed
    - maverick: Final detailed answers (no hallucination)
    """

    def __init__(self):
        # Initialize LLMs
        self.analyzer_llm = get_analyzer_llm()
        self.compound_llm = get_compound_llm()
        self.maverick_llm = get_maverick_llm()

        # Build chains
        self.analyzer_chain = QUERY_ANALYZER_PROMPT | self.analyzer_llm | JsonOutputParser()
        self.router_chain = ROUTER_PROMPT | self.analyzer_llm | JsonOutputParser()
        self.keyword_chain = KEYWORD_PROMPT | self.analyzer_llm | JsonOutputParser()
        self.legal_answer_chain = LEGAL_ANSWER_PROMPT | self.maverick_llm | StrOutputParser()
        self.web_answer_chain = WEB_ANSWER_PROMPT | self.maverick_llm | StrOutputParser()
        self.chat_chain = GENERAL_CHAT_PROMPT | self.maverick_llm | StrOutputParser()

    async def _do_web_search(self, query: str) -> str:
        """Use compound model for web search."""
        try:
            messages = [
                SystemMessage(content=WEB_SEARCH_SYSTEM_PROMPT),
                HumanMessage(content=query),
            ]
            response = await self.compound_llm.ainvoke(messages)
            return response.content
        except Exception as e:
            logger.error(f"Web search failed: {e}")
            return f"Web search failed: {e}"

    async def search(
        self,
        query: str,
        k: int = DEFAULT_TOP_K,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """Execute the full multi-model pipeline with conversation history.
        
        Args:
            query: User's query
            k: Number of results
            history: Previous conversation [{"role": "user/assistant", "content": "..."}]
        """
        try:
            # Format conversation history for context
            history_text = ""
            if history:
                history_text = "\n".join([
                    f"{h['role'].upper()}: {h['content']}" 
                    for h in history[-4:]  # Last 4 messages for context
                ])
            
            # Build query with history context for better understanding
            context_query = query
            if history_text:
                context_query = f"Previous conversation:\n{history_text}\n\nCurrent question: {query}"
            
            # Step 1: Analyze query type
            logger.info(f"Pipeline: Analyzing query '{query[:50]}...'")
            analysis = await self.analyzer_chain.ainvoke({"query": context_query})
            query_type: QueryType = analysis.get("query_type", "legal_search")
            logger.info(f"Pipeline: Query type = '{query_type}' ({analysis.get('reason', '')})")

            # Handle general chat (no search needed)
            if query_type == "general_chat":
                answer = await self.chat_chain.ainvoke({"query": context_query})
                return {
                    "answer": answer,
                    "query_type": query_type,
                    "target_index": None,
                    "keywords": None,
                    "sort_order": None,
                    "documents": [],
                    "tools_used": [],
                    "models_used": ["maverick"],
                }

            # Handle web search
            if query_type == "web_search":
                logger.info("Pipeline: Using compound model for web search")
                web_results = await self._do_web_search(context_query)

                # Use maverick to format the final answer
                answer = await self.web_answer_chain.ainvoke({
                    "query": context_query,
                    "web_results": web_results,
                })

                return {
                    "answer": answer,
                    "query_type": query_type,
                    "target_index": None,
                    "keywords": None,
                    "sort_order": None,
                    "documents": [],
                    "web_results": web_results,
                    "tools_used": ["web_search"],
                    "models_used": ["compound", "maverick"],
                }

            # Handle legal search (default)
            logger.info("Pipeline: Using legal database search")

            # Route to target index (use context for better understanding)
            router_result = await self.router_chain.ainvoke({"query": context_query})
            target_index: TargetIndex = router_result.get("target_index", "high_court")
            logger.info(f"Pipeline: Routed to '{target_index}'")

            # Extract keywords and sort order (use context for better keyword extraction)
            keyword_result = await self.keyword_chain.ainvoke({"query": context_query})
            keywords_list = keyword_result.get("keywords", [])
            keywords = " ".join([kw for kw in keywords_list if isinstance(kw, str)]).strip()
            sort_order: SortOrder = keyword_result.get("sort_order", "relevance")

            if sort_order not in ("relevance", "newest", "oldest"):
                sort_order = "relevance"
            if not keywords:
                keywords = "*"

            logger.info(f"Pipeline: Keywords='{keywords}', Sort='{sort_order}'")

            # BM25 Search
            documents = bm25_search(target_index, keywords, k, sort_order)
            logger.info(f"Pipeline: Found {len(documents)} documents")

            # Generate answer with maverick (include full context for better response)
            documents_json = json.dumps(documents, ensure_ascii=False, indent=2)
            answer = await self.legal_answer_chain.ainvoke({
                "query": context_query,
                "target_index": target_index,
                "keywords": keywords,
                "sort_order": sort_order,
                "documents_json": documents_json,
            })

            return {
                "answer": answer,
                "query_type": query_type,
                "target_index": target_index,
                "keywords": keywords,
                "sort_order": sort_order,
                "documents": documents,
                "tools_used": [f"search_{target_index}"],
                "models_used": ["llama-3.3-70b", "maverick"],
            }

        except Exception as e:
            logger.exception(f"Pipeline failed: {e}")
            raise


# Singleton
_pipeline: Optional[LegalSearchPipeline] = None


def get_pipeline() -> LegalSearchPipeline:
    """Get or create pipeline singleton."""
    global _pipeline
    if _pipeline is None:
        _pipeline = LegalSearchPipeline()
    return _pipeline


async def run_legal_search(
    query: str,
    k: int = DEFAULT_TOP_K,
    history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Run the legal search pipeline with optional conversation history.
    
    Args:
        query: User's query
        k: Number of results to return
        history: List of previous messages [{"role": "user/assistant", "content": "..."}]
    """
    pipeline = get_pipeline()
    return await pipeline.search(query, k, history)
