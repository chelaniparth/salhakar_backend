"""
V2 + Maverick Pipeline for AI Assistant.

This combines:
1. V2 Pipeline (ai_query_builder_v2) - Better search with concept extraction
2. Maverick Model - Answer generation and formatting

Replaces the old legal_pipeline.py approach with:
- Better search quality (V2's concept extraction)
- Fewer LLM calls (2 instead of 4)
- Cleaner architecture
"""

import json
import logging
from typing import Any, Dict, List, Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from typing import Literal

from ..core.config import settings
from .ai_query_builder_v2 import smart_search

# TargetIndex type from ai_query_builder_v2
TargetIndex = Literal[
    "high_court",
    "supreme_court",
    "central_acts",
    "state_acts",
    "law_mapping_bns_ipc",
    "law_mapping_bsa_iea",
    "law_mapping_bnss_crpc",
]

logger = logging.getLogger(__name__)

# =============================================================================
# MAVERICK LLM SETUP
# =============================================================================

_maverick_llm: Optional[ChatGroq] = None


def get_maverick_llm() -> ChatGroq:
    """Get or create Maverick LLM instance."""
    global _maverick_llm
    if _maverick_llm is None:
        _maverick_llm = ChatGroq(
            model="meta-llama/llama-4-maverick-17b-128e-instruct",
            temperature=0.3,
            groq_api_key=settings.groq_api_key,
            max_tokens=2000,
        )
    return _maverick_llm


# =============================================================================
# PROMPTS
# =============================================================================

LEGAL_ANSWER_PROMPT = ChatPromptTemplate.from_template(
    """You are an expert Indian legal research assistant. Provide a detailed, accurate answer.

STRICT RULES:
1. Use ONLY the search results provided - do NOT invent facts
2. Every case MUST be a clickable link: [Case Title](frontend_url) - Court, Date
3. Use the exact 'frontend_url' from results
4. If results are insufficient, say so clearly
5. Structure your answer with clear sections if needed
6. Explain legal concepts in simple terms
7. Format in markdown with proper headers, lists, and citations

User Question: {query}

Search Target: {target_index}
Search Results Found: {results_count}

Search Results:
{results_json}

Provide a comprehensive, well-structured answer with proper citations:"""
)

WEB_ANSWER_PROMPT = ChatPromptTemplate.from_template(
    """You are an expert legal assistant. Synthesize the web search results into a clear answer.

RULES:
1. Use ONLY information from the web search results
2. Cite sources with URLs when available
3. If information seems outdated or conflicting, note it
4. Focus on accuracy over completeness
5. For legal topics, emphasize Indian law context
6. Format in markdown with proper structure

User Question: {query}

Web Search Results:
{web_results}

Provide a clear, well-sourced answer:"""
)

COMBINED_ANSWER_PROMPT = ChatPromptTemplate.from_template(
    """You are an expert Indian legal research assistant with access to BOTH database and web results.

STRICT RULES:
1. Prioritize database results for legal accuracy (judgments, acts, sections)
2. Use web results for current events, news, and context
3. Clearly distinguish between sources
4. Database citations: Use judgment/act links from frontend_url
5. Web citations: Use article URLs
6. If information conflicts, note the difference
7. Format in markdown with proper structure

User Question: {query}

Database Search Results ({db_results_count} found):
{db_results_json}

Web Search Results:
{web_results}

Provide a comprehensive answer that intelligently combines both sources:"""
)

GENERAL_CHAT_PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful legal assistant for Indian law. Respond naturally and helpfully.

User: {query}

Respond briefly and helpfully:"""
)


# =============================================================================
# PIPELINE CLASS
# =============================================================================

class V2MaverickPipeline:
    """
    Combined V2 Search + Maverick Answer Pipeline.
    
    Flow:
    1. V2 Pipeline → Concept extraction + ES search
    2. Maverick Model → Format results into answer
    """

    def __init__(self):
        self.maverick_llm = get_maverick_llm()
        self.legal_answer_chain = LEGAL_ANSWER_PROMPT | self.maverick_llm | StrOutputParser()
        self.web_answer_chain = WEB_ANSWER_PROMPT | self.maverick_llm | StrOutputParser()
        self.combined_answer_chain = COMBINED_ANSWER_PROMPT | self.maverick_llm | StrOutputParser()
        self.chat_chain = GENERAL_CHAT_PROMPT | self.maverick_llm | StrOutputParser()

    def _format_results_for_prompt(self, results: List[Dict]) -> str:
        """Format search results for LLM prompt."""
        formatted = []
        for i, r in enumerate(results[:10], 1):  # Limit to top 10
            item = {
                "rank": i,
                "title": r.get("title", "Untitled"),
                "court": r.get("court", ""),
                "judge": r.get("judge", ""),
                "date": r.get("date", ""),
                "snippet": r.get("snippet", "")[:300],  # Limit snippet length
                "frontend_url": r.get("url", ""),
            }
            # Add optional fields
            if r.get("petitioner"):
                item["petitioner"] = r["petitioner"]
            if r.get("respondent"):
                item["respondent"] = r["respondent"]
            if r.get("citation"):
                item["citation"] = r["citation"]
            
            formatted.append(item)
        
        return json.dumps(formatted, indent=2, ensure_ascii=False)

    async def _do_web_search(self, query: str) -> str:
        """Perform web search (placeholder - implement if needed)."""
        # TODO: Implement web search using compound model or external API
        logger.warning("Web search not yet implemented")
        return f"Web search for '{query}' is not yet implemented."

    async def search_and_answer(
        self,
        query: str,
        db_enabled: bool = True,
        web_enabled: bool = False,
        target_index: Optional[TargetIndex] = None,
        size: int = 10,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """
        Execute full pipeline: V2 search + Maverick answer.
        
        Args:
            query: User's query
            db_enabled: Whether to search database
            web_enabled: Whether to search web
            target_index: Target index (None = auto-select)
            size: Number of results
            history: Conversation history for context
            
        Returns:
            Dict with answer, search results, metadata
        """
        try:
            # Build context query from history if available
            context_query = query
            if history:
                # Add last few messages for context
                recent_history = history[-4:] if len(history) > 4 else history
                context_parts = []
                for msg in recent_history:
                    role = msg.get("role", "")
                    content = msg.get("content", "")
                    if role == "user":
                        context_parts.append(f"User: {content}")
                    elif role == "assistant":
                        context_parts.append(f"Assistant: {content}")
                
                if context_parts:
                    context_query = "\n\nPrevious conversation:\n" + "\n".join(context_parts) + f"\n\nCurrent query: {query}"

            # Handle general chat (no search needed)
            if not db_enabled and not web_enabled:
                logger.info("General chat mode - no search")
                answer = await self.chat_chain.ainvoke({"query": query})
                return {
                    "answer": answer,
                    "query_type": "general_chat",
                    "target_index": None,
                    "documents": [],
                    "tools_used": [],
                    "models_used": ["v2_pipeline", "maverick"],
                }

            # Handle web search only
            if web_enabled and not db_enabled:
                logger.info("Web search only mode")
                web_results = await self._do_web_search(context_query)
                answer = await self.web_answer_chain.ainvoke({
                    "query": context_query,
                    "web_results": web_results,
                })
                return {
                    "answer": answer,
                    "query_type": "web_search",
                    "target_index": None,
                    "documents": [],
                    "web_results": web_results,
                    "tools_used": ["web_search"],
                    "models_used": ["v2_pipeline", "maverick"],
                }

            # Handle database search (V2 pipeline)
            db_results = []
            # Let V2 auto-select target_index from analysis (don't override)
            # Only use provided target_index if explicitly set
            target_index_used = target_index  # Can be None for auto-selection
            
            if db_enabled:
                logger.info(f"Database search mode - V2 pipeline for '{query[:50]}...'")
                
                # Use V2 pipeline for search (pass None to allow auto-selection)
                search_result = await smart_search(
                    query=context_query,
                    target_index=target_index_used,  # None = auto-select from analysis
                    size=size,
                )
                
                if search_result.get("success"):
                    db_results = search_result.get("results", [])
                    target_index_used = search_result.get("target_index", target_index_used)
                    logger.info(f"V2 search found {len(db_results)} results")
                else:
                    logger.warning(f"V2 search failed: {search_result.get('error')}")

            # Handle both database and web search
            if db_enabled and web_enabled:
                logger.info("Combined search mode - database + web")
                web_results = await self._do_web_search(context_query)
                
                # Format results
                db_results_json = self._format_results_for_prompt(db_results) if db_results else "[]"
                
                answer = await self.combined_answer_chain.ainvoke({
                    "query": context_query,
                    "db_results_count": len(db_results),
                    "db_results_json": db_results_json,
                    "web_results": web_results,
                })
                
                return {
                    "answer": answer,
                    "query_type": "combined_search",
                    "target_index": target_index_used,
                    "documents": db_results,
                    "web_results": web_results,
                    "tools_used": ["database_search", "web_search"],
                    "models_used": ["v2_pipeline", "maverick"],
                }

            # Handle database search only (default)
            if db_enabled:
                logger.info("Database search only mode")
                
                if not db_results:
                    # No results found
                    answer = f"I couldn't find any relevant results for '{query}'. Please try rephrasing your question or check if you're searching in the correct database (High Court, Supreme Court, or Central Acts)."
                else:
                    # Format results for prompt
                    results_json = self._format_results_for_prompt(db_results)
                    
                    # Generate answer with Maverick
                    answer = await self.legal_answer_chain.ainvoke({
                        "query": context_query,
                        "target_index": target_index_used,
                        "results_count": len(db_results),
                        "results_json": results_json,
                    })
                
                return {
                    "answer": answer,
                    "query_type": "legal_search",
                    "target_index": target_index_used,
                    "documents": db_results,
                    "tools_used": ["database_search"],
                    "models_used": ["v2_pipeline", "maverick"],
                }

            # Fallback
            answer = await self.chat_chain.ainvoke({"query": query})
            return {
                "answer": answer,
                "query_type": "general_chat",
                "target_index": None,
                "documents": [],
                "tools_used": [],
                "models_used": ["v2_pipeline", "maverick"],
            }

        except Exception as e:
            logger.exception(f"V2+Maverick pipeline failed: {e}")
            raise


# =============================================================================
# SINGLETON
# =============================================================================

_pipeline: Optional[V2MaverickPipeline] = None


def get_pipeline() -> V2MaverickPipeline:
    """Get or create pipeline instance."""
    global _pipeline
    if _pipeline is None:
        _pipeline = V2MaverickPipeline()
    return _pipeline


# =============================================================================
# PUBLIC API
# =============================================================================

async def run_v2_maverick_search(
    query: str,
    db_enabled: bool = True,
    web_enabled: bool = False,
    target_index: Optional[TargetIndex] = None,
    k: int = 10,
    history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Run V2 + Maverick pipeline.
    
    Args:
        query: User's query
        db_enabled: Enable database search
        web_enabled: Enable web search
        target_index: Target index (None = auto-select)
        k: Number of results
        history: Conversation history
        
    Returns:
        Pipeline result with answer and metadata
    """
    pipeline = get_pipeline()
    return await pipeline.search_and_answer(
        query=query,
        db_enabled=db_enabled,
        web_enabled=web_enabled,
        target_index=target_index,
        size=k,
        history=history,
    )

