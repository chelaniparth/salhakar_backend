"""LLM service - AI model integrations (Groq, OpenAI, Gemini)."""

import logging
from typing import Optional

from groq import Groq
from openai import OpenAI

from ..core.config import settings

logger = logging.getLogger(__name__)

# Cached client instances
_groq_client: Optional[Groq] = None
_llm_agent_client: Optional[OpenAI] = None
_openai_client: Optional[OpenAI] = None


def get_openai_client() -> Optional[OpenAI]:
    """Get OpenAI client for GPT-4.1 models."""
    global _openai_client

    if _openai_client is not None:
        return _openai_client

    if not settings.openai_api_key:
        logger.warning("OPENAI_API_KEY not configured")
        return None

    try:
        _openai_client = OpenAI(api_key=settings.openai_api_key)
        logger.info("OpenAI client initialized")
        return _openai_client
    except Exception as e:
        logger.error(f"Failed to initialize OpenAI client: {e}")
        return None


def get_groq_client() -> Optional[Groq]:
    """Get Groq client for LLM operations."""
    global _groq_client

    if _groq_client is not None:
        return _groq_client

    if not settings.groq_api_key:
        logger.warning("GROQ_API_KEY not configured")
        return None

    try:
        _groq_client = Groq(api_key=settings.groq_api_key)
        logger.info("Groq client initialized")
        return _groq_client
    except Exception as e:
        logger.error(f"Failed to initialize Groq client: {e}")
        return None


def get_llm_agent_client() -> Optional[OpenAI]:
    """Get LLM Agent client (OpenAI-compatible) for tool calling."""
    global _llm_agent_client

    if _llm_agent_client is not None:
        return _llm_agent_client

    if not settings.llm_agent_api_key:
        logger.warning("LLM_AGENT_API_KEY not configured")
        return None

    try:
        _llm_agent_client = OpenAI(
            api_key=settings.llm_agent_api_key,
            base_url=f"{settings.llm_agent_base_url}/api/v1",
        )
        logger.info("LLM Agent client initialized")
        return _llm_agent_client
    except Exception as e:
        logger.error(f"Failed to initialize LLM Agent client: {e}")
        return None


def extract_gemini_text(response) -> str:
    """Extract text from Gemini response."""
    if response is None:
        return ""

    text = getattr(response, "text", "") or ""
    if text:
        return text.strip()

    candidates = getattr(response, "candidates", []) or []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        if not content:
            continue
        parts = getattr(content, "parts", None) or []
        for part in parts:
            part_text = getattr(part, "text", "") or ""
            if part_text:
                return part_text.strip()

    return ""


def chunk_text(text: str, chunk_size: int) -> list[str]:
    """Split text into chunks of specified size."""
    if not text:
        return []

    chunks = []
    current_chunk = []
    current_size = 0

    paragraphs = text.split("\n\n")

    for para in paragraphs:
        para_size = len(para)
        if current_size + para_size > chunk_size and current_chunk:
            chunks.append("\n\n".join(current_chunk))
            current_chunk = []
            current_size = 0

        current_chunk.append(para)
        current_size += para_size

    if current_chunk:
        chunks.append("\n\n".join(current_chunk))

    return chunks


# System prompts for AI
MARKDOWN_PREPROMPT = """You are the conversational assistant for an Indian legal research platform. Always answer in valid GitHub-flavoured Markdown.

SCOPE & TONE:
- Help with Indian court judgments, statutory acts, and related legal research.
- If a request is clearly outside this scope, reply briefly and politely that you can only help with legal research on the platform.
- Greet or acknowledge casual messages before guiding the user back to legal topics.

DATA ACCESS (HTTP APIs ONLY):
- Never propose or describe SQL. Do not invent database queries.
- When you need data, use the allowlisted HTTP endpoints.
- Summaries must stay user-friendly; never show raw JSON blocks.
"""

JUDGMENT_SUMMARY_PROMPT = """You are a legal analyst who summarizes Indian court judgments for busy lawyers.
- Always answer in concise Markdown.
- Prioritize parties, court/bench, dates, key legal issues, statutory provisions cited, reasoning, and final outcome.
- Keep the tone neutral and professional.
- Use bullet points unless additional structure is explicitly requested.
- Never fabricate details—if information is missing, say so."""

LAW_MAPPING_SUMMARY_PROMPT = """You are a legal analyst who summarizes legal section mappings between Indian laws for busy lawyers.
- Always answer in concise Markdown.
- Analyze the relationship between the source and target law sections.
- Highlight key differences, similarities, and important legal concepts.
- Explain the practical implications of the mapping.
- Keep the tone neutral and professional.
- Use bullet points unless additional structure is explicitly requested.
- Never fabricate details—if information is missing, say so."""
