"""
Two-Stage AI Query Builder for Legal Search.

Stage 1: LLM extracts concepts, synonyms, and filters from natural language
Stage 2: Python code builds valid ES queries deterministically

This approach separates "understanding" (LLM) from "formatting" (code),
resulting in more reliable and consistent ES queries.
"""

import json
import logging
from dataclasses import dataclass
from datetime import datetime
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

TargetIndex = Literal[
    "high_court",
    "supreme_court",
    "central_acts",
    "state_acts",
    "law_mapping_bns_ipc",
    "law_mapping_bsa_iea",
    "law_mapping_bnss_crpc",
]

INDEX_CONFIG = {
    # ===== JUDGMENTS =====
    "high_court": {
        "es_index": "indian_judgments",
        "client": "judgments",
        "text_fields": ["title", "pdf_text", "court_name", "judge"],
        "date_field": "decision_date",
        "court_field": "court_name",
        "description": "High Court judgments from all Indian High Courts",
    },
    "supreme_court": {
        "es_index": "supreme_court_judgments",
        "client": "acts",
        "text_fields": ["title", "pdf_text", "description", "petitioner", "respondent", "judge", "citation"],
        "date_field": "decision_date",
        "court_field": "court",
        "description": "Supreme Court of India judgments",
    },
    # ===== ACTS/LEGISLATION =====
    "central_acts": {
        "es_index": "central_acts",
        "client": "acts",
        "text_fields": ["short_title", "long_title", "content"],
        "date_field": "enactment_date",
        "court_field": None,
        "description": "Central/Federal laws - BNS, BNSS, BSA, Constitution, etc.",
    },
    "state_acts": {
        "es_index": "state_acts",
        "client": "acts",
        "text_fields": ["short_title", "long_title", "pdf_content", "state", "department"],
        "date_field": "enactment_date",
        "court_field": None,
        "state_field": "state",
        "description": "State-level laws from Indian states (Gujarat, Maharashtra, etc.)",
    },
    # ===== LAW MAPPINGS (Old Law ↔ New Law) =====
    "law_mapping_bns_ipc": {
        "es_index": "law_mappings_bns_ipc",
        "client": "acts",
        "text_fields": ["searchable_text", "subject", "summary", "bns_section", "ipc_section", "bns_text_exact", "ipc_text_exact"],
        "date_field": None,
        "court_field": None,
        "source_field": "bns_section",
        "target_field": "ipc_section",
        "description": "BNS (Bharatiya Nyaya Sanhita) ↔ IPC (Indian Penal Code) section mappings",
    },
    "law_mapping_bsa_iea": {
        "es_index": "law_mappings_bsa_iea",
        "client": "acts",
        "text_fields": ["searchable_text", "subject", "summary", "bsa_section", "iea_section", "bsa_text_exact", "iea_text_exact"],
        "date_field": None,
        "court_field": None,
        "source_field": "bsa_section",
        "target_field": "iea_section",
        "description": "BSA (Bharatiya Sakshya Adhiniyam) ↔ IEA (Indian Evidence Act) section mappings",
    },
    "law_mapping_bnss_crpc": {
        "es_index": "law_mappings_bnss_crpc",
        "client": "acts",
        "text_fields": ["searchable_text", "subject", "summary", "bnss_section", "crpc_section", "bnss_text_exact", "crpc_text_exact"],
        "date_field": None,
        "court_field": None,
        "source_field": "bnss_section",
        "target_field": "crpc_section",
        "description": "BNSS (Bharatiya Nagarik Suraksha Sanhita) ↔ CrPC (Code of Criminal Procedure) section mappings",
    },
}

FRONTEND_BASE_URL = "https://salhakar.space"

# Legal domain synonyms - enriches LLM's knowledge
LEGAL_SYNONYMS = {
    "murder": ["homicide", "culpable homicide", "killing", "302 IPC"],
    "bail": ["anticipatory bail", "regular bail", "interim bail", "release", "custody"],
    "accused": ["defendant", "appellant", "convict", "prisoner", "offender"],
    "victim": ["deceased", "complainant", "injured", "aggrieved"],
    "dead body": ["deceased", "corpus", "mortal remains", "body"],
    "evidence": ["proof", "exhibit", "testimony", "witness"],
    "blood": ["bloodstain", "blood sample", "DNA", "forensic"],
    "property": ["land", "immovable property", "real estate", "plot"],
    "divorce": ["matrimonial", "dissolution of marriage", "separation"],
    "cheating": ["fraud", "misrepresentation", "dishonest", "420 IPC"],
    "theft": ["robbery", "dacoity", "larceny", "stolen"],
    "rape": ["sexual assault", "376 IPC", "POCSO", "outraging modesty"],
    "contract": ["agreement", "MOU", "breach of contract"],
    "compensation": ["damages", "relief", "restitution", "award"],
    "appeal": ["revision", "writ", "petition", "SLP"],
    "judgment": ["order", "decree", "verdict", "ruling"],
}


# =============================================================================
# STAGE 1: CONCEPT EXTRACTOR (LLM)
# =============================================================================

CONCEPT_EXTRACTOR_PROMPT = ChatPromptTemplate.from_template(
    '''You are a legal search query analyzer. Your job is to extract structured search concepts from natural language queries AND determine the correct database index to search.

## ⚠️ CRITICAL RULE: NEVER USE ENTIRE QUERY AS CONCEPT ⚠️
- DO NOT put the entire user query as a single concept term
- ALWAYS break down the query into individual meaningful legal terms
- Extract only: legal terms, act names, court names, person names, sections
- IGNORE: "find", "me", "of", "the", "latest", "recent", "show", "get", "want", "need"
- Example: Query "find me latest judgments from supreme court"
  → Extract: concepts: [{{"term": "judgments"}}], entities: {{"court_names": ["Supreme Court"]}}
  → NOT: concepts: [{{"term": "find me latest judgments from supreme court"}}]

## CRITICAL: INDEX SELECTION RULES
You MUST select the correct target_index based on these rules:

### JUDGMENTS (Court decisions/cases):
- **high_court**: Use for ANY High Court case/judgment (Bombay HC, Delhi HC, Gujarat HC, etc.)
  - Keywords: "case", "judgment", "verdict", "bail", "appeal", "petition", "accused", "vs", "v/s"
  - Examples: "murder case", "bail application", "property dispute case", "Aryan Khan case"

- **supreme_court**: Use ONLY for Supreme Court of India cases
  - Keywords: "Supreme Court", "SC", "SCI", "apex court", "SLP", "Supreme Court cases", "Supreme Court judgment"
  - Examples: "Supreme Court judgment on Article 370", "SC bail order", "Supreme Court cases on Article 21"
  - CRITICAL: If query mentions "Supreme Court" explicitly, ALWAYS use supreme_court index

### LEGISLATION (Laws/Acts/Statutes):
- **central_acts**: Use for CENTRAL/FEDERAL laws (applies to all of India)
  - Keywords: "BNS", "Bharatiya Nyaya Sanhita", "BNSS", "BSA", "Constitution", "Act", "law text", "section text", "what does section say", "find act", "show act", "act of"
  - Examples: "BNS Section 103", "Constitution Article 21", "what is Section 302 BNS", "find me act of BNS", "show BNS act"
  - CRITICAL: When user says "act of X" or "find act", they want LEGISLATION/STATUTES, not judgments
  - BNS synonyms: "Bharatiya Nyaya Sanhita", "BNS Act", "Bharatiya Nyaya Sanhita Act"
  - NOTE: IPC, CrPC, IEA are REPEALED - use law_mapping instead for conversions

- **state_acts**: Use for STATE-SPECIFIC laws (only applies to one state)
  - Keywords: "Gujarat Act", "Maharashtra Act", "state law", "[State Name] legislation"
  - Examples: "Gujarat Prohibition Act", "Maharashtra Rent Control Act"

### LAW MAPPINGS (Old Law ↔ New Law conversions):
- **law_mapping_bns_ipc**: Use when user asks to CONVERT/MAP between BNS and IPC
  - Keywords: "BNS equivalent of IPC", "IPC to BNS", "Section 302 IPC in BNS", "what is IPC 420 in BNS"
  - Examples: "what is Section 302 IPC in BNS", "BNS section for murder"

- **law_mapping_bsa_iea**: Use when user asks to CONVERT/MAP between BSA and IEA
  - Keywords: "BSA equivalent of IEA", "IEA to BSA", "evidence act mapping"
  - Examples: "IEA Section 65B in BSA", "BSA equivalent of hearsay"

- **law_mapping_bnss_crpc**: Use when user asks to CONVERT/MAP between BNSS and CrPC
  - Keywords: "BNSS equivalent of CrPC", "CrPC to BNSS", "procedure mapping"
  - Examples: "CrPC Section 154 in BNSS", "FIR section in new law"

## DECISION FLOWCHART:
1. Is user asking about a CASE/JUDGMENT? → high_court or supreme_court
2. Is user asking about LAW TEXT (what a section says)? → central_acts or state_acts
3. Is user asking to CONVERT old law to new law (or vice versa)? → law_mapping_*
4. Does query mention a specific STATE's law? → state_acts
5. Default for case searches → high_court

## Your Task
Analyze the user's query and extract:
1. **target_index** - CRITICAL: Which database to search (see rules above)
2. **Core concepts** - The main things they're searching for (EXCLUDE filler words and time/sorting words)
3. **Synonyms** - Alternative terms for each concept (legal terminology)
4. **Entities** - Specific names, courts, judges, case numbers
5. **Filters** - Time period, court type, case type

## CRITICAL: EXCLUDE FILLER WORDS FROM CONCEPTS
- Filler words to IGNORE: "find", "me", "of", "the", "a", "an", "show", "get", "want", "need", "from"
- Time/sorting words to IGNORE: "latest", "recent", "newest", "oldest", "landmark"
- Extract ONLY the meaningful legal terms - break down the query into individual terms
- NEVER use the entire query as a single concept term
- Example: "find me latest judgments from supreme court" 
  → WRONG: concepts: [{{"term": "find me latest judgments from supreme court", ...}}]
  → CORRECT: concepts: [{{"term": "judgments", "synonyms": ["cases", "verdicts"], ...}}], entities: {{"court_names": ["Supreme Court"]}}, sort_preference: "newest"
- Example: "find me act of bns"
  → WRONG: concepts: [{{"term": "find me act of bns", ...}}]
  → CORRECT: concepts: [{{"term": "BNS", "synonyms": ["Bharatiya Nyaya Sanhita"], ...}}, {{"term": "act", "synonyms": ["legislation"], ...}}]

## CRITICAL: EXCLUDE TIME/SORTING WORDS FROM CONCEPTS
- Words like "latest", "recent", "newest", "oldest", "landmark" are SORTING INSTRUCTIONS
- Do NOT include them in the concepts array
- Instead: Set sort_preference and date_from appropriately
- Example: "latest cases" → concepts: [{{"term": "cases", ...}}], sort_preference: "newest", date_from: "2024-12-21"
- Example: "recent judgments" → concepts: [{{"term": "judgments", ...}}], sort_preference: "newest", date_from: "2024-12-21"

## CRITICAL: TIME/SORTING KEYWORDS
When user says "latest", "recent", "newest", "oldest", "landmark":
- These are SORTING INSTRUCTIONS, NOT search terms
- Do NOT include them in concepts array
- Set sort_preference: "newest" for latest/recent, "oldest" for oldest/landmark
- Set date_from: Calculate appropriate date (e.g., "latest" = 1 year ago, "recent" = 6 months ago)
- Example: "latest cases" → sort_preference: "newest", date_from: "2024-12-21" (1 year ago), concepts: ["cases"] only

## Legal Domain Knowledge
Common synonyms in Indian legal context:
- murder → homicide, culpable homicide, 302 IPC, 103 BNS
- accused → defendant, appellant, convict
- victim → deceased, complainant, injured party
- bail → anticipatory bail, regular bail, custody
- evidence → proof, exhibit, testimony
- dead body → deceased, corpus, mortal remains
- property → land, immovable property, real estate
- blood → bloodstain, blood sample, DNA, forensic

## Output Format
Return ONLY valid JSON (no markdown):
{{
  "target_index": "high_court" | "supreme_court" | "central_acts" | "state_acts" | "law_mapping_bns_ipc" | "law_mapping_bsa_iea" | "law_mapping_bnss_crpc",
  "index_reason": "Brief explanation of why this index was chosen",
  "concepts": [
    {{
      "term": "main term",
      "synonyms": ["synonym1", "synonym2"],
      "is_phrase": true/false,
      "boost": 1.0-3.0
    }}
  ],
  "relationship_phrases": [
    "phrases that capture relationships between concepts"
  ],
  "entities": {{
    "person_names": ["name1"],
    "court_names": ["Bombay High Court"],
    "judges": ["Justice X"],
    "case_numbers": ["BA/123/2021"],
    "sections": ["Section 302", "IPC"],
    "state_names": ["Gujarat", "Maharashtra"]
  }},
  "filters": {{
    "date_from": "YYYY-MM-DD" or null,
    "date_to": "YYYY-MM-DD" or null,
    "case_type": "criminal" | "civil" | "constitutional" | null
  }},
  "context_terms": ["forensic", "DNA", "murder"],
  "sort_preference": "relevance" | "newest" | "oldest",
  "query_complexity": "simple" | "medium" | "complex",
  "search_intent": {{
    "primary_field": "content" | "title" | "judge" | "court_name",
    "field_boosts": {{
      "title": 1.0-5.0,
      "content": 1.0-5.0,
      "judge": 1.0-5.0,
      "court_name": 1.0-5.0,
      "sections": 1.0-5.0
    }}
  }}
}}

## CRITICAL: SEARCH INTENT DETECTION
Detect what the user is primarily searching for and set field boosts accordingly:
- If searching by CASE TITLE or party names → boost title (4.0-5.0), reduce content (1.0-1.5)
- If searching by JUDGE name → boost judge (4.0-5.0), title (2.0), reduce content (1.0)
- If searching by COURT → boost court_name (4.0), title (2.0), reduce content (1.0)
- If searching by CONTENT/legal issue → boost content (3.0), title (2.0), default everything else
- If searching by SECTION number → boost sections (4.0), content (2.0), title (1.5)

Examples of intent detection:
- "Salman Khan black buck case" → primary_field: "title", boost title: 5.0, content: 1.0
- "cases by Justice Kathawalla" → primary_field: "judge", boost judge: 5.0, title: 2.0, content: 1.0
- "Delhi High Court cases" → primary_field: "court_name", boost court_name: 4.5, title: 2.0, content: 1.0
- "murder cases blood evidence" → primary_field: "content", boost content: 3.5, title: 2.0
- "Section 302 IPC cases" → primary_field: "sections", boost sections: 4.5, content: 2.5, title: 1.5

## Examples

Query: "recent murder cases where blood of accused was found on dead body"
{{
  "target_index": "high_court",
  "index_reason": "User asking for CASES (judgments), not law text or mappings",
  "concepts": [
    {{"term": "blood", "synonyms": ["bloodstain", "blood sample", "DNA"], "is_phrase": false, "boost": 2.0}},
    {{"term": "accused", "synonyms": ["defendant", "convict", "appellant"], "is_phrase": false, "boost": 1.5}},
    {{"term": "dead body", "synonyms": ["deceased", "victim", "corpus"], "is_phrase": true, "boost": 2.0}},
    {{"term": "murder", "synonyms": ["homicide", "culpable homicide"], "is_phrase": false, "boost": 2.0}}
  ],
  "relationship_phrases": ["blood of accused", "blood found on body", "blood stained clothes of accused"],
  "entities": {{"person_names": [], "court_names": [], "judges": [], "case_numbers": [], "sections": [], "state_names": []}},
  "filters": {{"date_from": "2024-12-21", "date_to": null, "case_type": "criminal"}},
  "context_terms": ["murder", "forensic", "evidence"],
  "sort_preference": "newest",
  "query_complexity": "complex",
  "search_intent": {{
    "primary_field": "content",
    "field_boosts": {{"title": 2.0, "content": 3.5, "judge": 1.0, "court_name": 1.0, "sections": 2.0}}
  }}
}}

Query: "What is Section 302 IPC in BNS"
{{
  "target_index": "law_mapping_bns_ipc",
  "index_reason": "User asking to CONVERT IPC section to BNS equivalent - this is a mapping query",
  "concepts": [
    {{"term": "Section 302", "synonyms": ["302 IPC", "murder section"], "is_phrase": true, "boost": 3.0}},
    {{"term": "murder", "synonyms": ["homicide", "culpable homicide"], "is_phrase": false, "boost": 2.0}}
  ],
  "relationship_phrases": [],
  "entities": {{"person_names": [], "court_names": [], "judges": [], "case_numbers": [], "sections": ["Section 302", "IPC"], "state_names": []}},
  "filters": {{"date_from": null, "date_to": null, "case_type": null}},
  "context_terms": ["IPC", "BNS", "mapping", "equivalent"],
  "sort_preference": "relevance",
  "query_complexity": "simple"
}}

Query: "Gujarat Prohibition Act sections on liquor"
{{
  "target_index": "state_acts",
  "index_reason": "User asking about a STATE-specific law (Gujarat), not central law",
  "concepts": [
    {{"term": "prohibition", "synonyms": ["liquor ban", "alcohol prohibition"], "is_phrase": false, "boost": 2.5}},
    {{"term": "liquor", "synonyms": ["alcohol", "intoxicating drink"], "is_phrase": false, "boost": 2.0}}
  ],
  "relationship_phrases": [],
  "entities": {{"person_names": [], "court_names": [], "judges": [], "case_numbers": [], "sections": [], "state_names": ["Gujarat"]}},
  "filters": {{"date_from": null, "date_to": null, "case_type": null}},
  "context_terms": ["prohibition", "Gujarat", "state law"],
  "sort_preference": "relevance",
  "query_complexity": "simple"
}}

Query: "Supreme Court judgment on Article 21 right to life"
{{
  "target_index": "supreme_court",
  "index_reason": "User explicitly mentions Supreme Court - search SC judgments",
  "concepts": [
    {{"term": "Article 21", "synonyms": ["right to life", "fundamental right"], "is_phrase": true, "boost": 3.0}},
    {{"term": "right to life", "synonyms": ["life and liberty", "personal liberty"], "is_phrase": true, "boost": 2.5}}
  ],
  "relationship_phrases": [],
  "entities": {{"person_names": [], "court_names": ["Supreme Court"], "judges": [], "case_numbers": [], "sections": ["Article 21"], "state_names": []}},
  "filters": {{"date_from": null, "date_to": null, "case_type": "constitutional"}},
  "context_terms": ["Constitution", "fundamental rights"],
  "sort_preference": "relevance",
  "query_complexity": "medium"
}}

Query: "CrPC Section 154 FIR in new law BNSS"
{{
  "target_index": "law_mapping_bnss_crpc",
  "index_reason": "User asking to find CrPC section equivalent in BNSS - this is a mapping query",
  "concepts": [
    {{"term": "Section 154", "synonyms": ["FIR section", "first information report"], "is_phrase": true, "boost": 3.0}},
    {{"term": "FIR", "synonyms": ["first information report", "complaint"], "is_phrase": false, "boost": 2.0}}
  ],
  "relationship_phrases": [],
  "entities": {{"person_names": [], "court_names": [], "judges": [], "case_numbers": [], "sections": ["Section 154", "CrPC"], "state_names": []}},
  "filters": {{"date_from": null, "date_to": null, "case_type": null}},
  "context_terms": ["CrPC", "BNSS", "mapping", "FIR"],
  "sort_preference": "relevance",
  "query_complexity": "simple"
}}

Query: "need latest high court cases"
{{
  "target_index": "high_court",
  "index_reason": "User asking for High Court cases with 'latest' keyword - 'latest' is sorting instruction, not search term",
  "concepts": [
    {{"term": "high court cases", "synonyms": ["judgments", "verdicts", "cases"], "is_phrase": true, "boost": 2.0}}
  ],
  "relationship_phrases": [],
  "entities": {{"person_names": [], "court_names": [], "judges": [], "case_numbers": [], "sections": [], "state_names": []}},
  "filters": {{"date_from": "2024-12-21", "date_to": null, "case_type": null}},
  "context_terms": [],
  "sort_preference": "newest",
  "query_complexity": "simple"
}}

Query: "find me act of bns"
{{
  "target_index": "central_acts",
  "index_reason": "User asking for ACT/LEGISLATION (BNS), not a judgment or case",
  "concepts": [
    {{"term": "BNS", "synonyms": ["Bharatiya Nyaya Sanhita", "Bharatiya Nyaya Sanhita Act", "BNS Act"], "is_phrase": false, "boost": 3.0}},
    {{"term": "act", "synonyms": ["legislation", "statute", "law"], "is_phrase": false, "boost": 2.0}}
  ],
  "relationship_phrases": ["BNS act", "Bharatiya Nyaya Sanhita"],
  "entities": {{"person_names": [], "court_names": [], "judges": [], "case_numbers": [], "sections": [], "state_names": []}},
  "filters": {{"date_from": null, "date_to": null, "case_type": null}},
  "context_terms": ["BNS", "Bharatiya Nyaya Sanhita", "legislation"],
  "sort_preference": "relevance",
  "query_complexity": "simple"
}}

Query: "find me latest judgments from supreme court"
{{
  "target_index": "supreme_court",
  "index_reason": "User asking for latest Supreme Court judgments - 'latest' is sorting instruction, not search term",
  "concepts": [
    {{"term": "judgments", "synonyms": ["cases", "verdicts", "decisions"], "is_phrase": false, "boost": 2.0}}
  ],
  "relationship_phrases": [],
  "entities": {{"person_names": [], "court_names": ["Supreme Court"], "judges": [], "case_numbers": [], "sections": [], "state_names": []}},
  "filters": {{"date_from": "2024-12-21", "date_to": null, "case_type": null}},
  "context_terms": [],
  "sort_preference": "newest",
  "query_complexity": "simple",
  "search_intent": {{
    "primary_field": "content",
    "field_boosts": {{"title": 2.0, "content": 2.5, "judge": 1.0, "court_name": 2.0, "sections": 1.0}}
  }}
}}

Query: "Salman Khan black buck case"
{{
  "target_index": "high_court",
  "index_reason": "User asking for a specific case by party name - search judgments",
  "concepts": [
    {{"term": "black buck", "synonyms": ["blackbuck", "endangered species"], "is_phrase": true, "boost": 2.5}}
  ],
  "relationship_phrases": [],
  "entities": {{"person_names": ["Salman Khan"], "court_names": [], "judges": [], "case_numbers": [], "sections": [], "state_names": []}},
  "filters": {{"date_from": null, "date_to": null, "case_type": "criminal"}},
  "context_terms": ["wildlife", "poaching"],
  "sort_preference": "relevance",
  "query_complexity": "simple",
  "search_intent": {{
    "primary_field": "title",
    "field_boosts": {{"title": 5.0, "content": 1.0, "judge": 1.0, "court_name": 1.5, "sections": 1.0}}
  }}
}}

Query: "cases by Justice Kathawalla"
{{
  "target_index": "high_court",
  "index_reason": "User asking for cases by a specific judge",
  "concepts": [],
  "relationship_phrases": [],
  "entities": {{"person_names": [], "court_names": [], "judges": ["Justice Kathawalla"], "case_numbers": [], "sections": [], "state_names": []}},
  "filters": {{"date_from": null, "date_to": null, "case_type": null}},
  "context_terms": [],
  "sort_preference": "relevance",
  "query_complexity": "simple",
  "search_intent": {{
    "primary_field": "judge",
    "field_boosts": {{"title": 2.0, "content": 1.0, "judge": 5.0, "court_name": 1.0, "sections": 1.0}}
  }}
}}

Query: "Delhi High Court cases of 2024"
{{
  "target_index": "high_court",
  "index_reason": "User asking for cases from a specific court",
  "concepts": [],
  "relationship_phrases": [],
  "entities": {{"person_names": [], "court_names": ["Delhi High Court"], "judges": [], "case_numbers": [], "sections": [], "state_names": ["Delhi"]}},
  "filters": {{"date_from": "2024-01-01", "date_to": "2024-12-31", "case_type": null}},
  "context_terms": [],
  "sort_preference": "relevance",
  "query_complexity": "simple",
  "search_intent": {{
    "primary_field": "court_name",
    "field_boosts": {{"title": 2.0, "content": 1.0, "judge": 1.0, "court_name": 4.5, "sections": 1.0}}
  }}
}}

## Today's Date: {today_date}

## User Query: "{user_query}"

Analyze and extract concepts (remember: choose target_index carefully!):'''
)


# =============================================================================
# STAGE 2: ES QUERY BUILDER (Python - No LLM)
# =============================================================================

@dataclass
class QueryAnalysis:
    """Structured output from Stage 1."""
    concepts: List[Dict]
    entities: Dict
    filters: Dict
    context_terms: List[str]
    sort_preference: str
    query_complexity: str


class ESQueryBuilder:
    """
    Deterministic ES query builder.
    Takes structured concepts and builds valid ES queries.
    No LLM involved - just templates and logic.
    """

    def __init__(self, target_index: TargetIndex):
        self.target_index = target_index
        self.config = INDEX_CONFIG[target_index]

        # Determine primary text field based on index type
        if target_index in ["high_court", "supreme_court"]:
            self.primary_field = "pdf_text"
        elif target_index == "central_acts":
            self.primary_field = "content"
        elif target_index == "state_acts":
            self.primary_field = "pdf_content"
        elif target_index.startswith("law_mapping"):
            self.primary_field = "searchable_text"
        else:
            self.primary_field = "content"

        self.court_field = self.config.get("court_field")
        self.state_field = self.config.get("state_field")
        self.source_field = self.config.get("source_field")  # For law mappings
        self.target_field = self.config.get("target_field")  # For law mappings

    def build(self, analysis: Dict[str, Any], size: int = 20) -> Dict[str, Any]:
        """Build ES query from analysis."""
        must_clauses = []
        should_clauses = []
        filter_clauses = []

        # 0. Build relationship phrase clauses (HIGH PRIORITY - captures semantic relationships)
        relationship_phrases = analysis.get("relationship_phrases", [])
        if relationship_phrases:
            # At least one relationship phrase should match (with high boost)
            rel_should = []
            for phrase in relationship_phrases:
                if phrase:
                    rel_should.append({
                        "match_phrase": {
                            self.primary_field: {
                                "query": phrase,
                                "boost": 4.0,  # High boost for relationship matches
                                "slop": 3  # Allow some word distance
                            }
                        }
                    })
            if rel_should:
                # Add as SHOULD with high boost - improves ranking for relevant docs
                should_clauses.extend(rel_should)

        # Extract search_intent for field boosts
        search_intent = analysis.get("search_intent", {})
        field_boosts = search_intent.get("field_boosts", {})

        # 1. Build concept clauses (MUST match at least one synonym per concept)
        for concept in analysis.get("concepts", []):
            clause = self._build_concept_clause(concept, field_boosts)
            if clause:
                must_clauses.append(clause)

        # 2. Build entity clauses
        entity_clauses = self._build_entity_clauses(analysis.get("entities", {}), field_boosts)
        must_clauses.extend(entity_clauses)

        # 3. Build context boosting (SHOULD - optional but boosts score)
        for term in analysis.get("context_terms", []):
            should_clauses.append({
                "match": {
                    self.primary_field: {
                        "query": term,
                        "boost": 1.5
                    }
                }
            })

        # 4. Build filters (dates, etc.)
        filter_clauses = self._build_filters(analysis.get("filters", {}))

        # 5. Assemble final query
        bool_query = {}
        if must_clauses:
            bool_query["must"] = must_clauses
        if should_clauses:
            bool_query["should"] = should_clauses
        if filter_clauses:
            bool_query["filter"] = filter_clauses

        # Handle empty query
        if not bool_query:
            bool_query = {"must": [{"match_all": {}}]}

        # 6. Build sort
        sort = self._build_sort(analysis.get("sort_preference", "relevance"))

        return {
            "query": {"bool": bool_query},
            "sort": sort,
            "size": size,
            "highlight": {
                "fields": {
                    self.primary_field: {
                        "fragment_size": 150,
                        "number_of_fragments": 2,
                        "max_analyzed_offset": 500000
                    },
                    "title": {}
                },
                "pre_tags": ["**"],
                "post_tags": ["**"],
                "max_analyzed_offset": 500000
            },
            "_source": True
        }

    def _build_concept_clause(self, concept: Dict, field_boosts: Optional[Dict] = None) -> Optional[Dict]:
        """Build a clause for a single concept with synonyms.
        
        Args:
            concept: Concept dictionary with term, synonyms, is_phrase, boost
            field_boosts: Optional dictionary of field-specific boosts from search_intent
        """
        term = concept.get("term", "")
        synonyms = concept.get("synonyms", [])
        is_phrase = concept.get("is_phrase", False)
        boost = concept.get("boost", 1.0)

        if not term:
            return None

        # Get field boosts from search_intent (default to standard values if not provided)
        if field_boosts:
            content_boost = field_boosts.get("content", 1.0)
            title_boost = field_boosts.get("title", 1.5)
        else:
            content_boost = 1.0
            title_boost = 1.5

        all_terms = [term] + synonyms
        should_clauses = []

        for t in all_terms:
            if is_phrase:
                # Use match_phrase for exact phrases
                should_clauses.append({
                    "match_phrase": {
                        self.primary_field: {
                            "query": t,
                            "boost": boost * content_boost
                        }
                    }
                })
                # Also search in title
                should_clauses.append({
                    "match_phrase": {
                        "title": {
                            "query": t,
                            "boost": boost * title_boost
                        }
                    }
                })
            else:
                # Use match for individual terms
                should_clauses.append({
                    "match": {
                        self.primary_field: {
                            "query": t,
                            "boost": boost * content_boost
                        }
                    }
                })

        return {
            "bool": {
                "should": should_clauses,
                "minimum_should_match": 1
            }
        }

    def _build_entity_clauses(self, entities: Dict, field_boosts: Optional[Dict] = None) -> List[Dict]:
        """Build clauses for named entities.

        Multiple items of same type use OR logic (e.g., Bombay OR Delhi court).
        
        Args:
            entities: Dictionary of entity types and values
            field_boosts: Optional dictionary of field-specific boosts from search_intent
        """
        clauses = []

        # Get field boosts from search_intent (default to standard values if not provided)
        if field_boosts:
            title_boost = field_boosts.get("title", 3.0)
            content_boost = field_boosts.get("content", 1.5)
            judge_boost = field_boosts.get("judge", 2.0)
            court_boost = field_boosts.get("court_name", 2.0)
            section_boost = field_boosts.get("sections", 2.0)
        else:
            title_boost = 3.0
            content_boost = 1.5
            judge_boost = 2.0
            court_boost = 2.0
            section_boost = 2.0

        # Person names - search in title and content (OR if multiple)
        person_names = [n for n in entities.get("person_names", []) if n]
        if person_names:
            if len(person_names) == 1:
                name = person_names[0]
                clauses.append({
                    "bool": {
                        "should": [
                            {"match_phrase": {"title": {"query": name, "boost": title_boost}}},
                            {"match": {"title": {"query": name, "fuzziness": "AUTO", "boost": title_boost * 0.7}}},
                            {"match_phrase": {self.primary_field: {"query": name, "boost": content_boost}}}
                        ],
                        "minimum_should_match": 1
                    }
                })
            else:
                # Multiple names - OR logic
                should_clauses = []
                for name in person_names:
                    should_clauses.append({"match_phrase": {"title": {"query": name, "boost": title_boost}}})
                    should_clauses.append({"match_phrase": {self.primary_field: {"query": name, "boost": content_boost}}})
                clauses.append({"bool": {"should": should_clauses, "minimum_should_match": 1}})

        # Court names - OR if multiple (e.g., "Bombay or Delhi")
        # Use correct field name for each index (court_name for HC, court for SC)
        court_names = [c for c in entities.get("court_names", []) if c]
        if court_names and self.court_field:
            if len(court_names) == 1:
                clauses.append({
                    "match_phrase": {self.court_field: {"query": court_names[0], "boost": court_boost}}
                })
            else:
                # Multiple courts - OR logic
                should_clauses = [
                    {"match_phrase": {self.court_field: {"query": court, "boost": court_boost}}}
                    for court in court_names
                ]
                clauses.append({"bool": {"should": should_clauses, "minimum_should_match": 1}})

        # Judges - OR if multiple
        judges = [j for j in entities.get("judges", []) if j]
        if judges:
            if len(judges) == 1:
                clauses.append({
                    "match": {"judge": {"query": judges[0], "fuzziness": "AUTO", "boost": judge_boost}}
                })
            else:
                should_clauses = [
                    {"match": {"judge": {"query": judge, "fuzziness": "AUTO", "boost": judge_boost}}}
                    for judge in judges
                ]
                clauses.append({"bool": {"should": should_clauses, "minimum_should_match": 1}})

        # Sections - OR if multiple
        sections = [s for s in entities.get("sections", []) if s]
        if sections:
            should_clauses = [
                {"match_phrase": {self.primary_field: {"query": section, "boost": section_boost}}}
                for section in sections
            ]
            if len(should_clauses) == 1:
                clauses.append(should_clauses[0])
            else:
                clauses.append({"bool": {"should": should_clauses, "minimum_should_match": 1}})

        return clauses

    def _build_filters(self, filters: Dict) -> List[Dict]:
        """Build filter clauses for dates, etc.

        The LLM calculates actual dates - we just use date_from/date_to directly.
        No hardcoded time period logic needed.
        """
        filter_clauses = []
        date_field = self.config["date_field"]

        # Use date_from and date_to directly from LLM analysis
        date_from = filters.get("date_from")
        date_to = filters.get("date_to")

        if date_from or date_to:
            date_range = {}
            if date_from:
                date_range["gte"] = date_from
            if date_to:
                date_range["lte"] = date_to
            filter_clauses.append({"range": {date_field: date_range}})

        return filter_clauses

    def _build_sort(self, preference: str) -> List[Dict]:
        """Build sort clause."""
        date_field = self.config.get("date_field")

        # Handle indices without date_field (e.g., law_mappings)
        if not date_field:
            return [{"_score": {"order": "desc"}}]

        if preference == "newest":
            return [
                {date_field: {"order": "desc", "missing": "_last"}},
                {"_score": {"order": "desc"}}
            ]
        elif preference == "oldest":
            return [
                {date_field: {"order": "asc", "missing": "_last"}},
                {"_score": {"order": "desc"}}
            ]
        else:  # relevance
            return [
                {"_score": {"order": "desc"}},
                {date_field: {"order": "desc", "missing": "_last"}}
            ]


# =============================================================================
# ES CLIENTS
# =============================================================================

_judgments_client: Optional[Elasticsearch] = None
_acts_client: Optional[Elasticsearch] = None


def get_judgments_client() -> Elasticsearch:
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


def get_client(target_index: TargetIndex) -> Elasticsearch:
    config = INDEX_CONFIG[target_index]
    if config["client"] == "judgments":
        return get_judgments_client()
    return get_acts_client()


# =============================================================================
# MAIN PIPELINE
# =============================================================================

class TwoStagePipeline:
    """
    Two-stage search pipeline:
    Stage 1: LLM extracts concepts
    Stage 2: Python builds ES query
    """

    def __init__(self):
        self.llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0,
            groq_api_key=settings.groq_api_key,
            max_tokens=1500,
        )
        self.extractor_chain = CONCEPT_EXTRACTOR_PROMPT | self.llm | JsonOutputParser()

    async def extract_concepts(self, query: str) -> Dict[str, Any]:
        """Stage 1: Extract concepts using LLM."""
        today = datetime.now().strftime("%Y-%m-%d")

        try:
            result = await self.extractor_chain.ainvoke({
                "user_query": query,
                "today_date": today
            })
            logger.info(f"Extracted concepts: {json.dumps(result, indent=2)}")
            return result
        except Exception as e:
            logger.error(f"Concept extraction failed: {e}")
            # Fallback: simple extraction
            return {
                "concepts": [{"term": query, "synonyms": [], "is_phrase": False, "boost": 1.0}],
                "entities": {"person_names": [], "court_names": [], "judges": [], "case_numbers": [], "sections": []},
                "filters": {"time_period": None},
                "context_terms": [],
                "sort_preference": "relevance",
                "query_complexity": "simple"
            }

    def build_query(self, analysis: Dict[str, Any], target_index: TargetIndex, size: int = 20) -> Dict[str, Any]:
        """Stage 2: Build ES query from concepts."""
        builder = ESQueryBuilder(target_index)
        return builder.build(analysis, size)

    async def search(
        self,
        query: str,
        target_index: Optional[TargetIndex] = None,
        size: int = 20
    ) -> Dict[str, Any]:
        """Execute full two-stage pipeline."""

        # Stage 1: Extract concepts
        logger.info(f"Stage 1: Extracting concepts from '{query[:50]}...'")
        analysis = await self.extract_concepts(query)

        # Determine target index from analysis if not specified
        # Check both target_index (from LLM) and filters.court_type (legacy)
        suggested_index = analysis.get("target_index")
        if not suggested_index:
            suggested_index = analysis.get("filters", {}).get("court_type")
        
        # Use suggested index from analysis, or fallback to provided/default
        if suggested_index and suggested_index in INDEX_CONFIG:
            target_index = suggested_index
            logger.info(f"Auto-selected target_index: {target_index} (from analysis)")
        elif target_index is None:
            # Default fallback if no suggestion and none provided
            target_index = "high_court"
            logger.info(f"Using default target_index: {target_index}")

        # Stage 2: Build ES query
        logger.info(f"Stage 2: Building ES query for {target_index}")
        es_query = self.build_query(analysis, target_index, size)

        # Execute query
        client = get_client(target_index)
        es_index = INDEX_CONFIG[target_index]["es_index"]

        try:
            response = client.search(index=es_index, body=es_query)

            hits = response.get("hits", {})
            total = hits.get("total", {})
            total_count = total.get("value", 0) if isinstance(total, dict) else total

            # Format results
            results = self._format_results(hits.get("hits", []), target_index)

            return {
                "success": True,
                "query": query,
                "analysis": analysis,
                "es_query": es_query,
                "results": results,
                "total_count": total_count,
                "returned_count": len(results),
                "took_ms": response.get("took", 0),
                "target_index": target_index
            }

        except Exception as e:
            logger.error(f"ES search failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "query": query,
                "analysis": analysis,
                "es_query": es_query,
                "results": [],
                "total_count": 0
            }

    def _format_results(self, hits: List[Dict], target_index: TargetIndex) -> List[Dict]:
        """Format ES hits into clean results."""
        results = []

        for hit in hits:
            source = hit.get("_source", {})
            doc_id = source.get("id") or hit.get("_id")
            highlights = hit.get("highlight", {})

            # Get best highlight snippet
            snippet = ""
            for field in ["pdf_text", "content", "title"]:
                if field in highlights and highlights[field]:
                    snippet = highlights[field][0]
                    break

            # Generate URL based on target_index
            url = None
            if doc_id:
                if target_index == "high_court":
                    url = f"{FRONTEND_BASE_URL}/judgment/high-court/{doc_id}"
                elif target_index == "supreme_court":
                    url = f"{FRONTEND_BASE_URL}/judgment/supreme-court/{doc_id}"
                elif target_index == "central_acts":
                    url = f"{FRONTEND_BASE_URL}/acts/central/{doc_id}"
                elif target_index == "state_acts":
                    url = f"{FRONTEND_BASE_URL}/acts/state/{doc_id}"
                else:
                    url = f"{FRONTEND_BASE_URL}/judgment/{doc_id}"

            result = {
                "id": doc_id,
                "title": source.get("title") or source.get("short_title", "Untitled"),
                "court": source.get("court_name") or source.get("court", ""),
                "judge": source.get("judge", ""),
                "date": source.get("decision_date") or source.get("enactment_date", ""),
                "url": url,
                "snippet": snippet,
                "score": hit.get("_score")
            }

            # Add petitioner/respondent for supreme court
            if target_index == "supreme_court":
                result["petitioner"] = source.get("petitioner", "")
                result["respondent"] = source.get("respondent", "")
                result["citation"] = source.get("citation", "")

            results.append(result)

        return results


# =============================================================================
# PUBLIC API
# =============================================================================

_pipeline: Optional[TwoStagePipeline] = None


def get_pipeline() -> TwoStagePipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = TwoStagePipeline()
    return _pipeline


async def smart_search(
    query: str,
    target_index: Optional[TargetIndex] = None,
    size: int = 20
) -> Dict[str, Any]:
    """
    Execute a smart two-stage legal search.

    Args:
        query: Natural language search query
        target_index: Target index (None = auto-select from analysis, or high_court, supreme_court, central_acts)
        size: Max results to return

    Returns:
        Search results with citations and analysis
    """
    pipeline = get_pipeline()
    return await pipeline.search(query, target_index, size)


def format_results_for_display(result: Dict[str, Any]) -> str:
    """Format search results for clean display."""
    if not result.get("success"):
        return f"Search failed: {result.get('error', 'Unknown error')}"

    lines = []
    lines.append(f"Found {result['total_count']} results ({result['took_ms']}ms)")
    lines.append(f"Showing top {result['returned_count']}")
    lines.append("")

    for i, r in enumerate(result["results"], 1):
        title = r["title"][:70] + "..." if len(r["title"]) > 70 else r["title"]
        lines.append(f"{i}. {title}")
        lines.append(f"   Court: {r['court']} | Date: {r['date']}")
        if r.get("url"):
            lines.append(f"   URL: {r['url']}")
        if r.get("snippet"):
            snippet = r["snippet"][:150] + "..." if len(r["snippet"]) > 150 else r["snippet"]
            lines.append(f"   Snippet: {snippet}")
        lines.append("")

    return "\n".join(lines)
