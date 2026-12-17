"""
Pydantic models for API request and response validation.

This file defines the data structures used by the backend API.
The goal is to keep all request/response formats in one place,
so the main app logic stays clean and easier to maintain.

Think of this file as:
- the "API contract"
- the schema that describes what the frontend sends and receives
"""

from typing import List, Dict, Any, Literal, Optional
from pydantic import BaseModel, Field
from .core.config import settings


# -------------------- Ingestion request model --------------------

class IngestRequest(BaseModel):
    """
    Describes what the user sends when requesting new paper ingestion
    from the arXiv API.
    """

    # Search topic for arXiv (e.g. "explainable ai")
    query: str = Field(
        ...,
        min_length=1,
        description="Search topic for arXiv papers"
    )

    # Scope defines where arXiv should search:
    # - titles
    # - abstracts
    # - all metadata
    scope: Literal["titles", "abstracts", "all"] = Field(
        "abstracts",
        description="Search scope: titles | abstracts | all"
    )

    # Maximum number of papers to fetch
    max_results: int = Field(
        200,
        ge=1,
        le=2000,
        description="Max number of papers to ingest"
    )


# --------------------- Reindex request model ---------------------

class ReindexRequest(BaseModel):
    """
    Controls how text is chunked before indexing.
    These settings influence search quality and performance.
    """

    # Maximum number of tokens per text chunk
    max_tokens: int = Field(
        224,
        ge=64,
        le=512,
        description="Chunk size in tokens"
    )

    # Overlap between chunks to preserve context
    overlap_tokens: int = Field(
        32,
        ge=0,
        le=128,
        description="Token overlap between chunks"
    )


# -------------------- Search request model -------------------

class SearchRequest(BaseModel):
    """
    Defines what the user sends when performing a search query.
    """

    # The actual search text typed by the user
    query: str = Field(
        ...,
        min_length=1,
        description="User search query"
    )

    # How many results to return
    top_k: int = Field(
        settings.TOP_K_DEFAULT,
        ge=1,
        le=50,
        description="Number of results (distinct papers) to return"
    )

    # Hybrid weighting parameter:
    # 1.0 = fully semantic
    # 0.0 = fully lexical (BM25)
    alpha: float = Field(
        settings.ALPHA_DEFAULT,
        ge=0.0,
        le=1.0,
        description="Hybrid weighting between semantic and lexical search"
    )



# -------------------- Paper result model --------------------

class Paper(BaseModel):
    """
    Represents a single paper in the search results.
    This structure is returned to the frontend UI.
    """

    # Paper metadata
    title: str
    summary: str
    authors: List[str]

    # Publication info
    published: str
    updated: str

    # External links
    abs_url: str
    pdf_url: str

    # Final ranking score (after hybrid merging)
    score: float

    # Explainability block:
    # contains details about semantic vs lexical contributions
    explain: Dict[str, Any]


# -------------------- Search response wrapper -----------------------

class SearchResponse(BaseModel):
    """
    The full API response returned after a search request.
    """

    # List of ranked papers
    items: List[Paper]


# -------------------- RAG (ask) request model --------------------

class AskRequest(BaseModel):
    """
    A natural-language question answered from the indexed papers (RAG).
    Retrieval uses the same hybrid search as /search.
    """

    question: str = Field(
        ...,
        min_length=1,
        description="User question"
    )

    # Number of distinct papers passed to the LLM as context
    top_k: int = Field(
        settings.RAG_TOP_K,
        ge=1,
        le=20,
        description="Number of source papers used as context"
    )

    # Same meaning as in SearchRequest
    alpha: float = Field(
        settings.RAG_ALPHA,
        ge=0.0,
        le=1.0,
        description="Hybrid weighting between semantic and lexical retrieval"
    )


# -------------------- RAG source model --------------------

class RagSource(Paper):
    """
    A paper used as context for the answer.
    Same fields as Paper, plus citation info.
    """

    # Citation number used in the answer text, e.g. [1]
    ref: int

    # True if the answer actually cites this source
    cited: bool


# -------------------- RAG response model --------------------

class AskResponse(BaseModel):
    """
    Generated answer + the sources it was grounded on.
    """

    answer: str

    # LLM that generated the answer (None if no LLM call was needed)
    model: Optional[str] = None

    sources: List[RagSource]
