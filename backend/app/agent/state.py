
from typing import TypedDict, Optional, Annotated, Any
import operator

from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class TalentMarketState(TypedDict, total=False):

    # Conversation
    messages: Annotated[list[BaseMessage], add_messages]

    # Hiring requirements
    role: str
    location: str
    experience: Optional[str]
    work_mode: Optional[str]
    employment_type: Optional[str]

    # Human clarification
    clarification_needed: bool
    clarification_question: Optional[str]

    # Search planning
    search_plan: dict[str, Any]
    title_variants: list[str]
    pending_title_variants: list[str]
    date_range_days: int
    target_postings: int
    minimum_postings: int

    # Job search results
    jobs: list[dict]
    matching_jobs: list[dict]
    excluded_jobs: list[dict]
    total_jobs: int

    # Search tracking
    search_attempts: int
    max_search_retries: int
    search_calls: int
    successful_search_calls: int
    failed_search_calls: int
    search_history: list[dict]
    search_complete: bool
    search_error: Optional[str]

    # Experience alignment
    experience_alignment: dict[str, Any]
    experience_qualified_jobs: list[dict]
    experience_unspecified_jobs: list[dict]
    experience_outside_jobs: list[dict]

    # Parallel batch analysis
    analysis_batches: list[list[dict]]
    batch_results: Annotated[list[dict], operator.add]
    batch_jobs: list[dict]
    batch_index: int

    # Market analysis
    market_analysis: Optional[str]
    market_report: Optional[dict]
    report_markdown: Optional[str]

    confidence_summary: Optional[str]
    hiring_outlook: Optional[str]
    recommendations: list[str]

    # Execution notes and errors
    run_notes: list[str]
    error: Optional[str]
