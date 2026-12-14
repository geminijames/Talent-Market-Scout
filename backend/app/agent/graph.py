
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Send

from app.agent.state import TalentMarketState

from app.agent.nodes import (
    intake_node,
    search_plan_node,
    agent_node,
    collect_jobs_node,
    retry_search_node,
    prepare_batches_node,
    analyze_batch_node,
    aggregate_analysis_node,
    filter_relevant_jobs,
)


# ==================================================
# 1. ROUTING AFTER JOB COLLECTION
# ==================================================

def route_after_search(state: TalentMarketState):
    jobs = state.get("jobs", [])
    role = state.get("role", "")

    minimum = state.get("minimum_postings", 10)
    attempts = state.get("search_attempts", 0)
    max_retries = state.get("max_search_retries", 2)

    matching_jobs, _ = filter_relevant_jobs(role, jobs)

    if len(matching_jobs) < minimum and attempts <= max_retries:
        return "retry"

    return "analysis"


# ==================================================
# 2. ROUTING AFTER RETRY
# ==================================================

def route_after_retry(state: TalentMarketState):
    pending = [
        query.strip()
        for query in state.get("pending_title_variants", [])
        if query and query.strip()
    ]

    return "agent" if pending else "analysis"


# ==================================================
# 3. PARALLEL BATCH DISPATCH
# ==================================================

def dispatch_batches(state: TalentMarketState):
    batches = state.get("analysis_batches", [])

    if not batches:
        return "aggregate"

    return [
        Send(
            "analyze_batch",
            {
                "batch_jobs": batch,
                "batch_index": index,
                "role": state.get("role"),
                "location": state.get("location"),
            },
        )
        for index, batch in enumerate(batches)
    ]


# ==================================================
# 4. BUILD GRAPH
# ==================================================

builder = StateGraph(TalentMarketState)


# ==================================================
# 5. REGISTER NODES
# ==================================================

builder.add_node("intake", intake_node)
builder.add_node("search_plan", search_plan_node)
builder.add_node("agent", agent_node)
builder.add_node("collect_jobs", collect_jobs_node)
builder.add_node("retry_search", retry_search_node)

builder.add_node("prepare_batches", prepare_batches_node)
builder.add_node("analyze_batch", analyze_batch_node)
builder.add_node("aggregate_analysis", aggregate_analysis_node)


# ==================================================
# 6. MAIN SEARCH WORKFLOW
# ==================================================

builder.add_edge(START, "intake")
builder.add_edge("intake", "search_plan")
builder.add_edge("search_plan", "agent")

# Agent invokes Adzuna directly and returns ToolMessages.
builder.add_edge("agent", "collect_jobs")

builder.add_conditional_edges(
    "collect_jobs",
    route_after_search,
    {
        "retry": "retry_search",
        "analysis": "prepare_batches",
    },
)

builder.add_conditional_edges(
    "retry_search",
    route_after_retry,
    {
        "agent": "agent",
        "analysis": "prepare_batches",
    },
)


# ==================================================
# 7. PARALLEL BATCH ANALYSIS
# ==================================================

builder.add_conditional_edges(
    "prepare_batches",
    dispatch_batches,
    {
        "aggregate": "aggregate_analysis",
    },
)

builder.add_edge("analyze_batch", "aggregate_analysis")

builder.add_edge("aggregate_analysis", END)


# ==================================================
# 8. CHECKPOINTING
# ==================================================

memory = MemorySaver()

graph = builder.compile(checkpointer=memory)


# ==================================================
# 9. INITIAL STATE FACTORY
# ==================================================

def create_initial_state(
    role: str = "",
    location: str = "",
    experience: str = "",
    work_mode: str = "Any",
    employment_type: str = "Full-time",
):
    return {
        "messages": [],

        "role": role,
        "location": location,
        "experience": experience,
        "work_mode": work_mode,
        "employment_type": employment_type,

        "clarification_needed": False,
        "clarification_question": None,

        "search_plan": {},
        "title_variants": [],
        "pending_title_variants": [],

        "date_range_days": 30,
        "target_postings": 50,
        "minimum_postings": 10,

        "jobs": [],
        "matching_jobs": [],
        "excluded_jobs": [],
        "total_jobs": 0,

        # Search tracking
        "search_attempts": 0,
        "max_search_retries": 2,
        "search_calls": 0,
        "successful_search_calls": 0,
        "failed_search_calls": 0,

        "search_history": [],
        "search_complete": False,
        "search_error": None,

        # Experience alignment
        "experience_alignment": {},
        "experience_qualified_jobs": [],
        "experience_unspecified_jobs": [],
        "experience_outside_jobs": [],

        # Parallel analysis
        "analysis_batches": [],
        "batch_results": [],
        "batch_jobs": [],
        "batch_index": 0,

        # Market report
        "market_analysis": None,
        "market_report": None,
        "report_markdown": None,

        "confidence_summary": None,
        "hiring_outlook": None,
        "recommendations": [],

        # Execution notes
        "run_notes": [],
        "error": None,
    }
