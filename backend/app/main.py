
from uuid import uuid4
from typing import Optional, Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from langgraph.types import Command

from app.agent.graph import graph, create_initial_state


# ==================================================
# FASTAPI APPLICATION
# ==================================================

app = FastAPI(
    title="Talent Market Scout API",
    description="AI-powered talent market intelligence agent",
    version="1.2.0",
)


# ==================================================
# CORS
# ==================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================================================
# REQUEST MODELS
# ==================================================

class ResearchRequest(BaseModel):
    role: str = ""
    location: str = ""
    experience: Optional[str] = None
    work_mode: Optional[str] = "Any"
    employment_type: Optional[str] = "Full-time"


class ResumeRequest(BaseModel):
    role: Optional[str] = None
    location: Optional[str] = None


# ==================================================
# RESPONSE HELPER
# ==================================================

def build_response(
    result: dict[str, Any],
    thread_id: str,
):
    interruptions = result.get("__interrupt__", [])

    # Human clarification required
    if interruptions:
        interrupt_data = interruptions[0].value

        return {
            "status": "awaiting_clarification",
            "thread_id": thread_id,
            "question": interrupt_data.get("question"),
            "missing_fields": interrupt_data.get(
                "missing_fields", []
            ),
        }

    report = result.get("market_report") or {}

    # Prefer the final report's matching jobs.
    matching_jobs = report.get("jobs")

    if matching_jobs is None:
        matching_jobs = result.get("matching_jobs", [])

    excluded_jobs = report.get("excluded_jobs")

    if excluded_jobs is None:
        excluded_jobs = result.get("excluded_jobs", [])

    retrieved_jobs = result.get("jobs", [])

    experience_alignment = report.get(
        "experience_alignment"
    )

    if experience_alignment is None:
        experience_alignment = result.get(
            "experience_alignment", {}
        )

    # Keep response counts consistent with the actual arrays.
    matching_count = len(matching_jobs)
    excluded_count = len(excluded_jobs)
    retrieved_count = len(retrieved_jobs)

    return {
        "status": report.get("status", "completed"),
        "thread_id": thread_id,

        "role": result.get("role"),
        "location": result.get("location"),
        "experience": result.get("experience"),

        "total_jobs": retrieved_count,
        "retrieved_jobs": retrieved_jobs,

        "matching_jobs": matching_count,
        "excluded_jobs_count": excluded_count,

        "jobs": matching_jobs,
        "excluded_jobs": excluded_jobs,

        "experience_alignment": experience_alignment,

        "report": report,
        "analysis": result.get("market_analysis"),
        "report_markdown": result.get("report_markdown"),

        "confidence": result.get("confidence_summary"),
        "hiring_outlook": result.get("hiring_outlook"),
        "recommendations": result.get("recommendations", []),
        "run_notes": result.get("run_notes", []),

        "search_attempts": result.get("search_attempts", 0),
        "search_history": result.get("search_history", []),
    }


# ==================================================
# HEALTH CHECK
# ==================================================

@app.get("/")
def home():
    return {
        "message": "Talent Market Scout API is running",
        "version": "1.2.0",
    }


@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "application": "Talent Market Scout",
        "agent": "ready",
        "version": "1.2.0",
    }


# ==================================================
# START MARKET RESEARCH
# ==================================================

@app.post("/api/research")
def start_research(request: ResearchRequest):
    thread_id = str(uuid4())

    state = create_initial_state(
        role=request.role,
        location=request.location,
        experience=request.experience or "",
        work_mode=request.work_mode or "Any",
        employment_type=request.employment_type or "Full-time",
    )

    config = {
        "configurable": {
            "thread_id": thread_id,
        },
        "recursion_limit": 40,
    }

    try:
        result = graph.invoke(
            state,
            config=config,
        )

        return build_response(result, thread_id)

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Research failed: {str(error)}",
        )


# ==================================================
# RESUME AFTER HUMAN CLARIFICATION
# ==================================================

@app.post("/api/research/{thread_id}/resume")
def resume_research(
    thread_id: str,
    request: ResumeRequest,
):
    config = {
        "configurable": {
            "thread_id": thread_id,
        },
        "recursion_limit": 40,
    }

    answers = request.model_dump(exclude_none=True)

    if not answers:
        raise HTTPException(
            status_code=400,
            detail="Please provide the missing clarification.",
        )

    try:
        result = graph.invoke(
            Command(resume=answers),
            config=config,
        )

        return build_response(result, thread_id)

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to resume research: {str(error)}",
        )
