import json
import re
import hashlib
import statistics
from collections import Counter
from typing import Any

from pydantic import BaseModel, Field

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage,
)

from langgraph.types import interrupt

from app.config import GOOGLE_API_KEY, GEMINI_MODEL
from app.agent.state import TalentMarketState
from app.tools.jobs_api import search_jobs


# ============================================================
# 1. GEMINI MODEL AND STRUCTURED OUTPUT MODELS
# ============================================================

llm = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL,
    google_api_key=GOOGLE_API_KEY,
    temperature=0,
)

agent_llm = llm.bind_tools([search_jobs])


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(
        description="Relevant job title variations to search."
    )
    date_range_days: int = Field(default=30)
    target_postings: int = Field(default=50)
    minimum_postings: int = Field(default=10)


class MarketReport(BaseModel):
    executive_summary: str
    hiring_demand: str
    salary_observations: str
    top_employers: list[str]
    in_demand_skills: list[str]
    market_trends: list[str]
    hiring_difficulty: str
    hiring_outlook: str
    recruiter_recommendations: list[str]
    data_limitations: list[str]
    confidence: str


class BatchAnalysis(BaseModel):
    key_skills: list[str] = Field(default_factory=list)
    employers: list[str] = Field(default_factory=list)
    salary_observations: list[str] = Field(default_factory=list)
    experience_requirements: list[str] = Field(default_factory=list)
    demand_observations: list[str] = Field(default_factory=list)
    other_observations: list[str] = Field(default_factory=list)


# ============================================================
# 2. ROLE NORMALIZATION AND RELEVANCE FILTERING
# ============================================================

def normalize_job_title(value: str) -> str:
    value = (value or "").lower().strip()
    value = re.sub(r"[^a-z0-9+#.\s]", " ", value)
    return " ".join(value.split())


def is_vague_job_title(role: str) -> bool:
    vague_titles = {
        "software", "engineer", "developer", "programmer", "analyst",
        "designer", "manager", "consultant", "specialist", "intern",
        "tester", "qa", "data", "technical", "technology", "it", "dev",
        "programming", "software development", "software engineering",
        "engineering", "development",
    }
    return normalize_job_title(role) in vague_titles


ROLE_PROFILES = {
    "python": {
        "anchors": ("python",),
        "families": (
            "developer", "software engineer", "software development",
            "backend", "back end", "full stack", "fullstack",
            "application engineer", "automation engineer",
        ),
        "related": ("django", "flask", "fastapi"),
    },
    "java": {
        "anchors": ("java",),
        "families": (
            "developer", "software engineer", "backend", "back end",
            "full stack", "fullstack", "application engineer",
        ),
        "related": ("spring", "spring boot", "j2ee"),
    },
    "frontend": {
        "anchors": ("frontend", "front end", "react", "angular", "vue"),
        "families": ("developer", "engineer", "software"),
        "related": ("javascript", "typescript", "html", "css"),
    },
    "front end": {
        "anchors": ("frontend", "front end", "react", "angular", "vue"),
        "families": ("developer", "engineer", "software"),
        "related": ("javascript", "typescript", "html", "css"),
    },
    "backend": {
        "anchors": ("backend", "back end"),
        "families": ("developer", "engineer", "software"),
        "related": ("api", "microservices", "server side"),
    },
    "back end": {
        "anchors": ("backend", "back end"),
        "families": ("developer", "engineer", "software"),
        "related": ("api", "microservices", "server side"),
    },
    "full stack": {
        "anchors": ("full stack", "fullstack"),
        "families": ("developer", "engineer", "software"),
        "related": ("frontend", "backend", "react", "node"),
    },
    "fullstack": {
        "anchors": ("full stack", "fullstack"),
        "families": ("developer", "engineer", "software"),
        "related": ("frontend", "backend", "react", "node"),
    },
    "data engineer": {
        "anchors": ("data engineer", "data engineering"),
        "families": ("data engineer", "data engineering", "etl engineer"),
        "related": ("etl", "data pipeline", "spark", "databricks"),
    },
    "devops": {
        "anchors": ("devops", "site reliability", "sre"),
        "families": ("engineer", "specialist", "platform"),
        "related": ("kubernetes", "docker", "ci/cd", "cloud"),
    },
    "qa": {
        "anchors": ("qa", "quality assurance", "software tester"),
        "families": ("tester", "test engineer", "quality"),
        "related": ("automation testing", "selenium", "testing"),
    },
    "data analyst": {
        "anchors": ("data analyst", "business analyst", "analytics analyst"),
        "families": ("analyst",),
        "related": ("sql", "power bi", "tableau", "excel"),
    },
}


def _contains_phrase(text: str, phrase: str) -> bool:
    text = normalize_job_title(text)
    phrase = normalize_job_title(phrase)
    if not phrase:
        return False
    return re.search(
        r"(?<![a-z0-9+#])" + re.escape(phrase) + r"(?![a-z0-9+#])",
        text,
    ) is not None


def assess_job_relevance(role: str, job: dict[str, Any]) -> tuple[bool, str]:
    """Return a conservative role match using title intent and description evidence.

    For Python roles, incidental Python skill mentions are not enough to make
    a data-engineering, QA, testing, or other specialist vacancy a Python
    Developer opening. Description-only matches require an explicit Python
    Developer/Engineer role statement.
    """
    requested = normalize_job_title(role)
    title = normalize_job_title(str(job.get("title") or ""))
    description = normalize_job_title(str(job.get("description") or ""))
    combined = f"{title} {description}"

    if not title:
        return False, "Missing job title"

    if _contains_phrase(title, requested):
        return True, "Requested role appears in the job title"

    profile = None
    profile_key = None
    for key, candidate in ROLE_PROFILES.items():
        if requested == key or requested.startswith(key + " "):
            profile = candidate
            profile_key = key
            break

    if profile:
        title_has_anchor = any(
            _contains_phrase(title, item) for item in profile["anchors"]
        )
        title_has_family = any(
            _contains_phrase(title, item) for item in profile["families"]
        )
        title_has_related = any(
            _contains_phrase(title, item) for item in profile["related"]
        )

        # Python requires stricter role-intent checks because it is commonly
        # listed as a skill in data, QA, testing, and analytics vacancies.
        if profile_key == "python":
            explicit_python_role = any(
                _contains_phrase(description, phrase)
                for phrase in (
                    "python developer",
                    "python software developer",
                    "python software engineer",
                    "python backend developer",
                    "python back end developer",
                    "python full stack developer",
                    "python fullstack developer",
                    "python engineer",
                    "developer python",
                    "software developer python",
                    "software engineer python",
                )
            )

            # A title that names Python and a software-development family is
            # a direct match, unless it is clearly a different specialist role.
            specialist_terms = (
                "data engineer", "data engineering", "data analyst",
                "analytics", "quality assurance", "test engineer",
                "testing", "software tester", "sdet", "qa engineer",
                "automation testing", "security engineer",
                "network engineer", "hardware engineer",
            )
            clearly_other_specialty = any(
                _contains_phrase(title, term) for term in specialist_terms
            )

            # Reject listings where Python is only a secondary skill in a
            # differently named primary technology role.
            secondary_stack_terms = (
                "java", ".net", "dotnet", "c++", "javascript",
                "typescript", "node.js", "nodejs", "angular",
            )
            title_has_other_primary_stack = any(
                _contains_phrase(title, term) for term in secondary_stack_terms
            ) and not re.search(r"^python\b", title)

            if title_has_anchor and (title_has_family or title_has_related):
                if title_has_other_primary_stack and not re.search(
                    r"python\s+(?:developer|engineer|programmer)", title
                ):
                    return False, "Python is secondary to another primary technology in the job title"
                if clearly_other_specialty:
                    return False, "Title identifies a different technical specialization"
                return True, "Python appears in a compatible developer or engineering title"

            # A different primary technology in the title takes precedence
            # over a secondary Python mention in the description.
            if title_has_other_primary_stack and not re.search(
                r"python\s+(?:developer|engineer|programmer)", title
            ):
                return False, "Python is secondary to another primary technology in the job title"

            # Handles titles such as "Python with SQL" where the description
            # explicitly identifies the actual vacancy as a Python Developer.
            if explicit_python_role:
                return True, "Description explicitly identifies a Python development role"

            # Do not accept a generic software-engineering vacancy merely
            # because Python appears somewhere in its skills list. The title
            # must identify Python, or the description must explicitly state
            # that the vacancy itself is a Python Developer/Engineer role.
            if clearly_other_specialty:
                return False, "Job title identifies a different specialization; Python is incidental"
            return False, "No clear Python Developer role evidence in title or description"

        # Other specialized profiles still require their anchor and a matching
        # family in the title, or a compatible title plus the role anchor.
        if title_has_anchor and (title_has_family or title_has_related):
            return True, "Role-specific title and job-family match"

        family_in_title = any(
            _contains_phrase(title, item)
            for item in (
                "developer", "engineer", "programmer", "architect",
                "consultant", "specialist", "software", "backend",
                "back end", "full stack", "fullstack",
            )
        )
        anchor_in_description = any(
            _contains_phrase(combined, item)
            for item in profile["anchors"] + profile["related"]
        )
        if family_in_title and anchor_in_description:
            return True, "Compatible job family with role-specific skills"

        return False, "Job title does not match the requested specialization"

    # Generic fallback for roles not covered by a profile.
    role_tokens = [
        token for token in requested.split()
        if token not in {"junior", "senior", "lead", "principal", "staff"}
    ]
    title_hits = sum(_contains_phrase(title, token) for token in role_tokens)
    if role_tokens and title_hits >= max(1, len(role_tokens) // 2):
        return True, "Job title contains the requested role terms"

    description_hits = sum(
        _contains_phrase(description, token) for token in role_tokens
    )
    if role_tokens and description_hits >= len(role_tokens):
        compatible = any(
            _contains_phrase(title, item)
            for item in (
                "developer", "engineer", "analyst", "designer",
                "consultant", "specialist", "manager",
            )
        )
        if compatible:
            return True, "Role terms appear in description and compatible title"

    return False, "Insufficient role-specific evidence"



def _normalize_experience_text(value: str) -> str:
    """Normalize Unicode punctuation commonly used in job advertisements."""
    text = str(value or "").lower()
    # Job ads frequently use en/em dashes and non-breaking hyphens for ranges.
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)
    text = text.replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip()


def parse_requested_experience(value: str | None) -> tuple[float, float] | None:
    """Parse a requested range ('0-2 years') or a single-year target."""
    if not value:
        return None

    text = _normalize_experience_text(value)
    range_match = re.search(
        r"\b(\d+(?:\.\d+)?)\s*(?:-|to)\s*(\d+(?:\.\d+)?)"
        r"\s*(?:\+)?\s*(?:years?|yrs?)?\b",
        text,
    )
    if range_match:
        low, high = float(range_match.group(1)), float(range_match.group(2))
        return min(low, high), max(low, high)

    single_match = re.search(
        r"\b(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b",
        text,
    )
    if single_match:
        years = float(single_match.group(1))
        return years, years

    return None


def extract_posting_experience(description: str) -> tuple[float, float] | None:
    """Extract an explicit experience requirement from job title/description.

    Handles forms such as 'Experience: 6–8 Years', '5 Years',
    'minimum 3 years', 'at least 2 years', and '3+ years of experience'.
    It avoids treating unrelated numbers (dates, salary, notice periods) as
    experience unless they are expressed with an experience-related phrase.
    """
    text = _normalize_experience_text(description)

    number = r"(\d+(?:\.\d+)?)"
    range_number = number + r"\s*(?:-|to)\s*" + number
    year_unit = r"(?:years?|yrs?)"

    # Explicit field labels: Experience: 5 Years / Relevant experience 6-8 years.
    labelled_patterns = [
        rf"\b(?:overall\s+|relevant\s+|total\s+|work\s+|professional\s+)?"
        rf"experience\s*[:\-]?\s*{range_number}\s*(?:\+)?\s*{year_unit}\b",
        rf"\b(?:overall\s+|relevant\s+|total\s+|work\s+|professional\s+)?"
        rf"experience\s*[:\-]?\s*{number}\s*\+?\s*{year_unit}\b",
        rf"\b{range_number}\s*{year_unit}\s*(?:of\s+)?"
        rf"(?:overall\s+|relevant\s+|total\s+|work\s+|professional\s+)?experience\b",
        rf"\b{number}\s*\+?\s*{year_unit}\s*(?:of\s+)?"
        rf"(?:overall\s+|relevant\s+|total\s+|work\s+|professional\s+)?experience\b",
        rf"\b(?:minimum|min\.?|at\s+least)\s+{number}\s*\+?\s*{year_unit}\b",
        rf"\b{number}\s*\+?\s*{year_unit}\s+minimum\b",
    ]

    for pattern in labelled_patterns:
        match = re.search(pattern, text)
        if match:
            values = [float(group) for group in match.groups() if group is not None]
            if len(values) >= 2:
                return min(values[0], values[1]), max(values[0], values[1])
            if values:
                return values[0], values[0]

    return None


def extract_title_experience(title: str) -> tuple[float, float] | None:
    """Extract a year range explicitly written in a job title.

    Titles often use compact forms such as "Engineer | 5 - 7 Years"
    without the word "experience", so parse those separately from descriptions.
    """
    text = _normalize_experience_text(title)
    number = r"(\d+(?:\.\d+)?)"
    range_match = re.search(
        rf"\b{number}\s*(?:-|to)\s*{number}\s*(?:years?|yrs?)\b",
        text,
    )
    if range_match:
        low, high = float(range_match.group(1)), float(range_match.group(2))
        return min(low, high), max(low, high)

    single_match = re.search(rf"\b{number}\s*(?:years?|yrs?)\b", text)
    if single_match:
        years = float(single_match.group(1))
        return years, years
    return None


def has_senior_title(title: str) -> bool:
    """Identify titles that should not appear in a junior-level shortlist."""
    normalized = normalize_job_title(title)
    seniority_terms = (
        "senior", "sr", "lead", "staff", "principal", "head",
        "director", "manager", "architect",
    )
    return any(_contains_phrase(normalized, term) for term in seniority_terms)


def annotate_experience_fit(
    jobs: list[dict[str, Any]],
    requested_experience: str | None,
) -> tuple[list[dict], dict[str, Any]]:
    """Annotate role-relevant jobs against the requested experience range.

    A posting is within target only when its full stated range is contained
    inside the requested range. Partial overlap is not treated as a fit.
    Seniority-marked titles are not junior-qualified even if years are absent.
    """
    target = parse_requested_experience(requested_experience)
    annotated: list[dict] = []
    counts = {
        "within_target": 0,
        "outside_target": 0,
        "not_specified": 0,
        "not_evaluated": 0,
        "partially_overlapping": 0,
        "seniority_mismatch": 0,
    }

    for job in jobs:
        item = dict(job)
        title = str(job.get("title") or "")
        posting_range = (
            extract_posting_experience(str(job.get("description") or ""))
            or extract_title_experience(title)
        )
        senior_title = has_senior_title(title)

        if target is None:
            fit = "not_evaluated"
            reason = "No target experience range was specified."
        elif senior_title:
            fit = "outside_target"
            counts["seniority_mismatch"] += 1
            reason = (
                "Title indicates a senior/lead/management-level role; "
                "excluded from the junior-level shortlist."
            )
        elif posting_range is None:
            fit = "not_specified"
            reason = "The posting does not clearly state an experience requirement."
        else:
            target_low, target_high = target
            posting_low, posting_high = posting_range
            overlaps = posting_low <= target_high and posting_high >= target_low
            fully_contained = (
                posting_low >= target_low and posting_high <= target_high
            )

            if fully_contained:
                fit = "within_target"
                reason = (
                    f"Posting asks for {posting_low:g}-{posting_high:g} years; "
                    f"target is {target_low:g}-{target_high:g} years."
                )
            elif overlaps:
                fit = "outside_target"
                counts["partially_overlapping"] += 1
                reason = (
                    f"Posting asks for {posting_low:g}-{posting_high:g} years "
                    f"and only partially overlaps target {target_low:g}-"
                    f"{target_high:g}; not counted as a confirmed fit."
                )
            else:
                fit = "outside_target"
                reason = (
                    f"Posting asks for {posting_low:g}-{posting_high:g} years; "
                    f"target is {target_low:g}-{target_high:g} years."
                )

        item["experience_fit"] = fit
        item["experience_fit_reason"] = reason
        item["seniority_mismatch"] = senior_title
        counts[fit] += 1
        annotated.append(item)

    counts["target_range"] = requested_experience or "Not specified"
    counts["total_matching_postings"] = len(annotated)
    counts["evaluated_postings"] = counts["within_target"] + counts["outside_target"]
    return annotated, counts


def filter_relevant_jobs(
    role: str,
    jobs: list[dict[str, Any]],
) -> tuple[list[dict], list[dict]]:
    matching, excluded = [], []
    for job in jobs:
        is_match, reason = assess_job_relevance(role, job)
        enriched = dict(job)
        if is_match:
            enriched["relevance_reason"] = reason
            matching.append(enriched)
        else:
            enriched["exclusion_reason"] = reason
            excluded.append(enriched)
    return matching, excluded


# ============================================================
# 3. NODE: INTAKE AND HUMAN CLARIFICATION
# ============================================================

def intake_node(state: TalentMarketState):
    role = (state.get("role") or "").strip()
    location = (state.get("location") or "").strip()

    missing = []
    if not role or is_vague_job_title(role):
        missing.append("role")
    if not location:
        missing.append("location")

    if missing:
        if "role" in missing and "location" in missing:
            question = (
                "Could you specify the job specialization and location? "
                "For example, Python Developer in Bangalore."
            )
        elif "role" in missing:
            question = (
                f"You mentioned '{role}'. Could you specify the "
                "specialization, such as Python Developer, Data Engineer, "
                "Java Developer, or DevOps Engineer?"
            )
        else:
            question = (
                "Which city or region should I research? "
                "For example, Bangalore, Chennai, Hyderabad, or Mumbai."
            )

        clarification = interrupt({
            "type": "clarification",
            "question": question,
            "missing_fields": missing,
        })

        if isinstance(clarification, dict):
            role = (clarification.get("role") or role).strip()
            location = (clarification.get("location") or location).strip()

        if not role or is_vague_job_title(role):
            raise ValueError("Please provide a specific job title.")
        if not location:
            raise ValueError("Location is required.")

    request = f"""
Research the talent market for the following hiring requirements.

Job title: {role}
Location: {location}
Experience: {state.get('experience') or 'Not specified'}
Work mode: {state.get('work_mode') or 'Any'}
Employment type: {state.get('employment_type') or 'Not specified'}

Retrieve real job postings and prepare an evidence-based
talent market research report.
"""
    return {
        "role": role,
        "location": location,
        "clarification_needed": False,
        "clarification_question": None,
        "messages": [HumanMessage(content=request)],
        "error": None,
    }


# ============================================================
# 4. NODE: SEARCH PLANNING
# ============================================================

def search_plan_node(state: TalentMarketState):
    planner = llm.with_structured_output(SearchPlan)
    prompt = f"""
Create a job-market search plan.

Requested role: {state.get('role')}
Location: {state.get('location')}
Experience: {state.get('experience') or 'Not specified'}
Work mode: {state.get('work_mode') or 'Any'}
Employment type: {state.get('employment_type') or 'Not specified'}

Include the exact requested title and closely related title variants.
For experience targets of 0-2 years, explicitly include relevant junior,
entry-level, associate, graduate, and fresher title variants where appropriate.
For Python Developer, useful variants may include Junior Python Developer,
Entry Level Python Developer, Associate Python Developer, and Python
Developer Fresher. Do not broaden into unrelated specializations.
Prefer recent postings. Target approximately 50 postings.
"""
    result = planner.invoke(prompt)

    variants, seen = [], set()
    for title in result.title_variants:
        title = (title or "").strip()
        key = title.lower()
        if title and key not in seen:
            variants.append(title)
            seen.add(key)

    role = (state.get("role") or "").strip()
    if role.lower() not in seen:
        variants.insert(0, role)
        seen.add(role.lower())

    # Guarantee entry-level coverage without relying on the planner model.
    experience_text = (state.get("experience") or "").lower().replace(" ", "")
    is_entry_level = any(
        marker in experience_text
        for marker in ("0-2", "0–2", "0to2", "fresher", "entry")
    )
    normalized_role = normalize_job_title(role)

    if is_entry_level and "python" in normalized_role:
        required_variants = [
            "Junior Python Developer",
            "Entry Level Python Developer",
            "Python Developer Fresher",
            "Associate Python Developer",
            "Python Backend Developer",
            "Python Software Engineer",
            "Graduate Software Engineer Python",
            "Trainee Python Developer",
        ]
        for title in required_variants:
            key = title.lower()
            if key not in seen:
                variants.append(title)
                seen.add(key)

    date_range = max(1, min(result.date_range_days, 90))
    target = max(10, min(result.target_postings, 100))
    minimum = max(1, min(result.minimum_postings, target))

    return {
        "search_plan": result.model_dump(),
        "title_variants": variants,
        "pending_title_variants": variants,
        "date_range_days": date_range,
        "target_postings": target,
        "minimum_postings": minimum,
        "search_attempts": 0,
        "max_search_retries": 2,
        "jobs": [],
        "total_jobs": 0,
        "search_history": [],
        "search_error": None,
        "search_complete": False,
        "run_notes": [],
    }


# ============================================================
# 5. NODE: GEMINI AGENT WITH TOOL CALLING
# ============================================================

def agent_node(state: TalentMarketState):
    """Let Gemini decide and execute Adzuna tool calls for the search plan.

    The jobs API is exposed to Gemini through ``agent_llm``. Tool calls are
    executed only when Gemini requests them; the node then returns the
    assistant/tool messages for the existing collection node.
    """
    pending_queries = [
        str(query).strip()
        for query in state.get("pending_title_variants", [])
        if str(query or "").strip()
    ]
    location = (state.get("location") or "").strip()
    date_range = int(state.get("date_range_days") or 30)
    employment_type = state.get("employment_type")
    attempt = int(state.get("search_attempts", 0)) + 1

    if not pending_queries:
        return {
            "messages": [HumanMessage(
                content="No pending search queries were provided."
            )]
        }

    system_prompt = f"""
You are Talent Market Scout, an AI talent market research agent.
Your task in this step is to retrieve real job postings by calling the
search_jobs tool. You must use the tool; do not invent search results.

HIRING REQUIREMENTS
Role: {state.get('role')}
Location: {location}
Experience: {state.get('experience') or 'Not specified'}
Work mode: {state.get('work_mode') or 'Any'}
Employment type: {employment_type or 'Not specified'}

APPROVED SEARCH QUERIES
{json.dumps(pending_queries, ensure_ascii=False)}

Search date window: {date_range} days
Search attempt: {attempt}

Rules:
- Call search_jobs for the approved queries that are relevant to the requested role.
- Use the requested location exactly: {location}.
- Do not search unrelated job specializations or invent postings.
- Use page 1 and at most 20 results per query.
- After the tool results are returned, briefly summarize what was retrieved.
- Do not write the final market report; a separate analysis node does that.
"""

    conversation = [
        SystemMessage(content=system_prompt),
        *state.get("messages", []),
    ]
    emitted_messages = []
    executed_queries = set()
    max_tool_calls = min(max(len(pending_queries), 1), 12)
    tool_call_count = 0

    # Gemini may request one or several tool calls. Feed each result back to
    # the model so it can decide whether another approved search is needed.
    for _ in range(max_tool_calls + 1):
        response = agent_llm.invoke(conversation)
        emitted_messages.append(response)
        conversation.append(response)

        tool_calls = getattr(response, "tool_calls", None) or []
        if not tool_calls:
            break

        tool_messages = []
        for tool_call in tool_calls:
            if tool_call_count >= max_tool_calls:
                break

            tool_name = tool_call.get("name")
            tool_call_id = tool_call.get("id")
            raw_args = tool_call.get("args") or {}
            args = dict(raw_args) if isinstance(raw_args, dict) else {}
            requested_query = str(args.get("query") or "").strip()

            # Keep the model within the search plan generated for this run.
            approved_query = next(
                (
                    query for query in pending_queries
                    if query.casefold() == requested_query.casefold()
                    and query.casefold() not in executed_queries
                ),
                None,
            )

            if tool_name != "search_jobs":
                result = {
                    "error": f"Unsupported tool requested: {tool_name}",
                    "jobs": [],
                    "total_results": 0,
                }
            elif approved_query is None:
                result = {
                    "query": requested_query,
                    "location": location,
                    "error": "Query was not in the approved search plan or was already executed.",
                    "jobs": [],
                    "total_results": 0,
                }
            else:
                executed_queries.add(approved_query.casefold())
                args.update({
                    "query": approved_query,
                    "location": location,
                    "page": 1,
                    "results_per_page": 20,
                    "max_days_old": date_range,
                    "employment_type": employment_type,
                })
                try:
                    result = search_jobs.invoke(args)
                    if not isinstance(result, dict):
                        result = {
                            "query": approved_query,
                            "location": location,
                            "error": "Search tool returned an unexpected response.",
                            "jobs": [],
                            "total_results": 0,
                        }
                except Exception as exc:
                    result = {
                        "query": approved_query,
                        "location": location,
                        "error": f"Search invocation failed: {exc}",
                        "jobs": [],
                        "total_results": 0,
                    }

            result.setdefault("query", requested_query)
            result.setdefault("location", location)
            result.setdefault("jobs", [])
            result.setdefault("total_results", 0)
            result.setdefault("returned_results", len(result.get("jobs") or []))

            tool_message = ToolMessage(
                content=json.dumps(result, ensure_ascii=False, default=str),
                tool_call_id=tool_call_id or f"adzuna-{attempt}-{tool_call_count + 1}",
                name=tool_name or "search_jobs",
            )
            tool_messages.append(tool_message)
            emitted_messages.append(tool_message)
            tool_call_count += 1

        if not tool_messages:
            break

        conversation.extend(tool_messages)

        if tool_call_count >= max_tool_calls:
            break

    if tool_call_count == 0:
        # Surface a clear diagnostic instead of silently pretending that
        # a search was completed when Gemini did not request the bound tool.
        emitted_messages.append(
            ToolMessage(
                content=json.dumps({
                    "query": "",
                    "location": location,
                    "error": "Gemini did not invoke the search_jobs tool for this search plan.",
                    "jobs": [],
                    "total_results": 0,
                    "returned_results": 0,
                }),
                tool_call_id=f"adzuna-{attempt}-no-call",
                name="search_jobs",
            )
        )

    return {"messages": emitted_messages}

def route_after_agent(state: TalentMarketState):
    messages = state.get("messages", [])
    if messages and isinstance(messages[-1], AIMessage):
        if messages[-1].tool_calls:
            return "tools"
    return "collect"


# ============================================================
# 7. NODE: COLLECT TOOL RESULTS AND DEDUPLICATE
# ============================================================

def collect_jobs_node(state: TalentMarketState):
    jobs = list(state.get("jobs", []))
    history = list(state.get("search_history", []))
    errors = []

    for message in state.get("messages", []):
        if not isinstance(message, ToolMessage) or message.name != "search_jobs":
            continue
        try:
            content = message.content
            if isinstance(content, str):
                result = json.loads(content)
            elif isinstance(content, dict):
                result = content
            else:
                continue
            if not isinstance(result, dict):
                continue

            query = result.get("query")
            already_recorded = any(item.get("query") == query for item in history)

            if result.get("error"):
                errors.append(str(result["error"]))
                if not already_recorded:
                    history.append({
                        "query": query,
                        "returned": 0,
                        "error": result["error"],
                    })
                continue

            found = result.get("jobs", [])
            if isinstance(found, list):
                jobs.extend(item for item in found if isinstance(item, dict))

            if not already_recorded:
                history.append({
                    "query": query,
                    "returned": len(found) if isinstance(found, list) else 0,
                    "total_matching": result.get("total_results", 0),
                })
        except (json.JSONDecodeError, TypeError, ValueError):
            continue

    unique_jobs = {}
    for job in jobs:
        title_key = normalize_job_title(str(job.get("title") or ""))
        company_key = normalize_job_title(str(job.get("company") or ""))
        location_key = normalize_job_title(str(job.get("location") or ""))
        job_id = job.get("id")

        # Prefer a stable employer/title/location identity over provider IDs.
        # This removes syndicated duplicates that arrive with different IDs.
        if title_key and company_key and location_key:
            key = "|".join([title_key, company_key, location_key])
        elif job_id is not None:
            key = str(job_id)
        else:
            description = normalize_job_title(str(job.get("description") or ""))[:1200]
            fingerprint = hashlib.sha1(description.encode("utf-8")).hexdigest()
            key = "|".join([title_key, company_key, location_key, fingerprint])

        if key.strip("|"):
            existing = unique_jobs.get(key)
            # Retain the record with the longer description when duplicates differ.
            if existing is None or len(str(job.get("description") or "")) > len(
                str(existing.get("description") or "")
            ):
                unique_jobs[key] = job

    jobs = list(unique_jobs.values())
    return {
        "jobs": jobs,
        "total_jobs": len(jobs),
        "search_attempts": state.get("search_attempts", 0) + 1,
        "search_history": history,
        "search_error": "; ".join(errors) if errors else None,
        "search_complete": True,
        "pending_title_variants": [],
    }


# ============================================================
# 8. NODE: BROADEN SEARCH AND RETRY (MAXIMUM TWO RETRIES)
# ============================================================

def retry_search_node(state: TalentMarketState):
    role = state.get("role", "")
    attempt = state.get("search_attempts", 0)

    experience = (state.get("experience") or "").lower()
    is_entry_level = any(
        marker in experience for marker in ("0-2", "0 - 2", "0 to 2", "fresher", "entry")
    )

    if is_entry_level and "python" in role.lower():
        if attempt == 1:
            new_queries = [
                "Junior Python Developer",
                "Entry Level Python Developer",
                "Python Developer Fresher",
                "Associate Python Developer",
            ]
        else:
            new_queries = [
                "Graduate Software Engineer Python",
                "Trainee Python Developer",
                "Junior Backend Developer Python",
                "Python Intern full time",
            ]
    elif attempt == 1:
        new_queries = [f"{role} jobs", f"{role} hiring"]
    else:
        new_queries = [f"{role} careers", f"{role} vacancies"]

    # Only exclude queries that have actually been executed.
    executed_queries = {
        str(item.get("query") or "").strip().lower()
        for item in state.get("search_history", [])
        if item.get("query")
    }

    pending = [
        title for title in new_queries
        if title.strip().lower() not in executed_queries
    ]

    updated_variants = list(state.get("title_variants", []))

    for title in pending:
        if title.lower() not in {
            item.lower() for item in updated_variants
        }:
            updated_variants.append(title)
    updated_variants = state.get("title_variants", []) + pending

    retry_message = HumanMessage(
        content=(
            f"The search returned {state.get('total_jobs', 0)} unique postings. "
            f"The minimum required is {state.get('minimum_postings', 10)}. "
            f"Requested experience: {state.get('experience') or 'Not specified'}. "
            f"Prioritize postings that explicitly fit this experience range. "
            f"Perform the next targeted search using these queries: "
            f"{json.dumps(pending)}. Use search_jobs."
        )
    )
    return {
        "title_variants": updated_variants,
        "pending_title_variants": pending,
        "messages": [retry_message],
        "run_notes": [
            f"Search results were below the minimum. "
            f"Preparing broader search attempt {attempt}."
        ],
    }


# ============================================================
# 9. SKILL AND SALARY EVIDENCE METRICS
# ============================================================

SKILL_KEYWORDS = {
    "Python": ["python"],
    "Java": ["java"],
    "JavaScript": ["javascript"],
    "TypeScript": ["typescript"],
    "SQL": ["sql"],
    "MySQL": ["mysql"],
    "PostgreSQL": ["postgresql", "postgres"],
    "MongoDB": ["mongodb"],
    "React": ["react", "react.js"],
    "Node.js": ["node.js", "nodejs"],
    "Django": ["django"],
    "Flask": ["flask"],
    "FastAPI": ["fastapi"],
    "HTML": ["html"],
    "CSS": ["css"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure"],
    "Google Cloud": ["google cloud", "gcp"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Linux": ["linux"],
    "Git": ["git", "github"],
    "REST API": ["rest api", "restful api"],
    "Microservices": ["microservices"],
    "Machine Learning": ["machine learning", "ml"],
    "Data Analysis": ["data analysis", "data analytics"],
    "Spark": ["apache spark", "pyspark"],
    "Databricks": ["databricks"],
    "Jenkins": ["jenkins"],
    "Terraform": ["terraform"],
    "CI/CD": ["ci/cd", "continuous integration"],
    "Agile": ["agile", "scrum"],
    "Spring Boot": ["spring boot"],
    "C++": ["c++"],
    "C#": ["c#"],
    ".NET": [".net", "dotnet"],
    "Selenium": ["selenium"],
    "Power BI": ["power bi"],
    "Tableau": ["tableau"],
    "Excel": ["excel", "microsoft excel"],
}


def _numeric_salary(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if value > 0 else None
    if isinstance(value, str):
        cleaned = value.replace(",", "").strip()
        match = re.search(r"\d+(?:\.\d+)?", cleaned)
        if match:
            number = float(match.group())
            return number if number > 0 else None
    return None


def _is_true(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value == 1
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y"}
    return False


def calculate_evidence_metrics(jobs: list[dict]) -> dict:
    """Calculate deterministic metrics from relevant job postings.

    Predicted salary estimates are kept separate from employer-disclosed
    salary values so they cannot distort reported salary ranges or medians.
    """
    employer_counts = Counter()
    skill_counts = Counter()

    reported_salary_min_values = []
    reported_salary_max_values = []
    reported_salary_midpoints = []
    predicted_salary_min_values = []
    predicted_salary_max_values = []

    reported_salary_count = 0
    predicted_salary_count = 0
    salary_value_count = 0
    currency_counts = Counter()
    salary_period_counts = Counter()

    for job in jobs:
        company = str(job.get("company") or "").strip()
        if company:
            employer_counts[company] += 1

        description = " ".join([
            str(job.get("title") or ""),
            str(job.get("description") or ""),
        ]).lower()

        for skill, aliases in SKILL_KEYWORDS.items():
            for alias in aliases:
                pattern = (
                    r"(?<![a-z0-9+#])" + re.escape(alias.lower())
                    + r"(?![a-z0-9+#])"
                )
                if re.search(pattern, description):
                    skill_counts[skill] += 1
                    break

        salary_min = _numeric_salary(job.get("salary_min"))
        salary_max = _numeric_salary(job.get("salary_max"))
        has_salary = salary_min is not None or salary_max is not None

        if not has_salary:
            continue

        salary_value_count += 1
        is_predicted = _is_true(job.get("salary_is_predicted"))

        currency = str(job.get("currency") or "").strip()
        if currency:
            currency_counts[currency] += 1

        period = str(job.get("salary_period") or "").strip()
        if period:
            salary_period_counts[period] += 1

        if is_predicted:
            predicted_salary_count += 1
            if salary_min is not None:
                predicted_salary_min_values.append(salary_min)
            if salary_max is not None:
                predicted_salary_max_values.append(salary_max)
            continue

        reported_salary_count += 1
        if salary_min is not None:
            reported_salary_min_values.append(salary_min)
        if salary_max is not None:
            reported_salary_max_values.append(salary_max)

        if salary_min is not None and salary_max is not None:
            reported_salary_midpoints.append((salary_min + salary_max) / 2)
        elif salary_min is not None:
            reported_salary_midpoints.append(salary_min)
        elif salary_max is not None:
            reported_salary_midpoints.append(salary_max)

    salary_currency = (
        currency_counts.most_common(1)[0][0]
        if currency_counts else "Not specified"
    )

    salary_statistics_data = {
        # Backward-compatible key: this now means employer-disclosed values.
        "postings_with_salary": reported_salary_count,
        "postings_without_salary": len(jobs) - salary_value_count,
        "postings_with_any_salary_value": salary_value_count,
        "reported_salary_postings": reported_salary_count,
        "predicted_salary_postings": predicted_salary_count,
        "currency": salary_currency,
        "salary_periods_explicitly_identified": dict(salary_period_counts),
        "minimum_reported_salary": (
            min(reported_salary_min_values) if reported_salary_min_values else None
        ),
        "maximum_reported_salary": (
            max(reported_salary_max_values) if reported_salary_max_values else None
        ),
        "median_salary_midpoint": (
            statistics.median(reported_salary_midpoints)
            if reported_salary_midpoints else None
        ),
        "salary_midpoint_sample_size": len(reported_salary_midpoints),
        "predicted_salary_minimum": (
            min(predicted_salary_min_values) if predicted_salary_min_values else None
        ),
        "predicted_salary_maximum": (
            max(predicted_salary_max_values) if predicted_salary_max_values else None
        ),
        "period_warning": (
            "Do not assume annual, monthly, or hourly pay unless the source "
            "explicitly identifies the salary period. Employer-disclosed and "
            "predicted salary values are reported separately."
        ),
    }

    return {
        "total_postings_analyzed": len(jobs),
        "employer_distribution": [
            {"employer": company, "posting_count": count}
            for company, count in employer_counts.most_common(10)
        ],
        "skill_demand": [
            {
                "skill": skill,
                "posting_count": count,
                "percentage_of_sample": round(count / len(jobs) * 100, 1)
                if jobs else 0,
            }
            for skill, count in skill_counts.most_common(20)
        ],
        "salary_statistics": salary_statistics_data,
    }


# ============================================================
# 10. NODE: PREPARE BATCHES FROM MATCHING JOBS ONLY
# ============================================================

def prepare_batches_node(state: TalentMarketState):
    retrieved_jobs = state.get("jobs", [])
    role = state.get("role", "")
    matching_jobs, excluded_jobs = filter_relevant_jobs(role, retrieved_jobs)

    # Experience fit is a separate dimension from role relevance.
    # Keep relevant senior roles, but clearly label them as outside the target.
    matching_jobs, experience_alignment = annotate_experience_fit(
        matching_jobs,
        state.get("experience"),
    )
    experience_qualified_jobs = [
        job for job in matching_jobs if job.get("experience_fit") == "within_target"
    ]
    experience_unspecified_jobs = [
        job for job in matching_jobs if job.get("experience_fit") == "not_specified"
    ]
    experience_outside_jobs = [
        job for job in matching_jobs if job.get("experience_fit") == "outside_target"
    ]

    batch_size = 20
    batches = [
        matching_jobs[index:index + batch_size]
        for index in range(0, len(matching_jobs), batch_size)
    ]

    notes = list(state.get("run_notes", []))
    notes.append(
        f"Relevance filter retained {len(matching_jobs)} of "
        f"{len(retrieved_jobs)} retrieved postings and excluded "
        f"{len(excluded_jobs)}."
    )
    notes.append(
        f"Prepared {len(batches)} parallel analysis batches "
        f"from {len(matching_jobs)} matching postings."
    )

    return {
        "matching_jobs": matching_jobs,
        "experience_qualified_jobs": experience_qualified_jobs,
        "experience_unspecified_jobs": experience_unspecified_jobs,
        "experience_outside_jobs": experience_outside_jobs,
        "excluded_jobs": excluded_jobs,
        "experience_alignment": experience_alignment,
        "analysis_batches": batches,
        "batch_results": [],
        "run_notes": notes,
    }


# ============================================================
# 11. NODE: ANALYZE ONE BATCH
# ============================================================

def analyze_batch_node(state: TalentMarketState):
    batch_jobs = state.get("batch_jobs", [])
    batch_index = state.get("batch_index", 0)

    if not batch_jobs:
        return {
            "batch_results": [{
                "batch_index": batch_index,
                "error": "Empty batch",
                "job_count": 0,
            }]
        }

    batch_data = [
        {
            "title": job.get("title"),
            "company": job.get("company"),
            "location": job.get("location"),
            "description": str(job.get("description") or "")[:5000],
            "salary_min": job.get("salary_min"),
            "salary_max": job.get("salary_max"),
            "salary_is_predicted": job.get("salary_is_predicted"),
            "currency": job.get("currency"),
            "created": job.get("created"),
        }
        for job in batch_jobs
    ]

    batch_analyst = llm.with_structured_output(BatchAnalysis)
    prompt = f"""
Analyze this batch of role-matched job postings.

Requested role: {state.get('role')}
Requested location: {state.get('location')}
Batch number: {batch_index + 1}
Number of postings: {len(batch_jobs)}

JOB DATA:
{json.dumps(batch_data, ensure_ascii=False, default=str)}

Extract skills, employers, supported salary observations, experience
requirements, hiring-demand observations, and other useful observations.

Rules:
- Use only evidence in this batch.
- Do not invent frequencies, salaries, or requirements.
- Do not assume salary pay periods.
- Return concise structured findings.
"""
    try:
        result = batch_analyst.invoke(prompt)
        return {
            "batch_results": [{
                "batch_index": batch_index,
                "job_count": len(batch_jobs),
                "findings": result.model_dump(),
            }]
        }
    except Exception as exc:
        # Preserve the run; the deterministic metrics can still be calculated.
        return {
            "batch_results": [{
                "batch_index": batch_index,
                "job_count": len(batch_jobs),
                "error": str(exc),
            }]
        }


# ============================================================
# 12. NODE: AGGREGATE ONCE AND CREATE FINAL REPORT
# ============================================================

def aggregate_analysis_node(state: TalentMarketState):
    retrieved_jobs = state.get("jobs", [])
    matching_jobs = state.get("matching_jobs", [])
    experience_qualified_jobs = state.get("experience_qualified_jobs", [
        job for job in matching_jobs if job.get("experience_fit") == "within_target"
    ])
    experience_unspecified_jobs = state.get("experience_unspecified_jobs", [
        job for job in matching_jobs if job.get("experience_fit") == "not_specified"
    ])
    experience_outside_jobs = state.get("experience_outside_jobs", [
        job for job in matching_jobs if job.get("experience_fit") == "outside_target"
    ])
    excluded_jobs = state.get("excluded_jobs", [])

    batch_results = sorted(
        state.get("batch_results", []),
        key=lambda item: item.get("batch_index", 0),
    )
    successful_batches = [
        item for item in batch_results if item.get("findings")
    ]
    failed_batches = len(batch_results) - len(successful_batches)

    evidence_metrics = calculate_evidence_metrics(matching_jobs)
    salary_metrics = evidence_metrics["salary_statistics"]
    employers = evidence_metrics["employer_distribution"]
    skills = evidence_metrics["skill_demand"]

    if not matching_jobs:
        message = (
            f"Retrieved {len(retrieved_jobs)} postings, but none passed "
            f"the relevance filter for '{state.get('role')}'. "
            "Try a more specific or broader job title, or review the "
            "retrieved postings and search terms."
        )
        report = {
            "status": "no_matching_jobs",
            "role": state.get("role"),
            "location": state.get("location"),
            "total_jobs": len(retrieved_jobs),
            "retrieved_jobs": len(retrieved_jobs),
            "matching_jobs": 0,
            "excluded_jobs_count": len(excluded_jobs),
            "analysis": message,
            "evidence_metrics": evidence_metrics,
            "experience_alignment": state.get("experience_alignment", {}),
            "jobs": [],
            "excluded_jobs": excluded_jobs,
            "batch_count": len(batch_results),
            "successful_batches": len(successful_batches),
            "failed_batches": failed_batches,
        }
        notes = list(state.get("run_notes", []))
        notes.append("No postings qualified for role-specific analysis.")
        return {
            "total_jobs": len(retrieved_jobs),
            "market_analysis": message,
            "report_markdown": message,
            "market_report": report,
            "confidence_summary": "Low",
            "hiring_outlook": "Insufficient relevant evidence",
            "recommendations": [
                "Review the requested job title and search terms.",
                "Try a nearby job title specialization.",
            ],
            "run_notes": notes,
        }

    dataset = {
        "role": state.get("role"),
        "location": state.get("location"),
        "experience": state.get("experience"),
        "work_mode": state.get("work_mode"),
        "employment_type": state.get("employment_type"),
        "retrieved_postings": len(retrieved_jobs),
        "matching_postings": len(matching_jobs),
        "excluded_postings": len(excluded_jobs),
        "experience_alignment": state.get("experience_alignment", {}),
        "experience_qualified_count": len(experience_qualified_jobs),
        "experience_unspecified_count": len(experience_unspecified_jobs),
        "experience_outside_count": len(experience_outside_jobs),
        "experience_qualified_sample": [
            {
                "title": job.get("title"),
                "company": job.get("company"),
                "location": job.get("location"),
                "experience_fit_reason": job.get("experience_fit_reason"),
                "url": job.get("url"),
            }
            for job in experience_qualified_jobs[:60]
        ],
        "evidence_metrics": evidence_metrics,
        "successful_batches": len(successful_batches),
        "failed_batches": failed_batches,
        "batch_findings": successful_batches,
        "matching_job_sample": [
            {
                "title": job.get("title"),
                "company": job.get("company"),
                "location": job.get("location"),
                "description": str(job.get("description") or "")[:2500],
                "salary_min": job.get("salary_min"),
                "salary_max": job.get("salary_max"),
                "salary_is_predicted": job.get("salary_is_predicted"),
                "currency": job.get("currency"),
                "created": job.get("created"),
                "url": job.get("url"),
            }
            for job in matching_jobs[:60]
        ],
    }

    analyst = llm.with_structured_output(MarketReport)
    prompt = f"""
You are a careful talent-market research analyst.

Prepare a report for:
Role: {state.get('role')}
Location: {state.get('location')}
Experience: {state.get('experience') or 'Not specified'}
Work mode: {state.get('work_mode') or 'Any'}
Employment type: {state.get('employment_type') or 'Not specified'}

VERIFIED DATA:
{json.dumps(dataset, ensure_ascii=False, default=str)}

Evidence rules:
- Analyze only matching_postings, not excluded postings.
- evidence_metrics is authoritative for employer counts, skill counts,
  and salary statistics.
- Employer-disclosed salary values and API-predicted salary estimates are
  separate categories; never combine them in ranges or medians.
- Salary minimum, maximum, and median are calculated only from
  employer-disclosed values.
- Do not invent or alter numerical values.
- Distinguish observations from interpretation.
- Do not assume salary values are annual, monthly, or hourly.
- Mention how many matching postings disclose salary.
- Mention that this is a retrieved sample, not a complete market census.
- Mention the number of excluded postings and why relevance filtering matters.
- Do not claim future hiring trends without evidence.
- If the sample is small, use low confidence.
- Mention failed batch analysis tasks if any.
- Explain experience alignment separately from role relevance using the supplied experience_alignment counts.
- Treat only experience_qualified_sample as confirmed experience-qualified opportunities.
- Do not describe outside-target or unspecified-experience postings as confirmed suitable matches.
- Do not generalize market-wide availability from a small or recruiter-concentrated sample.
- If most postings have unspecified experience, explicitly say the sample cannot establish the experience distribution.
- Provide practical recruiter recommendations.
"""

    try:
        structured_report = analyst.invoke(prompt)
        report_data = structured_report.model_dump()
    except Exception as exc:
        report_data = {
            "executive_summary": (
                f"Retrieved {len(retrieved_jobs)} postings; "
                f"{len(matching_jobs)} matched the requested role. "
                "The structured AI summary could not be generated."
            ),
            "hiring_demand": "Unable to determine from the available evidence.",
            "salary_observations": (
                f"{salary_metrics['postings_with_salary']} matching postings "
                "contained salary data. See calculated statistics below."
            ),
            "top_employers": [item["employer"] for item in employers],
            "in_demand_skills": [item["skill"] for item in skills],
            "market_trends": [],
            "hiring_difficulty": "Unable to determine.",
            "hiring_outlook": "Unable to determine.",
            "recruiter_recommendations": [
                "Review the matching job descriptions before finalizing role requirements."
            ],
            "data_limitations": [f"AI report generation failed: {exc}"],
            "confidence": "Low",
        }

    # --------------------------------------------------
    # DETERMINISTIC EXPERIENCE-BASED CONCLUSIONS
    # --------------------------------------------------
    alignment = state.get("experience_alignment", {}) or {}
    within_target = len(experience_qualified_jobs)
    outside_target = len(experience_outside_jobs)
    unspecified = len(experience_unspecified_jobs)
    partially_overlapping = alignment.get("partially_overlapping", 0)
    not_evaluated = alignment.get("not_evaluated", 0)
    matching_count = len(matching_jobs)
    requested_experience = state.get("experience")

    # Do not let generated prose claim that entry-level hiring is difficult
    # when the retrieved sample does not contain confirmed qualified roles.
    if requested_experience and within_target == 0:
        report_data["hiring_difficulty"] = (
            "Insufficient evidence to determine actual hiring difficulty. "
            f"The retrieved sample contains {matching_count} relevant postings, "
            f"but none are confirmed within the requested experience range "
            f"({requested_experience}). {outside_target} postings are outside "
            f"the target range, {unspecified} do not specify experience, "
            f"{partially_overlapping} partially overlap the target range, and "
            f"{not_evaluated} could not be evaluated. These sample findings "
            "do not establish market-wide entry-level hiring difficulty."
        )
        report_data["hiring_outlook"] = (
            "The available sample cannot establish a reliable outlook for "
            "the requested experience level because it contains no confirmed "
            "postings within the target range. Additional experience-specific "
            "job searches and sources are needed."
        )
    elif requested_experience and within_target > 0:
        report_data["hiring_difficulty"] = (
            f"The retrieved sample contains {within_target} confirmed "
            f"experience-qualified postings out of {matching_count} relevant "
            "postings. This confirms opportunities in the sample, but does "
            "not by itself establish market-wide hiring difficulty."
        )

    # --------------------------------------------------
    # DETERMINISTIC CONFIDENCE SCORING AND DATA LIMITATIONS
    # --------------------------------------------------
    # Confidence describes the strength of this retrieved sample, not the
    # certainty of the overall labour market. Use conservative thresholds.
    retrieved_count = len(retrieved_jobs)
    excluded_count = len(excluded_jobs)
    exclusion_ratio = (
        excluded_count / retrieved_count if retrieved_count else 0.0
    )
    salary_reported_count = salary_metrics.get("reported_salary_postings", 0)
    salary_predicted_count = salary_metrics.get("predicted_salary_postings", 0)
    salary_missing_count = salary_metrics.get("postings_without_salary", 0)

    if (
        matching_count >= 30
        and failed_batches == 0
        and exclusion_ratio <= 0.80
        and not (requested_experience and within_target == 0)
    ):
        confidence = "High"
    elif (
        matching_count >= 10
        and failed_batches == 0
        and exclusion_ratio <= 0.90
        and not (requested_experience and within_target == 0)
    ):
        confidence = "Medium"
    else:
        confidence = "Low"

    report_data["confidence"] = confidence

    limitations = report_data.get("data_limitations", [])
    if isinstance(limitations, str):
        limitations = [limitations]
    elif not isinstance(limitations, list):
        limitations = []

    experience_limitation = (
        "Experience-based conclusions describe this retrieved sample only; "
        "they cannot establish market-wide hiring difficulty or availability."
    )
    if requested_experience and experience_limitation not in limitations:
        limitations.append(experience_limitation)

    if matching_count < 10:
        note = (
            f"The matching sample contains only {matching_count} postings; "
            "findings may not represent the wider job market."
        )
        if note not in limitations:
            limitations.append(note)

    if exclusion_ratio > 0.80:
        note = (
            f"A high proportion of retrieved postings ({exclusion_ratio:.1%}) "
            "were excluded by relevance filtering; search terms or title "
            "variants may need refinement."
        )
        if note not in limitations:
            limitations.append(note)

    if failed_batches:
        note = (
            f"{failed_batches} of {len(batch_results)} batch analysis tasks "
            "failed; findings may omit information from those batches."
        )
        if note not in limitations:
            limitations.append(note)

    if matching_count and salary_missing_count:
        note = (
            f"Salary was unavailable in {salary_missing_count} of "
            f"{matching_count} matching postings. Employer-disclosed salary "
            f"data was available in {salary_reported_count}; API-predicted "
            f"estimates ({salary_predicted_count}) are kept separate."
        )
        if note not in limitations:
            limitations.append(note)

    report_data["data_limitations"] = limitations

    # Deterministic evidence sections are rendered from Python-calculated values.
    sections = [
        "## Executive Summary",
        report_data.get("executive_summary", ""),
        "",
        "## Dataset Quality",
        f"- Retrieved postings: {len(retrieved_jobs)}",
        f"- Matching postings analyzed: {len(matching_jobs)}",
        f"- Excluded as unrelated or insufficiently relevant: {len(excluded_jobs)}",
        "",
        "## Experience Alignment",
        f"- Requested experience: {state.get('experience') or 'Not specified'}",
        f"- Within target: {state.get('experience_alignment', {}).get('within_target', 0)}",
        f"- Outside target: {state.get('experience_alignment', {}).get('outside_target', 0)}",
        f"- Not specified in posting: {state.get('experience_alignment', {}).get('not_specified', 0)}",
        f"- Not evaluated: {state.get('experience_alignment', {}).get('not_evaluated', 0)}",
        "- Experience suitability is separate from role relevance.",
        f"- Confirmed experience-qualified opportunities: {len(experience_qualified_jobs)}",
        f"- Experience not specified: {len(experience_unspecified_jobs)}",
        f"- Outside target / seniority mismatch: {len(experience_outside_jobs)}",
        "",
        "## Experience-Qualified Shortlist",
        *[
            f"- {job.get('title') or 'Untitled'} — {job.get('company') or 'Company not listed'}"
            + (f" | {job.get('url')}" if job.get("url") else "")
            for job in experience_qualified_jobs
        ],
        *(
            ["- No postings are confirmed to fit the requested experience range."]
            if not experience_qualified_jobs else []
        ),
        "",
        "## Hiring Demand",
        report_data.get("hiring_demand", ""),
        "",
        "## Salary Observations",
        report_data.get("salary_observations", ""),
        "",
        "## Calculated Salary Statistics",
        f"- Currency: {salary_metrics['currency']}",
        f"- Employer-disclosed salary postings: {salary_metrics['reported_salary_postings']}",
        f"- Predicted salary postings (separate): {salary_metrics['predicted_salary_postings']}",
        f"- Postings without any salary value: {salary_metrics['postings_without_salary']}",
        f"- Minimum reported salary value: {salary_metrics['minimum_reported_salary']}",
        f"- Maximum reported salary value: {salary_metrics['maximum_reported_salary']}",
        f"- Median salary midpoint: {salary_metrics['median_salary_midpoint']}",
        "- Pay period: Not assumed unless explicitly supplied by the source.",
        "- Salary figures are raw reported amounts; do not compare them as equivalent compensation when pay periods are unknown.",
        "",
        "## Top Employers (calculated from matching postings)",
        *[
            f"- {item['employer']}: {item['posting_count']} postings"
            for item in employers
        ],
        "",
        "## In-Demand Skills (calculated from matching postings)",
        *[
            f"- {item['skill']}: {item['posting_count']} postings "
            f"({item['percentage_of_sample']}% of matching sample)"
            for item in skills
        ],
        "",
        "## Market Trends",
        *[f"- {item}" for item in report_data.get("market_trends", [])],
        "",
        "## Hiring Difficulty",
        report_data.get("hiring_difficulty", ""),
        "",
        "## Hiring Outlook",
        report_data.get("hiring_outlook", ""),
        "",
        "## Recruiter Recommendations",
        *[
            f"- {item}"
            for item in report_data.get("recruiter_recommendations", [])
        ],
        "",
        "## Data Limitations",
        *[
            f"- {item}"
            for item in report_data.get("data_limitations", [])
        ],
        f"- {len(excluded_jobs)} postings were excluded by the relevance filter.",
        "- Skill counts are keyword-based mentions in distinct matching postings.",
        "- Salary periods are not inferred when the source does not specify them.",
        "",
        f"**Confidence:** {report_data.get('confidence', 'Low')}",
    ]
    analysis = "\n".join(sections)

    notes = list(state.get("run_notes", []))
    notes.append(
        f"Calculated employer, skill, and salary metrics from "
        f"{len(matching_jobs)} matching postings."
    )
    notes.append(
        f"Employer-disclosed salary information was present in "
        f"{salary_metrics['reported_salary_postings']} matching postings; "
        f"{salary_metrics['predicted_salary_postings']} had predicted estimates."
    )
    if failed_batches:
        notes.append(f"{failed_batches} batch analysis task(s) failed.")
    if len(matching_jobs) < state.get("minimum_postings", 10):
        notes.append(
            "The number of relevant postings remained below the configured "
            "minimum after the permitted search retries."
        )

    report = {
        "status": "completed",
        "role": state.get("role"),
        "location": state.get("location"),
        "total_jobs": len(retrieved_jobs),
        "retrieved_jobs": len(retrieved_jobs),
        "matching_jobs": len(matching_jobs),
        "excluded_jobs_count": len(excluded_jobs),
        "analysis": analysis,
        "structured_analysis": report_data,
        "evidence_metrics": evidence_metrics,
        "experience_alignment": state.get("experience_alignment", {}),
        "jobs": matching_jobs,
        "experience_qualified_jobs": experience_qualified_jobs,
        "experience_unspecified_jobs": experience_unspecified_jobs,
        "experience_outside_jobs": experience_outside_jobs,
        "excluded_jobs": excluded_jobs,
        "batch_count": len(batch_results),
        "successful_batches": len(successful_batches),
        "failed_batches": failed_batches,
    }

    return {
        "total_jobs": len(retrieved_jobs),
        "market_analysis": analysis,
        "report_markdown": analysis,
        "market_report": report,
        "confidence_summary": report_data.get("confidence", "Low"),
        "hiring_outlook": report_data.get("hiring_outlook"),
        "recommendations": report_data.get("recruiter_recommendations", []),
        "run_notes": notes,
    }


# ============================================================
# 13. LEGACY SEQUENTIAL NODE (KEPT FOR BACKWARD COMPATIBILITY)
# ============================================================

def analysis_node(state: TalentMarketState):
    """
    Compatibility wrapper for older graph versions.
    The current graph should use prepare_batches_node,
    analyze_batch_node, and aggregate_analysis_node.
    """
    prepared = prepare_batches_node(state)
    compatible_state = dict(state)
    compatible_state.update(prepared)
    compatible_state["batch_results"] = []
    return aggregate_analysis_node(compatible_state)
