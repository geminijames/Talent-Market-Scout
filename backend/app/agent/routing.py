
from app.agent.state import TalentMarketState


def route_after_search(state: TalentMarketState):
    """
    Decide whether the job search should be broadened
    or the workflow should proceed to analysis.
    """

    jobs = state.get("jobs", [])

    minimum = state.get("minimum_postings", 10)

    attempts = state.get("search_attempts", 0)

    max_retries = state.get("max_search_retries", 2)

    if len(jobs) < minimum and attempts <= max_retries:
        return "retry"

    return "analysis"
