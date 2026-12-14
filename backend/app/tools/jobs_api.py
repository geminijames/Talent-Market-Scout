
import time
import random
import requests

from langchain_core.tools import tool

from app.config import (
    ADZUNA_APP_ID,
    ADZUNA_APP_KEY,
    ADZUNA_COUNTRY,
)


MAX_RETRIES = 3
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def _error_response(
    query: str,
    location: str,
    page: int,
    error: str,
    retryable: bool = False,
):
    """Return a consistent error response."""

    return {
        "query": query,
        "location": location,
        "page": page,
        "error": error,
        "retryable": retryable,
        "total_results": 0,
        "returned_results": 0,
        "jobs": [],
    }


def fetch_jobs(
    query: str,
    location: str,
    page: int = 1,
    results_per_page: int = 20,
    max_days_old: int = 30,
    employment_type: str | None = None,
):
    """Fetch real job postings from the Adzuna API with retries."""

    if not ADZUNA_APP_ID or not ADZUNA_APP_KEY:
        raise ValueError("Adzuna API credentials are missing.")

    page = max(1, page)
    results_per_page = max(1, min(results_per_page, 50))
    max_days_old = max(1, min(max_days_old, 365))

    url = (
        f"https://api.adzuna.com/v1/api/jobs/"
        f"{ADZUNA_COUNTRY}/search/{page}"
    )

    params = {
        "app_id": ADZUNA_APP_ID,
        "app_key": ADZUNA_APP_KEY,
        "results_per_page": results_per_page,
        "what": query,
        "where": location,
        "content-type": "application/json",
        "sort_by": "date",
        "max_days_old": max_days_old,
    }

    if employment_type:
        employment = employment_type.lower().strip().replace("_", "-")

        if employment in ("full-time", "full time", "permanent"):
            params["full_time"] = 1

        elif employment in ("part-time", "part time"):
            params["part_time"] = 1

        elif employment == "contract":
            params["contract"] = 1

    response = None

    # Retry transient API failures.
    for attempt in range(MAX_RETRIES):
        try:
            response = requests.get(
                url,
                params=params,
                timeout=(5, 25),
            )

            if response.status_code in RETRYABLE_STATUS_CODES:
                if attempt < MAX_RETRIES - 1:
                    retry_after = response.headers.get("Retry-After")

                    try:
                        delay = float(retry_after)
                    except (TypeError, ValueError):
                        delay = (2 ** attempt) + random.uniform(0, 1)

                    time.sleep(min(delay, 10))
                    continue

            response.raise_for_status()
            break

        except requests.Timeout:
            if attempt == MAX_RETRIES - 1:
                raise

            time.sleep((2 ** attempt) + random.uniform(0, 1))

        except requests.ConnectionError:
            if attempt == MAX_RETRIES - 1:
                raise

            time.sleep((2 ** attempt) + random.uniform(0, 1))

        except requests.HTTPError:
            # Do not retry non-transient HTTP errors.
            raise

    if response is None:
        raise requests.RequestException(
            "Adzuna API did not return a response."
        )

    data = response.json()

    if not isinstance(data, dict):
        raise ValueError("Adzuna returned an invalid response format.")

    jobs = []

    for item in data.get("results", []):
        company_data = item.get("company") or {}
        location_data = item.get("location") or {}
        category_data = item.get("category") or {}

        jobs.append({
            "id": item.get("id"),
            "title": item.get("title"),
            "company": company_data.get("display_name"),
            "location": location_data.get("display_name"),
            "description": item.get("description"),
            "created": item.get("created"),
            "salary_min": item.get("salary_min"),
            "salary_max": item.get("salary_max"),
            "salary_is_predicted": item.get("salary_is_predicted"),
            "currency": "INR" if ADZUNA_COUNTRY == "in" else None,
            "url": item.get("redirect_url"),
            "category": category_data.get("label"),
            "contract_type": item.get("contract_type"),
            "contract_time": item.get("contract_time"),
        })

    return {
        "query": query,
        "location": location,
        "page": page,
        "date_range_days": max_days_old,
        "total_results": data.get("count", 0),
        "returned_results": len(jobs),
        "jobs": jobs,
        "error": None,
        "retryable": False,
    }


@tool
def search_jobs(
    query: str,
    location: str,
    page: int = 1,
    results_per_page: int = 20,
    max_days_old: int = 30,
    employment_type: str | None = None,
) -> dict:
    """
    Search real job postings using the Adzuna API.

    Args:
        query: Job title or relevant search keywords.
        location: City, region or country.
        page: Adzuna results page.
        results_per_page: Number of postings to retrieve, maximum 50.
        max_days_old: Only retrieve postings from this many days.
        employment_type: Optional full-time, part-time or contract filter.
    """

    try:
        return fetch_jobs(
            query=query,
            location=location,
            page=page,
            results_per_page=results_per_page,
            max_days_old=max_days_old,
            employment_type=employment_type,
        )

    except ValueError as exc:
        return _error_response(
            query, location, page, str(exc), retryable=False
        )

    except requests.Timeout:
        return _error_response(
            query,
            location,
            page,
            "Adzuna API request timed out after retries.",
            retryable=True,
        )

    except requests.HTTPError as exc:
        status = (
            exc.response.status_code
            if exc.response is not None
            else "unknown"
        )

        return _error_response(
            query,
            location,
            page,
            f"Adzuna API returned HTTP {status}.",
            retryable=status in RETRYABLE_STATUS_CODES,
        )

    except requests.ConnectionError:
        return _error_response(
            query,
            location,
            page,
            "Could not connect to the Adzuna API after retries.",
            retryable=True,
        )

    except requests.RequestException as exc:
        return _error_response(
            query,
            location,
            page,
            f"Adzuna request failed: {str(exc)}",
            retryable=False,
        )

    except Exception as exc:
        return _error_response(
            query,
            location,
            page,
            f"Unexpected job search error: {str(exc)}",
            retryable=False,
        )
