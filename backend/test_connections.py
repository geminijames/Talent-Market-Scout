
from app.config import (
    GOOGLE_API_KEY,
    GEMINI_MODEL,
    validate_config,
)

from app.tools.jobs_api import fetch_jobs
from langchain_google_genai import ChatGoogleGenerativeAI


def test_gemini():
    print("\nTesting Gemini connection...")

    model = ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GOOGLE_API_KEY,
        temperature=0,
    )

    response = model.invoke(
        "Reply with exactly: Gemini connection successful"
    )

    print("Gemini:", response.content)


def test_adzuna():
    print("\nTesting Adzuna connection...")

    result = fetch_jobs(
        query="Python Developer",
        location="Bangalore",
        results_per_page=5,
    )

    print("Total matching jobs:", result["total_results"])
    print("Jobs returned:", result["returned_results"])

    for job in result["jobs"]:
        print(
            job["title"],
            "|",
            job["company"],
            "|",
            job["location"],
        )


if __name__ == "__main__":
    validate_config()

    test_gemini()
    test_adzuna()

    print("\nAll connection tests completed.")
