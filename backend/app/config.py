
import os
from pathlib import Path
from dotenv import load_dotenv

# Project root: talent-market-scout/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load the root .env file
load_dotenv(PROJECT_ROOT / ".env")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID")
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY")
ADZUNA_COUNTRY = os.getenv("ADZUNA_COUNTRY", "in")

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def validate_config():
    missing = []

    if not GOOGLE_API_KEY:
        missing.append("GOOGLE_API_KEY")

    if not ADZUNA_APP_ID:
        missing.append("ADZUNA_APP_ID")

    if not ADZUNA_APP_KEY:
        missing.append("ADZUNA_APP_KEY")

    if missing:
        raise ValueError(
            f"Missing environment variables: {', '.join(missing)}"
        )
