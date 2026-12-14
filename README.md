# Talent Market Scout

An AI-powered talent market research agent that helps recruiters understand hiring demand, compensation trends, required skills, and hiring difficulty for a given role and location.

Built using Python, FastAPI, LangGraph, LangChain, Google Gemini, Adzuna API, and React.

## Project Overview

Talent Market Scout converts a hiring request into an evidence-backed talent market brief.

The agent:
- Accepts a job role, location, experience level, work mode, and employment type.
- Identifies missing information and asks clarification questions when necessary.
- Plans relevant job-title search variations.
- Retrieves real job postings through the Adzuna API.
- Removes duplicate job listings and evaluates relevant postings.
- Analyses hiring demand, salary information, skills, and employers.
- Generates a structured market report with confidence levels and hiring recommendations.

## Technology Stack

**Backend**
- Python
- FastAPI
- LangGraph
- LangChain
- Google Gemini
- Pydantic
- Adzuna Jobs API

**Frontend**
- React
- Vite
- JavaScript
- CSS

## Architecture

The backend uses a LangGraph StateGraph to coordinate the research workflow.

Main workflow:

1. Intake the hiring request.
2. Check whether clarification is required.
3. Pause for user input when necessary.
4. Generate a search plan.
5. Retrieve job postings using the jobs search tool.
6. Deduplicate and filter job postings.
7. Analyse postings in batches.
8. Aggregate findings into a structured market report.

The graph uses a checkpointer to preserve execution state when the agent pauses for clarification.

## Project Structure

```text
Talent-Market-Scout/
│
├── backend/
│   ├── app/
│   │   ├── agent/
│   │   ├── tools/
│   │   ├── ui/
│   │   ├── config.py
│   │   └── main.py
│   └── requirements.txt
│
├── frontend/
│   ├── public/
│   ├── src/
│   ├── package.json
│   └── index.html
│
├── samples/
├── .env.example
├── .gitignore
└── README.md
```

## Prerequisites

- Python 3.10 or later
- Node.js and npm
- Google Gemini API key
- Adzuna API credentials


## Environment Configuration

The backend loads environment variables from the `.env` file located in the project root.

Create a `.env` file in the root directory using `.env.example` as a reference.

Required variables:

- GOOGLE_API_KEY
- ADZUNA_APP_ID
- ADZUNA_APP_KEY
- ADZUNA_COUNTRY
- GEMINI_MODEL

The application uses Gemini for AI-powered analysis and Adzuna for retrieving real job postings.

Never commit your `.env` file or expose API credentials publicly.


### 1. Clone the repository

```bash
git clone https://github.com/geminijames/Talent-Market-Scout.git
cd Talent-Market-Scout
```

### 2. Set up the backend

```bash
cd backend
python -m venv venv
```

Activate the virtual environment on Windows:

```powershell
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure the required environment variables before starting the backend.

Start the FastAPI server:

```bash
uvicorn app.main:app --reload --port 8000
```

Backend API:

`http://localhost:8000`

API documentation:

`http://localhost:8000/docs`

### 3. Set up the frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the local URL printed by Vite in your browser.

## Human-in-the-Loop

When a hiring request is ambiguous, the agent pauses execution and asks clarification questions.

The user provides answers, and the graph resumes using the same thread identifier and saved state.

This workflow uses LangGraph's `interrupt()` and `Command(resume=...)` capabilities.

## Market Report

The final market brief is designed to include:

- Market summary
- Job posting volume
- Hiring demand and employer insights
- Compensation information
- Most requested skills
- Confidence-tagged findings
- Recommended job title and salary band
- Hiring outlook
- Run notes and assumptions

## Known Limitations

- Market insights depend on the availability and quality of external job postings.
- Salary information may be missing or reported in different currencies and periods.
- Results depend on Adzuna API availability and rate limits.
- LLM-generated interpretations should be reviewed before making hiring decisions.
- Results are based on the postings retrieved during the research run, not the entire labour market.

## Repository

GitHub: https://github.com/geminijames/Talent-Market-Scout

## Author

Gemini G
