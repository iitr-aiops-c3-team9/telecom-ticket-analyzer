# AI-Based Telecom Incident Ticket Analyzer

Course capstone: a LangGraph multi-agent workflow that classifies telecom incident tickets, detects severity from outage logs, suggests resolutions via RAG over troubleshooting PDFs (with citations), and routes to human approval.

Stack: Python, Streamlit, LangGraph (SQLite checkpointer), OpenAI, LangChain + pypdf, ChromaDB, SQLite + pandas, AWS S3 + EC2.

## Setup

Requires Python 3.11+ and an OpenAI API key.

1. `git clone <repo-url> && cd incident-ticket-analyzer`
2. `python3 -m venv .venv && source .venv/bin/activate` (Windows: `.venv\Scripts\activate`)
3. `python -m pip install --upgrade pip && pip install -r requirements.txt` (old pip versions have known vulnerabilities)
4. `cp .env.example .env` (Windows: `copy .env.example .env`)
5. Put your real `OPENAI_API_KEY` in `.env`. **Never commit `.env`** — it is gitignored.
6. `python scripts/check_openai.py` — should print `OpenAI reachable...`
7. `pytest` — should pass.

Tests: `pytest` runs offline (no OpenAI calls). `pytest -m live` also runs a few real OpenAI calls.
Agent accuracy: `python scripts/eval_classification.py --n 10` and `python scripts/eval_severity.py --n 10` (training set; use `--split test` only for final results).

Print the workflow diagram (Mermaid) from the code: `python -m agents.graph`. Design notes: `docs/architecture.md`.

On EC2, set the same variables as environment variables instead of using a `.env` file.

## Layout

| Folder | Purpose |
|---|---|
| `app/` | Streamlit UI |
| `agents/` | Classification, severity, resolution, human-approval agents + LangGraph workflow |
| `rag/` | PDF loading, chunking, ChromaDB indexing and retrieval |
| `tools/` | Shared helpers (S3, logging, outage-log lookups) |
| `data/` | Sample tickets, outage logs, troubleshooting PDFs |
| `tests/` | pytest tests |
| `docs/` | Design notes and reports |
| `scripts/` | One-off utilities |
