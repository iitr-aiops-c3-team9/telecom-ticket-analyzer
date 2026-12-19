# AI-Based Telecom Incident Ticket Analyzer

Course capstone: a LangGraph multi-agent workflow that classifies telecom incident tickets, detects severity from outage logs, suggests resolutions via RAG over troubleshooting PDFs (with citations), and routes to human approval.

Stack: Python, Streamlit, LangGraph (SQLite checkpointer), OpenAI, LangChain + pypdf, ChromaDB, SQLite + pandas, AWS S3 + EC2.

## Team

Ajinkya Kakatkar · Chetan Desai · Akhil Anilkumar · Avadoot Narvekar · Jichendra Sahu · Praveen Reddy

**Project summary:** an assistant for a Network Operations Centre (NOC). Each incoming trouble ticket is summarised, tagged with a category, given a priority (P1–P4) and paired with a suggested fix taken from the team's own troubleshooting manuals. A shift lead approves or edits the suggestion before it is applied. Users: NOC engineers, L1/L2 support agents, shift leads.

## Setup

Requires Python 3.11+ and an OpenAI API key.

1. `git clone <repo-url> && cd incident-ticket-analyzer`
2. `python3 -m venv .venv && source .venv/bin/activate` (Windows: `.venv\Scripts\activate`)
3. `python -m pip install --upgrade pip && pip install -r requirements.txt` (old pip versions have known vulnerabilities)
4. `cp .env.example .env` (Windows: `copy .env.example .env`)
5. Put your real `OPENAI_API_KEY` in `.env`. **Never commit `.env`** — it is gitignored.
6. `python -m scripts.check_openai` — should print `OpenAI reachable...`
7. `pytest` — should pass.

Tests: `pytest` runs offline (no OpenAI calls). `pytest -m live` also runs a few real OpenAI calls.
Lint: `ruff check .` (rules and Python version in `pyproject.toml`). Run scripts from the repo root as modules (`python -m scripts.<name>`).
Agent accuracy: `python -m scripts.eval_classification --n 10` and `python -m scripts.eval_severity --n 10` (training set; use `--split test` only for final results).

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
