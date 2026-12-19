# Architecture, workflow and agent contracts (TASK-04)

The code version of everything here is `agents/schemas.py`. If this doc and that file disagree, the code wins. Update both in the same PR.

## 1. System architecture

```mermaid
flowchart LR
    U[Support engineer] --> UI[Streamlit app<br/>EC2]
    UI --> G[LangGraph workflow]
    G <--> CP[(SQLite<br/>checkpoints + tickets)]
    G --> A1[Classification agent]
    G --> A2[Severity agent]
    G --> RT[Retriever]
    G --> A3[Resolution agent]
    G --> A4[Human approval]
    A1 & A2 & A3 --> OAI[OpenAI API<br/>chat]
    A2 --> OL[(outage_logs.csv<br/>pandas)]
    RT --> VDB[(ChromaDB<br/>PDF chunks)]
    VDB -. built from .-> S3[(S3 raw/<br/>troubleshooting PDFs)]
    RT --> EMB[OpenAI API<br/>embeddings]
    A4 --> UI
    G --> CW[CloudWatch Logs<br/>JSON]
    UI --> S3R[(S3 reports/)]
```

| Component | Role |
|---|---|
| Streamlit (EC2) | Submit tickets, view the queue, approval inbox |
| LangGraph + SQLite checkpointer | Runs the workflow; pauses at human approval and resumes later |
| OpenAI chat | Classification, severity, resolution |
| OpenAI embeddings + ChromaDB | RAG over the troubleshooting PDFs |
| pandas + `outage_logs.csv` | Evidence for severity (alarms active at the ticket's site and time) |
| S3 | `raw/` holds PDFs and data, `reports/` holds exports |
| CloudWatch | JSON logs from every node |

## 2. Agent workflow

```mermaid
flowchart TD
    S([Ticket submitted]) --> C[Classification]
    C --> SEV[Severity detection<br/>uses outage logs]
    C --> RET[Retrieval<br/>ChromaDB]
    SEV --> R{Router}
    RET --> R
    R -- "P1 / P2" --> RES_U[Resolution<br/>urgent]
    R -- "P3 / P4" --> RES_S[Resolution<br/>standard]
    R -- "confidence < 0.6" --> HT[Human triage]
    RES_U --> HA[Human approval<br/>interrupt / resume]
    RES_S --> HA
    HT --> HA
    HA --> E([Closed: approved / edited / rejected])
```

- Severity and retrieval run **in parallel** after classification. The router waits for both.
- The urgent and standard paths use the same resolution agent. Urgent tickets go to the top of the approval inbox.
- Human triage skips the resolution agent. The reviewer sets the category and severity and writes the steps.
- Human approval uses LangGraph `interrupt()`. The graph pauses, its state is saved in SQLite, and the inbox resumes it by `thread_id = ticket_id`.

## 3. Ticket categories

| Category | Covers | Examples |
|---|---|---|
| `network` | Outages, coverage, speed, call quality | "No signal since morning", "4G very slow in Koramangala", "calls drop" |
| `billing` | Charges, refunds, plans, payments | "Charged twice", "roaming bill too high" |
| `device` | Handsets, routers/modems, SIM hardware | "Router keeps rebooting", "SIM not detected" |
| `provisioning` | Activation, SIM swap, plan changes, porting | "New connection not active", "port-in stuck" |
| `other` | Anything that fits none of the above | Feedback, general questions |

## 4. Severity rubric (P1–P4)

| Level | Definition | Typical signals | Outage-log evidence |
|---|---|---|---|
| **P1 Critical** | Service down for many customers, or emergency/enterprise-critical service down. No workaround | "Nobody in the area has signal", hospital or bank link down | An active outage matches the ticket's region and service, with high impact |
| **P2 High** | Major degradation for a region or a business customer. Workaround is poor or none | Very slow data across an area, frequent call drops, a business line down | An active or recent degraded-service event matches |
| **P3 Medium** | One customer affected, service partly works or has a workaround | A single router issue, one SIM not working, a billing error | No matching outage |
| **P4 Low** | Question, request or cosmetic issue. No service impact | Plan information, invoice copy, feedback | Not needed |

Rule of thumb: an active matching outage raises the severity by at least one level, never lowers it. The severity agent must list the matched outage IDs in `matched_outage_ids`.

**Implementation (TASK-11):** `tools/outage_logs.py` (`outage_lookup` tool) and `agents/severity.py`. The LLM applies the rubric. Code then enforces the outage floor (critical means P1, major means at least P2) for every category except billing and provisioning, and fills `matched_outage_ids` from the tool. If the LLM fails during an outage, the floor alone is used. Accuracy check: `python -m scripts.eval_severity`.

**Matching rule:** an outage matches a ticket when the log has an alarm for the ticket's `site_id` and the ticket's `created_at` falls between that event's first alarm and its `cleared` row. In the dataset, `fiber_cut` and `site_power_failure` (critical) mean P1, `cell_down` and `backhaul_degraded` (major) mean P2, and `battery_low` and `high_temperature` (minor) have no customer impact and never raise severity.

## 5. Router rules

Evaluated in order (`agents.schemas.route`):

1. Classification or severity missing, or either confidence below **0.6**: `human_triage`
2. Severity P1 or P2: `urgent`
3. Severity P3 or P4: `standard`

`CONFIDENCE_THRESHOLD = 0.6` is a starting value. Tune it in TASK-19 using the evaluation results.

## 6. Shared state and agent contracts

State is `TicketState`. Each node returns **only the fields it owns**:

| Node | Reads | Writes | Output model |
|---|---|---|---|
| Classification | `ticket` | `classification` | `ClassificationResult` (summary, category, confidence, rationale) |
| Severity | `ticket`, `classification` + outage logs | `severity` | `SeverityResult` (severity, confidence, matched_outage_ids, rationale) |
| Retrieval | `ticket`, `classification` | `retrieved` | `list[RetrievedChunk]` (source, page, text, score) |
| Router | `classification`, `severity` | `route` | `Route` |
| Resolution | `ticket`, `classification`, `severity`, `retrieved` | `resolution` | `ResolutionSuggestion` (steps, citations ≥ 1, confidence) |
| Human approval | everything | `approval` | `ApprovalDecision` (approved / edited / rejected, reviewer, comment) |
| Any node | — | `errors` | `list[str]`. Appended, never overwritten, so parallel nodes don't clash |

Rules for implementers:
- Use OpenAI structured output (`llm.with_structured_output(ClassificationResult)`) so agents return these models directly.
- Every resolution must cite at least one PDF page. The model rejects empty `citations`.
- If a node fails after retries (TASK-16), it appends to `errors` and leaves its own field as `None`. The router then sends the ticket to human triage.

## 7. Datasets (TASK-05, TASK-06)

Generated by `python -m scripts.generate_data`. The output is deterministic (seed 42), so re-running gives the same files. Use `--upload` to copy them to `s3://$S3_BUCKET/raw/`.

| File | Rows | Columns |
|---|---|---|
| `data/outage_logs.csv` | ~280 alarm rows from 27 events + routine noise | timestamp, event_id, site_id, alarm_type, severity (critical/major/minor/warning/info/cleared), message |
| `data/tickets.csv` | ~285 | ticket_id, created_at, site_id, region, service, customer_impact, text, **category**, **priority**, related_event_id, edge_case, duplicate_of |
| `data/tickets_test.csv` | ~60 | Same columns. **Held out: never use these as prompt examples.** |

- 30 sites across 10 areas (`BLR-WF-001` … `KOL-SL-003`), November 2026.
- A fiber cut takes down every site in its area. The other events hit a single site.
- `related_event_id` is the ground truth for severity evaluation (TASK-19).
- Edge cases (`edge_case` column): `vague`, `empty` (must be rejected by validation), `non_english` (Hindi and Hinglish), `mixed` (two issues; the label is the main one), `duplicate` (resubmitted within the hour, same labels), `after_outage` (complaint after the alarm cleared, so judged on its own), `minor_alarm_nearby` (minor alarm at the site that must not raise severity).
- The test split keeps duplicates with their original and covers every priority and edge case.

## 8. Dependency vulnerabilities (checked 13 Dec 2026)

`pip-audit` reports no issues apart from these. No fixed releases exist yet, so they are accepted for now:

| Package | Advisories | Why it doesn't affect us |
|---|---|---|
| chromadb 1.5.9 (latest) | GHSA-f4j7-r4q5-qw2c, GHSA-36p7-vc44-83pf (critical); GHSA-xph7-9rjv-w5fr, GHSA-2wm9-hf6c-p5cr (high) | All four are in Chroma's HTTP server (collection endpoints and RBAC). We only use the embedded `chromadb.PersistentClient` inside the app process. Never run `chroma run`, and never expose a Chroma port. |
| orjson 3.13.0 (latest; only chromadb needs it) | GHSA-gxwc-9pfr-x84p, GHSA-xx49-6mph-j9xm, GHSA-8w9h-qcf8-jg86, GHSA-x24x-6cph-g679 | Chroma uses it internally, and only on our own PDF chunks and metadata. User input never reaches it as raw JSON. |

Recheck before the demo, and bump the pins as soon as fixes ship: `pip install pip-audit && pip-audit -r requirements.txt`. If chromadb is still unfixed, LangChain's `InMemoryVectorStore` is a drop-in fallback with no extra packages.
