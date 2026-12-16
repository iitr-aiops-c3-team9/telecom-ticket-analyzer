"""Shared contracts: the LangGraph state and every agent's input/output.

Design rules (see docs/architecture.md):
- Each node reads TicketState and returns a dict with ONLY the field(s) it owns.
- Severity and retrieval run in parallel, so they write disjoint fields
  (`severity`, `retrieved`) and need no reducer.
"""
from datetime import datetime, timezone
from enum import Enum
import operator
from typing import Annotated, Literal

from pydantic import BaseModel, Field

CONFIDENCE_THRESHOLD = 0.6  # below this, a human triages the ticket


class Category(str, Enum):
    NETWORK = "network"            # outages, no signal, slow data, dropped calls
    BILLING = "billing"            # charges, refunds, plan pricing
    DEVICE = "device"              # handset, router/modem, SIM hardware
    PROVISIONING = "provisioning"  # activation, SIM swap, plan change, porting
    OTHER = "other"                # anything that fits none of the above


class Severity(str, Enum):
    P1 = "P1"  # critical
    P2 = "P2"  # high
    P3 = "P3"  # medium
    P4 = "P4"  # low


class Route(str, Enum):
    URGENT = "urgent"              # P1/P2
    STANDARD = "standard"          # P3/P4
    HUMAN_TRIAGE = "human_triage"  # low confidence


Confidence = Annotated[float, Field(ge=0.0, le=1.0)]


# ---- Input ----
class Ticket(BaseModel):
    ticket_id: str
    text: str = Field(min_length=1)
    site_id: str | None = None         # cell site, e.g. "BLR-WF-001"; used to match outage logs
    region: str | None = None
    service: str | None = None         # mobile_data, voice, fiber_broadband, sms, enterprise_leased_line
    customer_impact: Literal["single_customer", "multiple_customers", "enterprise", "unknown"] = "unknown"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# ---- Agent outputs ----
class ClassificationResult(BaseModel):
    summary: str = Field(min_length=1)  # one English sentence, shown in the queue
    category: Category
    confidence: Confidence
    rationale: str


class SeverityResult(BaseModel):
    severity: Severity
    confidence: Confidence
    matched_outage_ids: list[str] = []  # outage_logs.csv rows that support the decision
    rationale: str


class RetrievedChunk(BaseModel):
    source: str  # PDF file name
    page: int
    text: str
    score: float


class Citation(BaseModel):
    source: str
    page: int


class ResolutionSuggestion(BaseModel):
    steps: list[str] = Field(min_length=1)
    citations: list[Citation] = Field(min_length=1)  # every suggestion must cite a PDF
    confidence: Confidence


class ApprovalDecision(BaseModel):
    status: Literal["approved", "rejected", "edited"]
    reviewer: str
    comment: str = ""
    edited_steps: list[str] | None = None  # set when status == "edited"
    decided_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# ---- Graph state ----
class TicketState(BaseModel):
    ticket: Ticket
    classification: ClassificationResult | None = None  # owner: classification node
    severity: SeverityResult | None = None              # owner: severity node
    retrieved: list[RetrievedChunk] = []                # owner: retrieval node
    route: Route | None = None                          # owner: router
    resolution: ResolutionSuggestion | None = None      # owner: resolution node
    approval: ApprovalDecision | None = None            # owner: human approval node
    # Parallel nodes may both report errors, so updates are concatenated, not overwritten.
    errors: Annotated[list[str], operator.add] = []


def route(state: TicketState) -> Route:
    """Router rule: low confidence -> human triage; else P1/P2 urgent, P3/P4 standard."""
    c, s = state.classification, state.severity
    if c is None or s is None or min(c.confidence, s.confidence) < CONFIDENCE_THRESHOLD:
        return Route.HUMAN_TRIAGE
    return Route.URGENT if s.severity in (Severity.P1, Severity.P2) else Route.STANDARD
