"""Severity Detection Agent (TASK-11): P1-P4 from the ticket, its category and the outage-log tool.

1. The tool looks up alarm events active at the ticket's site and time.
2. The LLM applies the rubric (docs/architecture.md section 4) to the text plus that evidence.
3. A guardrail enforces the evidence: an impacting outage sets a floor (critical -> P1, major -> P2)
   that the LLM cannot go below, and the matched event IDs always come from the tool, never the LLM.
"""
import json
import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from agents.schemas import Category, Severity, SeverityResult, TicketState
from tools.outage_logs import outage_lookup

SYSTEM = """You are the severity desk at a mobile and broadband telecom operator in India.
Given one ticket, its category, customer impact and the outage-log events active at the customer's site
when the ticket was raised, assign a priority:

- P1 Critical: service down for many customers, or an emergency/enterprise-critical service down, no workaround.
- P2 High: major degradation for an area, or a business/enterprise line down or degraded.
- P3 Medium: one customer has a real problem (service not working, wrong charge, failed activation, faulty device),
  or the ticket is too vague to tell how serious it is.
- P4 Low: nothing is wrong: a question, request or information ask (plan info, invoice copy, how-to, feedback).

Rules:
- An active critical outage (fiber cut, site power failure) at the site means P1 for network problems;
  an active major outage (cell down, backhaul degraded) means at least P2. Cite the event IDs in the rationale.
- Minor alarms (battery low, high temperature) have no customer impact: ignore them and judge the text alone.
- No impacting outage: judge from the text and customer impact only. Enterprise links down or degraded are P2.
- Billing and provisioning problems are never caused by a radio outage.
- A wrong or extra charge, double debit or refund request is P3: the customer has lost money, so it is not a question.
- A complaint that something is wrong but too vague to tell what ("help", "bad service", "same problem again")
  is P3, never P4, with confidence below 0.6.
- confidence: 0.85-1.0 when evidence or text makes the level clear; 0.6-0.85 when it is a judgement call;
  below 0.6 when the text is too vague.
- rationale: one or two sentences. Leave matched_outage_ids empty (the system fills it)."""

ORDER = [Severity.P1, Severity.P2, Severity.P3, Severity.P4]
NOT_OUTAGE_RELATED = {Category.BILLING, Category.PROVISIONING}


def lookup(state: TicketState) -> list[dict]:
    t = state.ticket
    if not t.site_id:
        return []
    return outage_lookup.invoke({"site_id": t.site_id, "at": t.created_at.isoformat()})


def build_messages(state: TicketState, events: list[dict]) -> list:
    t, c = state.ticket, state.classification
    facts = {"text": t.text, "category": c.category.value if c else "unknown", "service": t.service,
             "customer_impact": t.customer_impact, "created_at": t.created_at.isoformat(),
             "active_outage_events": events}
    return [("system", SYSTEM), ("human", json.dumps(facts, ensure_ascii=False, indent=1))]


def apply_evidence(result: SeverityResult | None, events: list[dict], category: Category | None) -> SeverityResult | None:
    """Raise to the outage floor and attach matched IDs. result=None means the LLM failed."""
    impacting = [e for e in events if e["implies"]]
    if category in NOT_OUTAGE_RELATED or not impacting:
        return result and result.model_copy(update={"matched_outage_ids": []})
    floor = min((Severity(e["implies"]) for e in impacting), key=ORDER.index)
    ids = [e["event_id"] for e in impacting]
    evidence = "; ".join(f"{e['event_id']} {e['alarm_type']} ({e['severity']}) active since {e['start'][11:16]}"
                         for e in impacting)
    if result is None:
        return SeverityResult(severity=floor, confidence=0.9, matched_outage_ids=ids,
                              rationale=f"LLM unavailable; set from outage log: {evidence}.")
    sev = min(result.severity, floor, key=ORDER.index)
    rationale = result.rationale if all(i in result.rationale for i in ids) else f"{result.rationale} Evidence: {evidence}."
    return result.model_copy(update={"severity": sev, "matched_outage_ids": ids, "rationale": rationale,
                                     "confidence": max(result.confidence, 0.9) if sev == floor else result.confidence})


@lru_cache(maxsize=1)
def _llm():
    load_dotenv()
    return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0, timeout=30,
                      max_retries=2).with_structured_output(SeverityResult)


def assess(state: TicketState, llm=None) -> tuple[SeverityResult | None, list[dict], str | None]:
    events = lookup(state)
    category = state.classification.category if state.classification else None
    try:
        raw, err = (llm or _llm()).invoke(build_messages(state, events)), None
    except Exception as e:  # shortcut: no backoff/JSON-repair yet, TASK-16 adds them
        raw, err = None, f"severity failed: {type(e).__name__}: {e}"
    return apply_evidence(raw, events, category), events, err


def severity(state: TicketState) -> dict:
    """LangGraph node. If the LLM fails and no outage decides it, leave severity empty -> human triage."""
    result, _, err = assess(state)
    update = {"severity": result} if result else {}
    return update | ({"errors": [err]} if err else {})
