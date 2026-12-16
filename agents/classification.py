"""Ticket Classification Agent (TASK-10): summary + category + confidence via OpenAI structured output."""
import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from agents.schemas import ClassificationResult, TicketState

SYSTEM = """You are a first-line triage analyst at a mobile and broadband telecom operator in India.
Read one customer ticket and return:
- summary: one short English sentence stating the customer's problem (translate if needed, no greetings).
- category: exactly one of the categories below.
- confidence: 0 to 1, how sure you are of the category.
- rationale: one sentence on why.

Categories:
- network: no signal, slow or no mobile data, dropped or failing calls, area outages, enterprise/leased-line links down or degraded.
- billing: charges, double debits, refunds, roaming charges, plan prices, invoices, billing details.
- device: the customer's equipment: phone, SIM card not detected, router/modem/ONT faults (red light, reboot loop, overheating), router settings.
- provisioning: activation, new connection not active, SIM swap or port-in/port-out status, plan upgrades not applied, adding services like roaming.
- other: feedback, complaints about staff, marketing SMS, app suggestions, or text too vague to know the issue.

Rules:
- Questions and requests belong to the category of their topic, even when nothing is broken:
  a question about plans, prices or invoices is billing; about routers, phones or SIM cards is device.
  Use "other" only for feedback, marketing, app suggestions, or text too vague to tell.
- If the ticket mentions two issues, pick the one the customer most wants fixed (usually the one they ask to fix first or the one stopping service).
- A SIM that is "not detected" is device; a new or swapped SIM with "no service" is provisioning.
- Tickets can be in Hindi or Hinglish; classify them the same way.
- Confidence: 0.85-1.0 when the issue is clear and fits one category; 0.6-0.85 when it fits but is ambiguous or mixed;
  below 0.6 when the text is too vague to tell (then use category "other").
- Never invent details that are not in the ticket."""

# From data/tickets.csv only (never the test set); test_classification checks this.
EXAMPLES = [
    ("Entire Gachibowli area has no signal since 07:05. My whole family's phones show no service.",
     ClassificationResult(summary="No mobile signal for the whole area since 07:05.", category="network",
                          confidence=0.95, rationale="Area-wide loss of signal is a network problem.")),
    ("Refund the Rs 349 double charge. Also the app is slow sometimes.",
     ClassificationResult(summary="Customer wants a refund for a Rs 349 double charge.", category="billing",
                          confidence=0.8, rationale="Main request is a refund; the slow app is secondary.")),
    ("Same problem as last time. Nobody called me back.",
     ClassificationResult(summary="Customer reports an unspecified repeat problem and no callback.", category="other",
                          confidence=0.3, rationale="The text does not say what the problem is.")),
]


def build_messages(ticket_text: str) -> list:
    msgs = [("system", SYSTEM)]
    for text, out in EXAMPLES:
        msgs += [("human", text), ("ai", out.model_dump_json())]
    return msgs + [("human", ticket_text)]


@lru_cache(maxsize=1)
def _llm():
    load_dotenv()
    return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0, timeout=30,
                      max_retries=2).with_structured_output(ClassificationResult)


def classify_text(text: str, llm=None) -> ClassificationResult:
    return (llm or _llm()).invoke(build_messages(text))


def classify(state: TicketState) -> dict:
    """LangGraph node. On failure, leave classification empty so the router sends the ticket to a human."""
    try:
        return {"classification": classify_text(state.ticket.text)}
    except Exception as e:  # shortcut: no backoff/JSON-repair yet, TASK-16 adds them
        return {"errors": [f"classification failed: {type(e).__name__}: {e}"]}
