from pathlib import Path

import pandas as pd
import pytest

from agents import classification as C
from agents.schemas import Category, ClassificationResult, Route, Ticket, TicketState, route

DATA = Path(__file__).resolve().parent.parent / "data"


class FakeLLM:
    def __init__(self, result=None, error=None):
        self.result, self.error, self.calls = result, error, []

    def invoke(self, messages):
        self.calls.append(messages)
        if self.error:
            raise self.error
        return self.result


def state(text="No signal in Dwarka since morning"):
    return TicketState(ticket=Ticket(ticket_id="T1", text=text))


def test_prompt_has_rules_examples_and_ticket_last():
    msgs = C.build_messages("my ticket")
    assert msgs[0][0] == "system" and "provisioning" in msgs[0][1]
    assert [m[0] for m in msgs[1:-1]] == ["human", "ai"] * len(C.EXAMPLES)
    assert msgs[-1] == ("human", "my ticket")


def test_examples_come_from_training_set_only():
    train = set(pd.read_csv(DATA / "tickets.csv", keep_default_na=False).text)
    test = set(pd.read_csv(DATA / "tickets_test.csv", keep_default_na=False).text)
    for text, _ in C.EXAMPLES:
        assert text in train and text not in test


def test_node_returns_classification(monkeypatch):
    out = ClassificationResult(summary="No signal.", category=Category.NETWORK, confidence=0.9, rationale="x")
    fake = FakeLLM(result=out)
    monkeypatch.setattr(C, "_llm", lambda: fake)
    assert C.classify(state()) == {"classification": out}
    assert fake.calls[0][-1] == ("human", "No signal in Dwarka since morning")


def test_node_failure_goes_to_human_triage(monkeypatch):
    monkeypatch.setattr(C, "_llm", lambda: FakeLLM(error=TimeoutError("OpenAI timed out")))
    update = C.classify(state())
    assert "classification" not in update and "TimeoutError" in update["errors"][0]
    assert route(state().model_copy(update=update)) == Route.HUMAN_TRIAGE


SAMPLES = [  # (text, expected category, expect low confidence)
    ("Wi-Fi router LOS light is blinking red, no internet. Other neighbours are fine.", "device", False),
    ("Charged Rs 599 twice for one recharge, please refund.", "billing", False),
    ("मेरा इंटरनेट कल से काम नहीं कर रहा है, कृपया जल्दी ठीक करें।", "network", False),
    ("Port-in request from my old operator is stuck for 5 days.", "provisioning", False),
    ("Very bad service!!!", "other", True),
]


@pytest.mark.live
@pytest.mark.parametrize("text,expected,low", SAMPLES)
def test_live_sample_tickets(text, expected, low):
    out = C.classify_text(text)
    assert out.category.value == expected
    assert out.summary.strip()
    assert (out.confidence < 0.6) == low
