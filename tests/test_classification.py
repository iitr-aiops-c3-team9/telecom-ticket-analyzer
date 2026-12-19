import pytest

from agents import classification
from agents.dataset import load_tickets
from agents.schemas import Route, Ticket, TicketState, route
from tests.helpers import FakeLLM, classified

TICKET_TEXT = "No signal in Dwarka since morning"


def state(text=TICKET_TEXT):
    return TicketState(ticket=Ticket(ticket_id="T1", text=text))


def test_prompt_has_rules_examples_and_ticket_last():
    msgs = classification.build_messages("my ticket")
    assert msgs[0][0] == "system" and "provisioning" in msgs[0][1]
    assert [m[0] for m in msgs[1:-1]] == ["human", "ai"] * len(classification.EXAMPLES)
    assert msgs[-1] == ("human", "my ticket")


def test_examples_come_from_training_set_only():
    train, test = set(load_tickets("train").text), set(load_tickets("test").text)
    for text, _ in classification.EXAMPLES:
        assert text in train and text not in test


def test_node_returns_classification(monkeypatch):
    out = classified(summary="No signal.")
    fake = FakeLLM(result=out)
    monkeypatch.setattr(classification, "make_llm", lambda _: fake)
    assert classification.classify(state()) == {"classification": out}
    assert fake.calls[0][-1] == ("human", TICKET_TEXT)


def test_node_failure_goes_to_human_triage(monkeypatch):
    monkeypatch.setattr(classification, "make_llm", lambda _: FakeLLM(error=TimeoutError("OpenAI timed out")))
    update = classification.classify(state())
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
@pytest.mark.parametrize(("text", "expected", "low"), SAMPLES)
def test_live_sample_tickets(text, expected, low):
    out = classification.classify_text(text)
    assert out.category.value == expected
    assert out.summary.strip()
    assert (out.confidence < 0.6) == low
