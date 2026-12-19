import pytest

from agents import graph
from tests.helpers import assessed, classified


@pytest.fixture(autouse=True)
def offline_agents(monkeypatch, request):
    """Graph tests never call OpenAI: replace the real classifier and severity agent with fixed results."""
    if request.node.get_closest_marker("live"):
        return
    monkeypatch.setattr(graph, "classify", lambda _: {"classification": classified()})
    monkeypatch.setattr(graph, "severity", lambda _: {"severity": assessed()})
