import pytest

from agents import graph
from agents.schemas import Category, ClassificationResult, Severity, SeverityResult


@pytest.fixture(autouse=True)
def offline_classifier(monkeypatch, request):
    """Graph tests never call OpenAI: replace the real classifier and severity agent with fixed results."""
    if request.node.get_closest_marker("live"):
        return
    monkeypatch.setattr(graph, "classify", lambda s: {"classification": ClassificationResult(
        summary="stub summary", category=Category.NETWORK, confidence=0.9, rationale="stub")})
    monkeypatch.setattr(graph, "severity", lambda s: {"severity": SeverityResult(
        severity=Severity.P3, confidence=0.9, rationale="stub")})
