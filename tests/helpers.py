"""Builders and fakes shared by the tests."""
from agents.schemas import Category, ClassificationResult, Severity, SeverityResult

STUB = "stub"


class FakeLLM:
    """Stands in for a structured-output chat model: returns `result` or raises `error`, recording each call."""

    def __init__(self, result=None, error=None):
        self.result, self.error, self.calls = result, error, []

    def invoke(self, messages):
        self.calls.append(messages)
        if self.error:
            raise self.error
        return self.result


def classified(category=Category.NETWORK, confidence=0.9, summary="stub summary") -> ClassificationResult:
    return ClassificationResult(summary=summary, category=category, confidence=confidence, rationale=STUB)


def assessed(severity=Severity.P3, confidence=0.9, rationale=STUB) -> SeverityResult:
    return SeverityResult(severity=severity, confidence=confidence, rationale=rationale)
