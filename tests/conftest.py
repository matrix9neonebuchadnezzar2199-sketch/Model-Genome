"""Inject the state-changing API header so existing TestClient calls stay valid."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

_STATE_CHANGING = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_original_request = TestClient.request


def _request_with_client_header(self, method, url, **kwargs):
    if str(method).upper() in _STATE_CHANGING:
        headers = dict(kwargs.pop("headers", None) or {})
        headers.setdefault("X-Model-Genome-Request", "1")
        kwargs["headers"] = headers
    return _original_request(self, method, url, **kwargs)


@pytest.fixture(autouse=True)
def _model_genome_client_header(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TestClient, "request", _request_with_client_header)
