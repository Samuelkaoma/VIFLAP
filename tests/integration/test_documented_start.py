"""The documented ways to start the API must actually start it.

The README and the Dockerfile both named ``build_demonstration_container`` as
the ``uvicorn --factory`` target. uvicorn calls a factory with no arguments, and
that function needs an audit path and returns a container rather than an ASGI
application, so neither the documented command nor the image could start.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from uvicorn.importer import import_from_string

ROOT = Path(__file__).resolve().parents[2]


def _factory_targets() -> list[tuple[str, str]]:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    targets = [("README.md", t) for t in re.findall(r"uvicorn --factory (\S+)", readme)]
    targets += [
        ("Dockerfile", t)
        for t in re.findall(r'"--factory",[\s\\]*"([^"]+)"', dockerfile, flags=re.S)
    ]
    return targets


def test_both_documents_name_a_factory() -> None:
    sources = {source for source, _ in _factory_targets()}
    assert sources == {"README.md", "Dockerfile"}


@pytest.mark.parametrize(("source", "target"), _factory_targets())
def test_documented_factory_serves_the_api(
    source: str, target: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VIFLAP_AUDIT_LOG", str(tmp_path / "audit.jsonl"))

    # What `uvicorn --factory` does: import the target and call it bare.
    app = import_from_string(target)()

    assert isinstance(app, FastAPI), f"{source}: {target} does not return an app"
    body = TestClient(app).get("/health").json()
    assert body["status"] == "ok"
    assert (tmp_path / "audit.jsonl").parent.exists()
