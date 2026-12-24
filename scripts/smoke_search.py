"""Do what the README's walkthrough does, against a running service.

Signs in as the invented investigator, searches, then signs in as the invented
auditor and finds that search in the trail. Exits non-zero at the first step
that does not work. Uses only the standard library, so it can run anywhere.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


def call(
    base: str, path: str, token: str = "", body: Any = None, post: bool = False
) -> Any:
    request = urllib.request.Request(
        base + path,
        data=json.dumps(body).encode() if body is not None else (b"" if post else None),
        headers={
            "Content-Type": "application/json",
            **({"Authorization": f"Bearer {token}"} if token else {}),
        },
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def wait_until_answering(base: str, seconds: float = 60.0) -> None:
    deadline = time.monotonic() + seconds
    while True:
        try:
            call(base, "/ping")
            return
        except (urllib.error.URLError, OSError):
            if time.monotonic() > deadline:
                raise
            time.sleep(1.0)


def sign_in(base: str, identity: str) -> str:
    query = urllib.parse.urlencode({"identity": identity})
    return call(base, f"/api/v1/demonstration/sign-in?{query}", post=True)["token"]


def main(base: str) -> int:
    wait_until_answering(base)
    health = call(base, "/health")
    print(f"{health['mode']}: audit entries consistent: {health['audit_chain_intact']}")

    offered = call(base, "/api/v1/demonstration")
    found = call(
        base,
        "/api/v1/searches",
        sign_in(base, "demo-investigator"),
        {
            "probe_incident_id": offered["example_incidents"][0],
            "case_reference": offered["example_case_reference"],
        },
    )
    print(
        f"search: {found['n_candidates_considered']} considered, "
        f"{found['n_candidates_compared']} compared, {found['n_declined']} declined"
    )
    if found["n_candidates_considered"] < 1:
        print("the search had nothing to look at", file=sys.stderr)
        return 1

    trail = call(base, "/api/v1/audit?limit=50", sign_in(base, "demo-auditor"))
    if not any(entry["action"] == "search_database" for entry in trail):
        print("the search is missing from the audit trail", file=sys.stderr)
        return 1
    print("the search is in the audit trail")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"))
