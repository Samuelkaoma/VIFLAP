"""What the running service does with identity, refusals, and slow work."""

from __future__ import annotations

import base64
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from viflap.application.comparison import CompareIncidents
from viflap.application.ports import EvidenceBundle
from viflap.domain.errors import IdentityNotVerified, SeparationOfDutiesViolation
from viflap.domain.governance import AnalystRole
from viflap.interfaces.api.app import create_app
from viflap.interfaces.api.identity import SignedIdentityResolver, issue_token
from viflap.interfaces.bootstrap import (
    DEMONSTRATION_CASE,
    build_demonstration_app,
    build_demonstration_container,
)

KEY = b"0123456789abcdef0123456789abcdef"
COMPARE = {"incident_a": "DEMO-2026-00001", "incident_b": "DEMO-2026-00002"}
CASE = {"X-Case-Reference": DEMONSTRATION_CASE}


@pytest.fixture
def container(tmp_path):
    return build_demonstration_container(tmp_path / "audit.jsonl")


@pytest.fixture
def client(tmp_path, monkeypatch) -> TestClient:
    monkeypatch.setenv("VIFLAP_AUDIT_LOG", str(tmp_path / "audit.jsonl"))
    return TestClient(build_demonstration_app(), raise_server_exceptions=False)


def _sign_in(client: TestClient, identity: str) -> dict[str, str]:
    response = client.post("/api/v1/demonstration/sign-in", params={"identity": identity})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['token']}"}


@pytest.fixture
def investigator(client) -> dict[str, str]:
    return _sign_in(client, "demo-investigator")


@pytest.fixture
def auditor(client) -> dict[str, str]:
    return _sign_in(client, "demo-auditor")


def _entries(client, auditor, **params) -> list[dict]:
    response = client.get("/api/v1/audit", headers=auditor, params=params)
    assert response.status_code == 200, response.text
    return response.json()


def _search(client, headers, probe="DEMO-2026-00001", case=DEMONSTRATION_CASE):
    return client.post(
        "/api/v1/searches",
        headers=headers,
        json={"probe_incident_id": probe, "case_reference": case},
    )


class TestADemonstrationSearchCompletes:
    def test_it_explains_every_stream_of_every_candidate(self, client, investigator):
        body = _search(client, investigator).json()
        assert body["results"] == []
        assert body["n_candidates_considered"] == body["n_declined"] == 5
        assert len(body["declined"]) == 5
        for candidate in body["declined"]:
            assert candidate["incident_id"].startswith("DEMO-")
            assert len(candidate["streams"]) == 5
            for stream in candidate["streams"]:
                assert stream["status"] == "absent"
                assert stream["log10_lr"] is None
                assert stream["absence_detail"]

    def test_a_declined_comparison_keeps_its_reasons(self, client, investigator):
        response = client.post(
            "/api/v1/comparisons", headers={**investigator, **CASE}, params=COMPARE
        )
        assert response.status_code == 422
        streams = response.json()["streams"]
        assert len(streams) == 5
        assert all(stream["absence_detail"] for stream in streams)

    def test_the_deployment_says_what_it_is(self, client):
        health = client.get("/health").json()
        assert health["mode"] == "demonstration"
        assert "no trained" in health["notice"].lower()

    def test_the_examples_it_offers_work(self, client, investigator):
        offered = client.get("/api/v1/demonstration").json()
        assert len(offered["example_incidents"]) >= 2
        for probe in offered["example_incidents"]:
            response = _search(
                client,
                investigator,
                probe=probe,
                case=offered["example_case_reference"],
            )
            assert response.status_code == 200, probe


class TestAnOperationStartsFromItsOwnCase:
    """A complaint opens a search from its own incident, not from anyone else's."""

    OTHER_CASE = "DEMO-2026-0002"
    OTHERS_INCIDENT = "DEMO-2026-00005"

    def test_a_search_cannot_start_from_another_case(self, client, investigator, auditor):
        response = _search(client, investigator, probe=self.OTHERS_INCIDENT)
        assert response.status_code == 403
        body = response.json()
        assert body["error_type"] == "IncidentOutsideCase"
        assert self.OTHER_CASE not in response.text, "whose it is stays unsaid"
        entry = _entries(client, auditor, case_reference=DEMONSTRATION_CASE)[0]
        assert entry["action"] == "search_database"
        assert entry["outcome"].startswith("refused")
        assert entry["parameters"]["probe"] == self.OTHERS_INCIDENT

    def test_but_it_reaches_the_incidents_of_every_case(self, client, investigator):
        """Linking separate complaints is what a search is for."""
        found = {c["incident_id"] for c in _search(client, investigator).json()["declined"]}
        assert self.OTHERS_INCIDENT in found
        assert len(found) == 5

    def test_the_other_case_may_start_from_its_own(self, client, investigator):
        response = _search(
            client, investigator, probe=self.OTHERS_INCIDENT, case=self.OTHER_CASE
        )
        assert response.status_code == 200

    def test_a_comparison_needs_one_incident_of_the_case(
        self, client, investigator, auditor
    ):
        def compare(first, second):
            return client.post(
                "/api/v1/comparisons",
                headers={**investigator, **CASE},
                params={"incident_a": first, "incident_b": second},
            )

        assert compare("DEMO-2026-00001", self.OTHERS_INCIDENT).status_code == 422
        assert compare(self.OTHERS_INCIDENT, "DEMO-2026-00001").status_code == 422
        refused = compare("DEMO-2026-00004", self.OTHERS_INCIDENT)
        assert refused.status_code == 403
        assert refused.json()["error_type"] == "IncidentOutsideCase"
        entry = _entries(client, auditor, case_reference=DEMONSTRATION_CASE)[0]
        assert entry["action"] == "refused_request"
        assert entry["case_reference"] == DEMONSTRATION_CASE

    def test_an_unknown_incident_is_still_not_found(self, client, investigator):
        assert _search(client, investigator, probe="DEMO-2026-99999").status_code == 404


class TestAReasonIsCheckedBeforeTheWork:
    REASON = "Number identified from cell-site records"

    def test_a_search_says_which_word_and_does_nothing(self, client, investigator, auditor):
        """It used to run, be recorded as done, and then not be shown."""
        response = client.post(
            "/api/v1/searches",
            headers=investigator,
            json={
                "probe_incident_id": "DEMO-2026-00001",
                "case_reference": DEMONSTRATION_CASE,
                "restricted_population": 5,
                "restriction_justification": self.REASON,
            },
        )
        assert response.status_code == 400
        assert "reason" in response.json()["message"]
        assert response.json()["context"]["value"] == "identified"
        done = [
            entry
            for entry in _entries(client, auditor, case_reference=DEMONSTRATION_CASE)
            if entry["action"] == "search_database" and entry["outcome"] == "ok"
        ]
        assert done == []

    def test_a_comparison_too(self, client, investigator):
        response = client.post(
            "/api/v1/comparisons",
            headers={**investigator, **CASE},
            params={
                **COMPARE,
                "restricted_population": 5,
                "restriction_justification": self.REASON,
            },
        )
        assert response.status_code == 400
        assert response.json()["context"]["value"] == "identified"


class TestIdentityIsVerified:
    def test_a_typed_role_opens_nothing(self, client):
        """The finding: anyone could send an auditor role and read the trail."""
        response = client.get(
            "/api/v1/audit",
            headers={"X-Analyst-Id": "someone", "X-Analyst-Roles": "oversight_auditor"},
        )
        assert response.status_code == 401
        assert response.json()["remedy"]

    def test_one_token_holds_one_set_of_roles(self, client, investigator):
        response = client.get(
            "/api/v1/audit",
            headers={**investigator, "X-Analyst-Roles": "oversight_auditor"},
        )
        assert response.status_code == 403

    def test_the_session_reports_who_is_signed_in(self, client, investigator):
        body = client.get("/api/v1/session", headers=investigator).json()
        assert body["actor_id"] == "demo-investigator"
        assert body["authorities"] == ["query"]

    def test_a_token_from_another_run_is_refused(self, client, tmp_path, monkeypatch):
        monkeypatch.setenv("VIFLAP_AUDIT_LOG", str(tmp_path / "other.jsonl"))
        other = _sign_in(TestClient(build_demonstration_app()), "demo-auditor")
        assert client.get("/api/v1/audit", headers=other).status_code == 401

    def test_only_listed_demonstration_identities_exist(self, client):
        response = client.post(
            "/api/v1/demonstration/sign-in", params={"identity": "somebody-else"}
        )
        assert response.status_code == 403


class TestSignedTokens:
    def _resolve(self, token: str, now: float = 1000.0):
        resolver = SignedIdentityResolver(KEY, now=lambda: now)
        return resolver.resolve({"authorization": f"Bearer {token}"})

    def _token(self, **changes) -> str:
        options = {
            "roles": [AnalystRole.INVESTIGATOR],
            "lifetime_seconds": 60,
            "now": 1000.0,
            **changes,
        }
        return issue_token(options.pop("key", KEY), "analyst-7", **options)

    def test_a_good_token_resolves(self):
        principal = self._resolve(self._token())
        assert principal.identifier == "analyst-7"
        assert principal.roles == {AnalystRole.INVESTIGATOR}

    @pytest.mark.parametrize(
        "changes",
        [
            {"key": b"another-key-another-key-another-"},
            {"now": 900.0},
            {"audience": "another-service"},
        ],
        ids=["wrong key", "expired", "wrong audience"],
    )
    def test_a_token_not_meant_for_us_is_refused(self, changes):
        with pytest.raises(IdentityNotVerified):
            self._resolve(self._token(**changes))

    def test_changed_roles_are_refused(self):
        header, payload, signature = self._token().split(".")
        claims = json.loads(base64.urlsafe_b64decode(payload + "=="))
        claims["roles"] = ["oversight_auditor"]
        forged = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=")
        with pytest.raises(IdentityNotVerified):
            self._resolve(f"{header}.{forged.decode()}.{signature}")

    def test_an_unsigned_token_is_refused(self):
        _, payload, _ = self._token().split(".")
        header = base64.urlsafe_b64encode(b'{"alg":"none"}').rstrip(b"=").decode()
        with pytest.raises(IdentityNotVerified):
            self._resolve(f"{header}.{payload}.")

    @pytest.mark.parametrize("token", ["", "x", "a.b.c", "é.é.é", "e30.e30.e30"])
    def test_nonsense_is_refused_rather_than_crashing(self, token):
        with pytest.raises(IdentityNotVerified):
            self._resolve(token)

    def test_a_short_key_is_refused(self):
        with pytest.raises(ValueError, match="32"):
            SignedIdentityResolver(b"short")

    def test_incompatible_roles_cannot_be_signed_into_one_person(self):
        with pytest.raises(SeparationOfDutiesViolation):
            self._resolve(
                self._token(roles=[AnalystRole.INVESTIGATOR, AnalystRole.OVERSIGHT_AUDITOR])
            )


class TestCasesAreCheckedAgainstARegister:
    def test_an_invented_reference_is_refused(self, client, investigator):
        assert _search(client, investigator, case="AA-0000-0000").status_code == 403
        response = client.post(
            "/api/v1/comparisons",
            headers={**investigator, "X-Case-Reference": "AA-0000-0000"},
            params=COMPARE,
        )
        assert response.status_code == 403
        assert response.json()["error_type"] == "CaseBindingViolation"


class TestAuthorityComesBeforeEvidence:
    def test_the_answer_does_not_reveal_who_is_enrolled(self, client, auditor):
        statuses = {
            client.post(
                "/api/v1/comparisons",
                headers={**auditor, **CASE},
                params={"incident_a": "DEMO-2026-00001", "incident_b": other},
            ).status_code
            for other in ("DEMO-2026-00002", "DEMO-2026-99999")
        }
        assert statuses == {403}
        assert _search(client, auditor, probe="DEMO-2026-99999").status_code == 403


class TestEveryRefusalIsRecorded:
    @pytest.mark.parametrize(
        ("send", "error"),
        [
            (lambda c, i, a: c.get("/api/v1/audit", headers=i), "AuthorityViolation"),
            (lambda c, i, a: _search(c, a), "AuthorityViolation"),
            (lambda c, i, a: _search(c, {}), "IdentityNotVerified"),
            (lambda c, i, a: _search(c, i, case="nonsense"), "CaseBindingViolation"),
            (lambda c, i, a: _search(c, i, case="AA-0000-0000"), "CaseBindingViolation"),
            (
                lambda c, i, a: c.post(
                    "/api/v1/comparisons",
                    headers={**i, **CASE},
                    params={"incident_a": "DEMO-2026-00001", "incident_b": "NOBODY"},
                ),
                "EntityNotFoundError",
            ),
            (
                lambda c, i, a: c.post("/api/v1/searches", headers=i, json={}),
                "InvalidRequest",
            ),
        ],
    )
    def test_exactly_once(self, client, investigator, auditor, send, error):
        before = _entries(client, auditor, limit=1)[0]["sequence"]
        assert send(client, investigator, auditor).status_code >= 400
        new = [
            e
            for e in _entries(client, auditor)
            if e["sequence"] > before and e["action"] != "read_audit"
        ]
        assert len(new) == 1
        assert error in new[0]["outcome"]

    def test_an_unknown_probe_is_recorded_once(self, client, investigator, auditor):
        assert _search(client, investigator, probe="NOBODY").status_code == 404
        assert len([e for e in _entries(client, auditor) if e["outcome"] != "ok"]) == 1

    def test_a_claimed_name_is_not_recorded_as_a_verified_one(self, client, auditor):
        client.get("/api/v1/audit", headers={"X-Analyst-Id": "pretender" * 100})
        entry = next(e for e in _entries(client, auditor) if e["outcome"] != "ok")
        assert entry["actor_id"] == "unverified"
        assert entry["parameters"]["claimed_id"].startswith("pretender")
        assert len(entry["parameters"]["claimed_id"]) <= 200

    def test_a_population_too_small_to_search_is_recorded(self, container):
        for record in list(container.incidents.list_enrolled())[1:]:
            container.incidents.delete(record.incident_id)
        container.incidents.apply()
        client = TestClient(create_app(container))
        headers = {
            "Authorization": "Bearer "
            + container.principals.issue("demo-investigator").token
        }
        assert _search(client, headers).status_code == 422
        assert container.audit.query(limit=1)[0].outcome.startswith("declined")


class TestReadingTheTrail:
    def test_reads_and_checks_are_recorded(self, client, auditor):
        _entries(client, auditor, actor_id="demo-investigator")
        client.get("/api/v1/audit/verification", headers=auditor)
        actions = [e["action"] for e in _entries(client, auditor)]
        assert actions[:3] == ["read_audit", "verify_audit", "read_audit"]

    def test_pages_reach_the_beginning(self, client, investigator, auditor):
        _search(client, investigator)
        seen, before = [], None
        while page := _entries(
            client, auditor, limit=3, **({"before": before} if before else {})
        ):
            seen += [e["sequence"] for e in page]
            before = page[-1]["sequence"]
        assert seen[-1] == 1
        assert seen == sorted(set(seen), reverse=True)

    def test_a_date_without_a_zone_is_read_as_utc(self, client, auditor):
        assert _entries(client, auditor, since="2020-01-01T00:00:00")
        assert not _entries(client, auditor, until="2020-01-01T00:00:00")


class TestASlowSearchDoesNotStopTheService:
    def test_others_are_answered_while_it_runs(self, container, monkeypatch):
        release, started = threading.Event(), threading.Event()
        original = CompareIncidents.execute

        def slow(self, *arguments):
            started.set()
            release.wait(20)
            return original(self, *arguments)

        monkeypatch.setattr(CompareIncidents, "execute", slow)
        token = container.principals.issue("demo-investigator").token
        with (
            TestClient(create_app(container)) as client,
            ThreadPoolExecutor(3) as pool,
        ):
            search = pool.submit(_search, client, {"Authorization": f"Bearer {token}"})
            try:
                assert started.wait(10)
                for path in ("/ping", "/health"):
                    answer = pool.submit(client.get, path).result(timeout=5)
                    assert answer.status_code == 200
                assert not search.done()
            finally:
                release.set()
            assert search.result(timeout=20).status_code == 200

    def test_health_does_not_reread_the_log_every_time(self, container, monkeypatch):
        reads = []
        verify = container.audit.verify
        monkeypatch.setattr(
            container.audit, "verify", lambda: reads.append(time.time()) or verify()
        )
        client = TestClient(create_app(container))
        for _ in range(5):
            assert client.get("/health").json()["audit_chain_intact"] is True
        assert len(reads) == 1
        assert client.get("/ping").json() == {"status": "ok"}
        assert len(reads) == 1


def test_a_bundle_with_no_payload_is_not_invented(container) -> None:
    """The demonstration's evidence is a labelled placeholder, never a number."""
    for record in container.incidents.list_enrolled():
        bundle = container.evidence.load(record.incident_id)
        assert isinstance(bundle, EvidenceBundle)
        assert record.metadata["demonstration"] is True
        assert all(isinstance(value, str) for value in bundle.payloads.values())
        assert bundle.validity is None


def test_a_deployment_must_say_how_callers_are_recognised(tmp_path) -> None:
    from viflap.domain.errors import ConfigurationError
    from viflap.interfaces.bootstrap import build_container

    demonstration = build_demonstration_container(tmp_path / "audit.jsonl")
    with pytest.raises(ConfigurationError, match="who is calling"):
        build_container(
            demonstration.compare._comparators,
            demonstration.compare._fusion,
            tmp_path / "other.jsonl",
        )


class TestARefusalKeepsWhoAndWhat:
    UNKNOWN = "DEMO-2026-99999"

    def _signed(self, tmp_path, roles):
        container = build_demonstration_container(tmp_path / "signed.jsonl")
        container.principals = SignedIdentityResolver(KEY)
        token = issue_token(
            KEY, "officer-7", roles=roles, lifetime_seconds=60, now=time.time()
        )
        client = TestClient(create_app(container), raise_server_exceptions=False)
        return container, client, {"Authorization": f"Bearer {token}"}

    def test_a_signed_name_with_forbidden_roles_is_named(self, tmp_path) -> None:
        roles = [AnalystRole.INVESTIGATOR, AnalystRole.OVERSIGHT_AUDITOR]
        container, client, headers = self._signed(tmp_path, roles)
        assert client.get("/api/v1/session", headers=headers).status_code == 403
        assert container.audit.query(limit=1)[0].actor_id == "officer-7"

    def test_the_case_filter_finds_a_refusal_under_that_case(
        self, client, investigator, auditor
    ) -> None:
        params = {**COMPARE, "incident_b": self.UNKNOWN}
        response = client.post(
            "/api/v1/comparisons", headers={**investigator, **CASE}, params=params
        )
        assert response.status_code == 404
        entry = _entries(client, auditor, case_reference=DEMONSTRATION_CASE)[0]
        assert entry["action"] == "refused_request"
        assert entry["case_reference"] == DEMONSTRATION_CASE
        assert entry["parameters"]["incident_b"] == self.UNKNOWN

    def test_a_case_that_was_only_claimed_is_found_and_labelled(
        self, client, investigator, auditor
    ) -> None:
        assert _search(client, investigator, case="ZP-2025-77777").status_code == 403
        entry = _entries(client, auditor, case_reference="ZP-2025-77777")[0]
        assert entry["case_reference"] == ""
        assert entry["parameters"]["claimed_case"] == "ZP-2025-77777"
        assert entry["parameters"]["probe"] == "DEMO-2026-00001"

    def test_an_authority_refusal_says_what_was_asked_for(self, client, auditor) -> None:
        client.post("/api/v1/comparisons", headers={**auditor, **CASE}, params=COMPARE)
        entry = _entries(client, auditor, actor_id="demo-auditor", limit=2)[1]
        assert entry["parameters"]["incident_a"] == COMPARE["incident_a"]
        assert entry["parameters"]["incident_b"] == COMPARE["incident_b"]

    @pytest.mark.parametrize("refusal", ["expired sign-in", "invalid field"])
    def test_a_search_refused_early_keeps_what_was_asked_as_a_claim(
        self, tmp_path, refusal
    ) -> None:
        """Neither gets as far as the search itself."""
        container, client, headers = self._signed(tmp_path, [AnalystRole.INVESTIGATOR])
        body = {
            "probe_incident_id": "DEMO-2026-00001",
            "case_reference": DEMONSTRATION_CASE,
        }
        if refusal == "invalid field":
            body["max_results"] = -1
        else:
            token = issue_token(
                KEY, "officer-7", roles=[], lifetime_seconds=-60, now=time.time()
            )
            headers = {"Authorization": f"Bearer {token}"}
        response = client.post("/api/v1/searches", headers=headers, json=body)
        assert response.status_code == (422 if refusal == "invalid field" else 401)
        (entry,) = container.audit.query(limit=1, case_reference=DEMONSTRATION_CASE)
        assert entry.action == "refused_request"
        assert entry.case_reference == "", "it was never confirmed"
        assert entry.parameters["claimed_case"] == DEMONSTRATION_CASE
        assert entry.parameters["probe"] == "DEMO-2026-00001"

    @pytest.mark.parametrize("refusal", ["expired sign-in", "invalid field"])
    def test_nobody_can_keep_their_own_refusal_out_of_the_trail(
        self, tmp_path, refusal
    ) -> None:
        """Half of a Unicode pair is valid JSON, but cannot be written as text."""
        container, client, headers = self._signed(tmp_path, [AnalystRole.INVESTIGATOR])
        extra = b', "max_results": -1' if refusal == "invalid field" else b""
        if refusal == "expired sign-in":
            token = issue_token(
                KEY, "officer-7", roles=[], lifetime_seconds=-60, now=time.time()
            )
            headers = {"Authorization": f"Bearer {token}"}
        response = client.post(
            "/api/v1/searches",
            headers={**headers, "Content-Type": "application/json"},
            content=b'{"probe_incident_id": "\\ud800", "case_reference": "x\\ud800"'
            + extra
            + b"}",
        )
        assert response.status_code == (422 if refusal == "invalid field" else 401)
        entry = container.audit.query(limit=1)[0]
        assert entry.action == "refused_request"
        assert entry.parameters["probe"] == "\\ud800"
        assert entry.parameters["claimed_case"] == "x\\ud800"
        assert container.audit.verify().is_intact

    @pytest.mark.parametrize(
        "content", [b'{"a": "\xff"}', b"[" * 200_000], ids=["not UTF-8", "too deep"]
    )
    def test_a_body_that_cannot_be_parsed_is_a_recorded_refusal(
        self, tmp_path, content
    ) -> None:
        container, client, headers = self._signed(tmp_path, [AnalystRole.INVESTIGATOR])
        headers["Content-Type"] = "application/json"
        response = client.post("/api/v1/searches", headers=headers, content=content)
        assert response.status_code == 400
        assert response.json()["error_type"] == "InvalidRequest"
        entry = container.audit.query(limit=1)[0]
        assert entry.action == "refused_request"
        assert entry.parameters["path"] == "/api/v1/searches"

    @pytest.mark.parametrize("content", [b"{", b"[1]", b'{"probe_incident_id": 7}', b""])
    def test_a_body_that_says_nothing_is_still_a_recorded_refusal(
        self, tmp_path, content
    ) -> None:
        container, client, headers = self._signed(tmp_path, [AnalystRole.INVESTIGATOR])
        headers["Content-Type"] = "application/json"
        response = client.post("/api/v1/searches", headers=headers, content=content)
        assert response.status_code == 422
        assert container.audit.query(limit=1)[0].action == "refused_request"


def test_an_auditor_can_read_past_a_malformed_entry(tmp_path) -> None:
    path = tmp_path / "audit.jsonl"
    client = TestClient(
        create_app(build_demonstration_container(path)), raise_server_exceptions=False
    )
    auditor = _sign_in(client, "demo-auditor")
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(["{}", *lines[1:]]) + "\n", encoding="utf-8")
    assert _entries(client, auditor)[-1]["action"] == "unreadable_entry"


def test_health_gives_counts_only_to_someone_signed_in(client, auditor) -> None:
    anyone = client.get("/health").json()
    assert anyone["audit_chain_intact"] is True
    assert anyone["enrolled_incidents"] is None
    assert anyone["audit_entries"] is None
    assert client.get("/health", headers=auditor).json()["enrolled_incidents"] == 6


def test_nothing_is_done_that_cannot_be_recorded(tmp_path) -> None:
    from viflap.infrastructure.audit import FileAuditLog

    path = tmp_path / "audit.jsonl"
    container = build_demonstration_container(path)
    headers = {
        "Authorization": "Bearer " + container.principals.issue("demo-investigator").token
    }
    assert _search(TestClient(create_app(container)), headers).status_code == 200

    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text("".join(lines[:2]), encoding="utf-8", newline="")
    container.audit = FileAuditLog(path)
    for use_case in (container.compare, container.search):
        use_case._audit = container.audit

    client = TestClient(create_app(container), raise_server_exceptions=False)
    assert _search(client, headers).status_code == 503
    assert client.get("/health").json()["audit_chain_intact"] is False


def test_a_cut_trail_can_still_be_investigated_after_a_restart(tmp_path) -> None:
    """The auditor needs the service most when the trail is damaged."""
    path = tmp_path / "audit.jsonl"
    build_demonstration_container(path)
    first = TestClient(create_app(build_demonstration_container(path)))
    _search(first, _sign_in(first, "demo-investigator"))
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(b"".join(lines[:-3]))
    left = path.read_bytes()

    client = TestClient(
        create_app(build_demonstration_container(path)), raise_server_exceptions=False
    )
    assert client.get("/health").json()["audit_chain_intact"] is False
    auditor = _sign_in(client, "demo-auditor")
    assert len(_entries(client, auditor)) == len(lines) - 3
    checked = client.get("/api/v1/audit/verification", headers=auditor).json()
    assert checked["is_intact"] is False
    assert _search(client, _sign_in(client, "demo-investigator")).status_code == 503
    assert client.get("/api/v1/audit").status_code == 401
    assert path.read_bytes() == left
