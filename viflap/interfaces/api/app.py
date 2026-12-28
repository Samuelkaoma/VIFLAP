"""The HTTP interface.

An application factory, not a module-level ``app``. A module-level instance
constructs its dependencies at import time, which means importing the module to
read one route opens a database connection and loads model files — and means a
test cannot substitute anything.

Routes are thin. Every one resolves a principal, parses a case reference, calls
a use case, and renders the result through :mod:`presenters`. Nothing here
computes evidence, checks authority, or decides what a result means: those are
the use case's and the domain's, and duplicating any of them at the transport
layer would create a second place for the rules to be enforced differently.

What has deliberately not been implemented
------------------------------------------
There is no endpoint accepting a live audio stream, no bulk import, and no route
returning a likelihood ratio without its prior. Those absences are the
architectural constraints of section 9.3 of the proposal, expressed as missing
functions rather than as configuration an operator could change.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping
from contextlib import suppress
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Query, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException

from viflap.application.case_binding import require_start_within_case
from viflap.application.comparison import ComparisonRequest, NoContributingStreamError
from viflap.application.ports import AuditRecord, ChainVerification
from viflap.application.search import SearchRequest
from viflap.domain.errors import (
    AuditIntegrityError,
    AuthorityViolation,
    CaseBindingViolation,
    EntityNotFoundError,
    GovernanceViolation,
    IdentityNotVerified,
    IncidentOutsideCase,
    InsufficientDataError,
    InvalidEvidenceError,
    OutputConstraintViolation,
    SeparationOfDutiesViolation,
    ViflapError,
)
from viflap.domain.governance import Authority, CaseReference, Principal
from viflap.domain.hypotheses import PriorOdds
from viflap.domain.linkage import IncidentId, IncidentPair
from viflap.infrastructure.audit import UNREADABLE_ENTRY
from viflap.interfaces.api.dependencies import (
    ApplicationContainer,
    bind_requested_case,
    get_container,
    require_case_reference,
    resolve_principal,
)
from viflap.interfaces.api.identity import DemonstrationIdentities
from viflap.interfaces.api.presenters import (
    present_comparison,
    present_search,
    present_streams,
)
from viflap.interfaces.api.schemas import (
    AuditEntryResponse,
    AuditVerificationResponse,
    ComparisonResponse,
    DemonstrationIdentityResponse,
    DemonstrationResponse,
    ErrorResponse,
    HealthResponse,
    SearchRequestBody,
    SearchResponse,
    SessionResponse,
    SignInResponse,
)

__all__ = ["create_app"]

API_DESCRIPTION = """
VIFLAP evaluates the weight of evidence that two reported incidents were
conducted by the same actor. It reports a **calibrated likelihood ratio** and
never an identification.

Reading a result
----------------
A likelihood ratio states how much more probable the observed evidence is if the
incidents share an actor than if they do not. It is **not** the probability that
they share an actor. Converting one to the other requires prior odds, which
depend on the size and composition of the population searched.

Every response carrying a likelihood ratio also carries the prior odds that
applied, the resulting posterior, and the caveats that must accompany it. That
is not a convention this API follows; the response schema has no shape that
omits them.

For a search against 100,000 enrolled incidents, a likelihood ratio of 1,000
leaves the same-source proposition at a posterior probability of about **one
percent**. A ranking is a list of things to look at, not a list of answers.

Authentication
--------------
Send `Authorization: Bearer <token>`, where the token was signed for this
service. Names and roles typed into any other header are ignored unless the
deployment was built to trust a proxy that sets them.
"""


def create_app(container: ApplicationContainer, *, debug: bool = False) -> FastAPI:
    """Build the application around an assembled container."""
    app = FastAPI(
        title="VIFLAP",
        version="1.0.0",
        description=API_DESCRIPTION,
        debug=debug,
    )
    app.state.container = container

    _install_error_handlers(app)
    _install_routes(app)
    return app


#: Written out because the framework has renamed its constant for this status.
_UNPROCESSABLE = 422

#: Longest piece of a caller's text kept in the audit trail. A refusal is easy to
#: cause, so what it writes is kept small.
_LONGEST_RECORDED = 200


async def remember_search(request: Request) -> None:
    """Keep what a search asked for, in case it is refused before it starts.

    Runs before identity and the fields are checked, so nothing here is verified.
    It is used only in the entry for a refusal, as a claim. ``async`` because the
    body is read that way, and the framework has already read it by now.
    """
    try:
        body = await request.json()
    except (ValueError, RecursionError):
        return
    if not isinstance(body, dict):
        return
    probe, case = body.get("probe_incident_id"), body.get("case_reference")
    if isinstance(probe, str):
        request.state.requested = {"probe": probe}
    if isinstance(case, str) and case:
        request.state.claimed_case = case


def record_refusal(
    request: Request,
    error_type: str,
    message: str,
    context: Mapping[str, Any],
    verified_actor: str = "",
) -> None:
    """Record a request that was refused before any use case could record it.

    A name that was never verified is kept as a claim. Writing it as the actor
    would let anyone put another person's name in the trail. A case that was never
    bound is kept as a claim for the same reason. So is what a search asked for,
    where the body could be read at all.
    """
    container = get_container(request)
    principal: Principal | None = getattr(request.state, "principal", None)
    actor = principal.identifier if principal else verified_actor
    case_reference: str = getattr(request.state, "case_reference", "")
    claimed_case: str = getattr(
        request.state, "claimed_case", request.headers.get("x-case-reference", "")
    )
    requested: dict[str, str] = getattr(request.state, "requested", {})
    parameters = {
        "method": request.method,
        "path": request.url.path,
        "message": message,
        "claimed_id": "" if actor else request.headers.get("x-analyst-id", ""),
        "claimed_case": "" if case_reference else claimed_case,
        **{
            name: request.query_params.get(name, "")
            for name in ("incident_a", "incident_b")
        },
        **requested,
        **{f"detail.{key}": value for key, value in list(context.items())[:10]},
    }
    _record_unless_damaged(
        container,
        AuditRecord(
            timestamp=container.clock.now(),
            actor_id=actor[:_LONGEST_RECORDED] or "unverified",
            actor_roles=(
                tuple(sorted(role.value for role in principal.roles)) if principal else ()
            ),
            action="refused_request",
            case_reference=case_reference,
            parameters={
                key[:_LONGEST_RECORDED]: str(value)[:_LONGEST_RECORDED]
                for key, value in parameters.items()
                if value != ""
            },
            outcome=f"refused: {error_type}",
        ),
    )


class _RememberedVerification:
    """The last check of the audit chain, repeated at most once a minute.

    Checking means reading the whole log. Doing that on every health request made
    the check slower as the log grew, and let anyone slow the service by asking.
    """

    _LIFETIME_SECONDS = 60.0

    def __init__(self, container: ApplicationContainer) -> None:
        self._container = container
        self._lock = threading.Lock()
        self._latest: tuple[float, datetime, ChainVerification] | None = None

    def get(self) -> tuple[datetime, ChainVerification]:
        with self._lock:
            now = time.monotonic()
            if self._latest is None or now - self._latest[0] > self._LIFETIME_SECONDS:
                self._latest = (
                    now,
                    self._container.clock.now(),
                    self._container.audit.verify(),
                )
            return self._latest[1], self._latest[2]


def _install_error_handlers(app: FastAPI) -> None:
    """Map domain errors to status codes, preserving their structure.

    Governance violations are 403 rather than 400: the request was
    well-formed and the system refused it, and the distinction matters to
    whoever reads the logs. An output-constraint violation is 500, because it
    means a defect in this system produced language it must not produce — that
    is not the caller's error and must not be presented as one.
    """

    def respond(
        request: Request, status_code: int, exc: ViflapError, remedy: str = ""
    ) -> JSONResponse:
        if not exc.audited:
            record_refusal(
                request,
                type(exc).__name__,
                exc.message,
                exc.context,
                verified_actor=exc.verified_actor,
            )
        streams = (
            present_streams(exc.outcomes)
            if isinstance(exc, NoContributingStreamError)
            else []
        )
        return JSONResponse(
            status_code=status_code,
            content=ErrorResponse(
                error_type=type(exc).__name__,
                message=exc.message,
                context={key: str(value) for key, value in exc.context.items()},
                remedy=remedy,
                streams=streams,
            ).model_dump(),
        )

    @app.exception_handler(ViflapError)
    def _unexpected(request: Request, exc: ViflapError) -> JSONResponse:
        return respond(request, status.HTTP_500_INTERNAL_SERVER_ERROR, exc)

    @app.exception_handler(AuditIntegrityError)
    def _audit_broken(request: Request, exc: AuditIntegrityError) -> JSONResponse:
        # Not recorded: the log is what failed. The service stops doing work it
        # cannot account for.
        exc.audited = True
        return respond(
            request,
            status.HTTP_503_SERVICE_UNAVAILABLE,
            exc,
            "The audit trail failed its check, so no work can be recorded and none "
            "is done. An auditor can still read and check the trail. Someone must "
            "investigate before the service is used again.",
        )

    @app.exception_handler(RequestValidationError)
    def _malformed(request: Request, exc: RequestValidationError) -> JSONResponse:
        problems = {
            ".".join(str(part) for part in error["loc"]): str(error["msg"])
            for error in exc.errors()
        }
        message = "the request is incomplete or malformed"
        record_refusal(request, "InvalidRequest", message, problems)
        return JSONResponse(
            status_code=_UNPROCESSABLE,
            content=ErrorResponse(
                error_type="InvalidRequest", message=message, context=problems
            ).model_dump(),
        )

    @app.exception_handler(HTTPException)
    async def _unparsable(request: Request, exc: HTTPException) -> Response:
        # What the framework raises for a body that is not UTF-8 or is nested too
        # deeply. Nothing in this service raises it.
        if exc.status_code != status.HTTP_400_BAD_REQUEST:
            return await http_exception_handler(request, exc)
        message = "the request body could not be read"
        await run_in_threadpool(record_refusal, request, "InvalidRequest", message, {})
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                error_type="InvalidRequest", message=message, context={}
            ).model_dump(),
        )

    @app.exception_handler(IdentityNotVerified)
    def _identity(request: Request, exc: IdentityNotVerified) -> JSONResponse:
        response = respond(
            request,
            status.HTTP_401_UNAUTHORIZED,
            exc,
            "Sign in again. Every operation is attributed to a person whose "
            "identity has been verified; there is no anonymous path.",
        )
        response.headers["WWW-Authenticate"] = "Bearer"
        return response

    @app.exception_handler(CaseBindingViolation)
    def _case_binding(request: Request, exc: CaseBindingViolation) -> JSONResponse:
        return respond(
            request,
            status.HTTP_403_FORBIDDEN,
            exc,
            "Supply the reference of a filed complaint, in the X-Case-Reference "
            "header or in the body of a search. "
            "Every operation on evidence is bound to a filed complaint; there is "
            "no unbound path.",
        )

    @app.exception_handler(IncidentOutsideCase)
    def _outside_case(request: Request, exc: IncidentOutsideCase) -> JSONResponse:
        return respond(
            request,
            status.HTTP_403_FORBIDDEN,
            exc,
            "Start from an incident filed under the case you name. The results may "
            "come from any case; the incident you start from may not.",
        )

    @app.exception_handler(SeparationOfDutiesViolation)
    def _separation(request: Request, exc: SeparationOfDutiesViolation) -> JSONResponse:
        return respond(
            request,
            status.HTTP_403_FORBIDDEN,
            exc,
            "This combination of roles concentrates incompatible authority. "
            "Split the work between principals.",
        )

    @app.exception_handler(AuthorityViolation)
    def _authority(request: Request, exc: AuthorityViolation) -> JSONResponse:
        return respond(
            request,
            status.HTTP_403_FORBIDDEN,
            exc,
            "Use a principal holding the authority this operation requires.",
        )

    @app.exception_handler(GovernanceViolation)
    def _governance(request: Request, exc: GovernanceViolation) -> JSONResponse:
        return respond(request, status.HTTP_403_FORBIDDEN, exc)

    @app.exception_handler(EntityNotFoundError)
    def _not_found(request: Request, exc: EntityNotFoundError) -> JSONResponse:
        return respond(request, status.HTTP_404_NOT_FOUND, exc)

    @app.exception_handler(InsufficientDataError)
    def _insufficient(request: Request, exc: InsufficientDataError) -> JSONResponse:
        return respond(
            request,
            _UNPROCESSABLE,
            exc,
            "The system declines to report a value it cannot support. This is "
            "not a failure: a result produced from insufficient data would be "
            "indistinguishable from one produced from adequate data.",
        )

    @app.exception_handler(InvalidEvidenceError)
    def _invalid(request: Request, exc: InvalidEvidenceError) -> JSONResponse:
        return respond(request, status.HTTP_400_BAD_REQUEST, exc)

    @app.exception_handler(OutputConstraintViolation)
    def _output(request: Request, exc: OutputConstraintViolation) -> JSONResponse:
        # Deliberately a server error. Text asserting identity means a defect
        # upstream formed a conclusion it had no basis to form, and returning a
        # 4xx would attribute that to the caller.
        return respond(
            request,
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            exc,
            "This is a defect in VIFLAP, not in the request. The system "
            "constructed text asserting identity and refused to emit it.",
        )


# Injected-dependency aliases, defined at module level.
#
# They must be module-level. ``from __future__ import annotations`` makes every
# annotation a string, and FastAPI resolves those strings against the *module*
# namespace when it builds each route's signature. An alias defined inside the
# route-installing function is a local, so FastAPI cannot resolve it, falls back
# to treating the parameter as an ordinary query parameter, and every request
# fails with "field required" — a failure that looks like a client error and is
# a wiring error.
Container = Annotated[ApplicationContainer, Depends(get_container)]
Caller = Annotated[Principal, Depends(resolve_principal)]
Case = Annotated[CaseReference, Depends(require_case_reference)]


def _install_routes(app: FastAPI) -> None:
    remembered = _RememberedVerification(app.state.container)

    # The one ``async`` handler. It runs on the event loop itself, so it answers
    # while every worker thread is busy with a search. All the others are plain
    # functions, which the framework runs on worker threads: as ``async`` they
    # held the loop, and one search stopped the service for everybody.
    @app.get("/ping", tags=["operations"])
    async def ping() -> dict[str, str]:
        """Whether the process is answering. Nothing more."""
        return {"status": "ok"}

    @app.get("/health", response_model=HealthResponse, tags=["operations"])
    def health(request: Request, container: Container) -> HealthResponse:
        """The facts an operator needs to trust the deployment.

        Open to anyone, because the sign-in page needs the notice. How much is held
        here is told only to someone whose identity was verified.
        """
        checked_at, verification = remembered.get()
        try:
            container.principals.resolve(request.headers)
            known = True
        except ViflapError:
            known = False
        return HealthResponse(
            status="ok",
            mode=container.deployment.mode,
            notice=container.deployment.notice,
            enrolled_incidents=container.incidents.count() if known else None,
            audit_chain_intact=verification.is_intact,
            audit_entries=verification.n_entries if known else None,
            audit_checked_at=checked_at.isoformat(),
            case_reference_format=container.case_format.description,
        )

    @app.get("/api/v1/session", response_model=SessionResponse, tags=["identity"])
    def session(caller: Caller) -> SessionResponse:
        """Who the service believes is calling, and what they may do."""
        return SessionResponse(
            actor_id=caller.identifier,
            roles=sorted(role.value for role in caller.roles),
            authorities=sorted(item.value for item in caller.authorities),
        )

    @app.post(
        "/api/v1/comparisons",
        response_model=ComparisonResponse,
        tags=["comparison"],
        summary="Compare two incidents",
    )
    def compare(
        container: Container,
        caller: Caller,
        case: Case,
        incident_a: Annotated[str, Query(min_length=1)],
        incident_b: Annotated[str, Query(min_length=1)],
        restricted_population: Annotated[int | None, Query(ge=2)] = None,
        restriction_justification: Annotated[str, Query()] = "",
    ) -> ComparisonResponse:
        """Evaluate the evidence that two incidents share an actor.

        The prior is the uniform prior over the enrolled population unless the
        caller narrows the relevant population, which requires a justification
        and is attributed to them rather than to the system.
        """
        pair = IncidentPair(
            first=IncidentId(incident_a),
            second=IncidentId(incident_b),
            authorised_by=case,
        )
        if restricted_population is not None:
            if not restriction_justification.strip():
                raise InvalidEvidenceError(
                    "restricting the relevant population changes the prior and "
                    "therefore the posterior; a justification is required and is "
                    "attributed to the person who supplied it"
                )
            prior = PriorOdds.restricted_population(
                population_size=restricted_population,
                justification=restriction_justification,
                supplied_by=caller.identifier,
            )
        else:
            prior = PriorOdds.uniform_over_database(container.incidents.count())

        # The use case checks this too. Here it comes before any evidence is read.
        require_start_within_case(container.incidents, case, pair.first, pair.second)
        first = container.evidence.load(pair.first)
        second = container.evidence.load(pair.second)
        result = container.compare.execute(
            ComparisonRequest(pair=pair, prior=prior, requested_by=caller),
            first,
            second,
        )
        return present_comparison(result)

    @app.post(
        "/api/v1/searches",
        response_model=SearchResponse,
        tags=["comparison"],
        summary="Search the enrolled population",
        dependencies=[Depends(remember_search)],
    )
    def search(
        request: Request,
        container: Container,
        caller: Caller,
        body: SearchRequestBody,
    ) -> SearchResponse:
        """Rank enrolled incidents by the evidence that they share an actor.

        The response carries a mandatory caveat naming the search size and the
        prior. Presenting the ranking without it invites the reader to treat the
        top entry as an answer, which for a large search it is usually not.
        """
        case = bind_requested_case(request, container, caller, body.case_reference)
        results = container.search.execute(
            SearchRequest(
                probe=IncidentId(body.probe_incident_id),
                case_reference=case,
                requested_by=caller,
                max_results=body.max_results,
                restricted_population=body.restricted_population,
                restriction_justification=body.restriction_justification,
            )
        )
        return present_search(results, case.value)

    @app.get(
        "/api/v1/audit",
        response_model=list[AuditEntryResponse],
        tags=["oversight"],
        summary="Read the audit trail",
    )
    def read_audit(
        container: Container,
        caller: Caller,
        case_reference: Annotated[str | None, Query()] = None,
        actor_id: Annotated[str | None, Query()] = None,
        since: Annotated[datetime | None, Query()] = None,
        until: Annotated[datetime | None, Query()] = None,
        before: Annotated[int | None, Query(ge=1)] = None,
        limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    ) -> list[AuditEntryResponse]:
        """Read audit entries, newest first.

        For the page that follows, pass the last entry's ``sequence`` as
        ``before``. A date without a time zone is read as UTC. Reading the trail
        is itself recorded, and that entry is written first. The exception is a
        damaged trail, which takes no entries but can still be read.

        Requires the audit authority, which the domain forbids combining with
        any operational role. An auditor cannot enrol, query or export, and no
        operational principal can read this.
        """
        caller.require(Authority.AUDIT)
        filters = {
            "case_reference": case_reference,
            "actor_id": actor_id,
            "since": _as_utc(since),
            "until": _as_utc(until),
        }
        _record_oversight(
            container,
            caller,
            "read_audit",
            {
                key: str(value)[:_LONGEST_RECORDED]
                for key, value in {**filters, "before": before, "limit": limit}.items()
                if value is not None
            },
        )
        entries = container.audit.query(
            case_reference=case_reference,
            actor_id=actor_id,
            since=_as_utc(since),
            until=_as_utc(until),
            limit=limit,
            before_sequence=before,
        )
        return [
            AuditEntryResponse(
                sequence=entry.sequence,
                timestamp=(
                    "" if entry.action == UNREADABLE_ENTRY else entry.timestamp.isoformat()
                ),
                actor_id=entry.actor_id,
                actor_roles=list(entry.actor_roles),
                action=entry.action,
                case_reference=entry.case_reference,
                outcome=entry.outcome,
                parameters={k: str(v) for k, v in entry.parameters.items()},
            )
            for entry in entries
        ]

    @app.get(
        "/api/v1/audit/verification",
        response_model=AuditVerificationResponse,
        tags=["oversight"],
        summary="Verify the audit chain",
    )
    def verify_audit(container: Container, caller: Caller) -> AuditVerificationResponse:
        """Recompute the audit chain from its published genesis value."""
        caller.require(Authority.AUDIT)
        _record_oversight(container, caller, "verify_audit", {})
        verification = container.audit.verify()
        return AuditVerificationResponse(
            is_intact=verification.is_intact,
            n_entries=verification.n_entries,
            first_broken_index=verification.first_broken_index,
            detail=verification.detail,
            end_checked=verification.end_checked,
        )

    sign_in = app.state.container.deployment.sign_in
    if sign_in is not None:
        _install_demonstration_routes(app, sign_in)


def _as_utc(moment: datetime | None) -> datetime | None:
    if moment is None or moment.tzinfo is not None:
        return moment
    return moment.replace(tzinfo=UTC)


def _record_oversight(
    container: ApplicationContainer,
    caller: Principal,
    action: str,
    parameters: Mapping[str, Any],
) -> None:
    """Record that the trail was read. Whoever watches is watched too."""
    _record_unless_damaged(
        container,
        AuditRecord(
            timestamp=container.clock.now(),
            actor_id=caller.identifier,
            actor_roles=tuple(sorted(role.value for role in caller.roles)),
            action=action,
            case_reference="",
            parameters=parameters,
        ),
    )


def _record_unless_damaged(container: ApplicationContainer, entry: AuditRecord) -> None:
    """Record, but carry on if the trail is damaged and takes no more entries.

    Only for what an investigation of the damage needs, and for refusals: signing
    in, reading the trail and checking it. Work on evidence uses the log directly
    and stops.
    """
    with suppress(AuditIntegrityError):
        container.audit.record(entry)


def _install_demonstration_routes(app: FastAPI, sign_in: DemonstrationIdentities) -> None:
    """Sign-in for invented people. Absent from any other deployment."""

    @app.get(
        "/api/v1/demonstration",
        response_model=DemonstrationResponse,
        tags=["demonstration"],
    )
    def describe(container: Container) -> DemonstrationResponse:
        """Who can sign in, and what to search for."""
        return DemonstrationResponse(
            notice=container.deployment.notice,
            identities=[
                DemonstrationIdentityResponse(
                    identifier=item.identifier,
                    role=item.role.value,
                    description=item.description,
                )
                for item in sign_in.IDENTITIES
            ],
            example_case_reference=container.deployment.example_case_reference,
            example_incidents=list(container.deployment.example_incidents),
        )

    @app.post(
        "/api/v1/demonstration/sign-in",
        response_model=SignInResponse,
        tags=["demonstration"],
    )
    def sign_in_as(
        container: Container, identity: Annotated[str, Query(min_length=1)]
    ) -> SignInResponse:
        """Sign in as an invented person. No password, and no protection."""
        issued = sign_in.issue(identity)
        _record_unless_damaged(
            container,
            AuditRecord(
                timestamp=container.clock.now(),
                actor_id=issued.identity.identifier,
                actor_roles=(issued.identity.role.value,),
                action="demonstration_sign_in",
                case_reference="",
            ),
        )
        return SignInResponse(
            token=issued.token,
            actor_id=issued.identity.identifier,
            role=issued.identity.role.value,
            expires_at=datetime.fromtimestamp(issued.expires_at, UTC).isoformat(),
        )
