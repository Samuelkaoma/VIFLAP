"""Dependency wiring and request authentication.

The container is built once at application startup and injected into handlers.
Handlers therefore construct nothing and reach for no globals, which is what
makes them testable against an in-memory container without a database, a model
file or a network.

On identity
-----------
A :class:`PrincipalResolver` turns a request into a
:class:`~viflap.domain.governance.Principal`. The one to use is
:class:`~viflap.interfaces.api.identity.SignedIdentityResolver`, which accepts
only a token signed by whoever holds the key.

:class:`HeaderPrincipalResolver` believes whatever the caller typed. It is never
chosen by default: a deployment has to ask for it by name, and is only sound
behind a proxy that sets the headers and strips any the client sent.

The domain's separation of duties is enforced against whatever principal is
resolved, so it is exactly as strong as this step.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Protocol, cast

from fastapi import Depends, Request

from viflap.application.comparison import CompareIncidents
from viflap.application.ingestion import IngestIncident
from viflap.application.ports import (
    AuditSink,
    CaseRegister,
    Clock,
    EvidenceRepository,
    IncidentRepository,
)
from viflap.application.search import SearchDatabase
from viflap.domain.errors import AuthorityViolation, CaseBindingViolation
from viflap.domain.governance import (
    DEFAULT_CASE_REFERENCE_FORMAT,
    AnalystRole,
    Authority,
    CaseReference,
    CaseReferenceFormat,
    Principal,
)
from viflap.infrastructure.memory_repositories import EnrolledCaseRegister
from viflap.interfaces.api.identity import DemonstrationIdentities

__all__ = [
    "ApplicationContainer",
    "Deployment",
    "HeaderPrincipalResolver",
    "PrincipalResolver",
    "get_container",
    "resolve_principal",
]


class PrincipalResolver(Protocol):
    """Turns request headers into a principal, or refuses."""

    def resolve(self, headers: Mapping[str, str]) -> Principal: ...


class HeaderPrincipalResolver:
    """Resolves a principal from ``X-Analyst-Id`` and ``X-Analyst-Roles``.

    For development and for deployment behind an authenticating proxy that sets
    these headers and strips any the client supplied. It performs no
    verification whatever, and a deployment that exposes this service directly
    has no access control at all.

    It does still enforce separation of duties, because
    :class:`~viflap.domain.governance.Principal` cannot be constructed with an
    incompatible role combination — so even an unverified claim cannot assert a
    combination the architecture forbids.
    """

    def __init__(self, allowed_roles: Sequence[AnalystRole] | None = None) -> None:
        self._allowed = frozenset(allowed_roles or list(AnalystRole))

    def resolve(self, headers: Mapping[str, str]) -> Principal:
        actor_id = headers.get("x-analyst-id")
        roles = headers.get("x-analyst-roles")
        if not actor_id or not actor_id.strip():
            raise AuthorityViolation(
                "no analyst identity was supplied; every operation on evidence "
                "is attributed to a person and there is no anonymous path"
            )
        if not roles or not roles.strip():
            raise AuthorityViolation(
                "no roles were supplied for this analyst", actor_id=actor_id
            )

        parsed: set[AnalystRole] = set()
        for token in roles.split(","):
            name = token.strip().lower()
            if not name:
                continue
            try:
                role = AnalystRole(name)
            except ValueError as exc:
                raise AuthorityViolation(
                    "unknown analyst role",
                    role=name,
                    known=sorted(item.value for item in AnalystRole),
                ) from exc
            if role not in self._allowed:
                raise AuthorityViolation(
                    "this role is not enabled in this deployment", role=name
                )
            parsed.add(role)

        # Principal's constructor applies the separation-of-duties rules, so an
        # incompatible combination is rejected here rather than at the point of
        # use — before any evidence is touched.
        return Principal(identifier=actor_id.strip(), roles=frozenset(parsed))


@dataclass(frozen=True)
class Deployment:
    """What this running copy is, in words a user is shown on every screen."""

    mode: str = "operational"
    notice: str = ""
    sign_in: DemonstrationIdentities | None = None
    """Set only where anyone may sign in as an invented person."""

    example_case_reference: str = ""
    example_incidents: tuple[str, ...] = ()


@dataclass
class ApplicationContainer:
    """Everything the API needs, assembled once at startup."""

    compare: CompareIncidents
    search: SearchDatabase
    ingest: IngestIncident | None
    incidents: IncidentRepository
    evidence: EvidenceRepository
    audit: AuditSink
    clock: Clock
    principals: PrincipalResolver
    case_format: CaseReferenceFormat = DEFAULT_CASE_REFERENCE_FORMAT
    cases: CaseRegister | None = None
    deployment: Deployment = field(default_factory=Deployment)

    def __post_init__(self) -> None:
        if self.cases is None:
            self.cases = EnrolledCaseRegister(self.incidents)

    def bind_case(self, principal: Principal, raw: str | None) -> CaseReference:
        """The filed complaint this caller is acting under, or a refusal.

        Authority comes first, so that someone who may not search learns nothing
        about which complaints or incidents exist.

        It checks that the complaint exists, and not that it has anything to do with
        the incidents then asked for. Whoever may search can search every incident
        under any filed complaint, and the trail shows which one they named.
        """
        principal.require(Authority.QUERY)
        reference = CaseReference.parse(raw, self.case_format)
        if self.cases is None or not self.cases.contains(reference):
            raise CaseBindingViolation(
                "no filed complaint with this reference is known to this deployment",
                value=reference.value,
            )
        return reference


def get_container(request: Request) -> ApplicationContainer:
    """Retrieve the container from application state."""
    container = getattr(request.app.state, "container", None)
    if container is None:  # pragma: no cover - startup misconfiguration
        raise RuntimeError(
            "the application container was not installed; build the app with "
            "create_app(container=...)"
        )
    # ``app.state`` is untyped, so what comes back is Any. The None check
    # above is what actually establishes the type; the cast records it.
    return cast(ApplicationContainer, container)


def resolve_principal(
    request: Request,
    container: Annotated[ApplicationContainer, Depends(get_container)],
) -> Principal:
    """Resolve the calling principal, or refuse."""
    principal = container.principals.resolve(request.headers)
    # Kept for the refusal log, which must tell a verified name from a claimed one.
    request.state.principal = principal
    return principal


def require_case_reference(
    request: Request,
    container: Annotated[ApplicationContainer, Depends(get_container)],
    principal: Annotated[Principal, Depends(resolve_principal)],
) -> CaseReference:
    """Require a filed complaint's reference on the request.

    Applied as a dependency rather than checked inside handlers. A handler that
    forgot the check would still work; a handler missing this dependency does
    not receive the parameter it needs, so the omission is a failure at import
    rather than a governance gap discovered later.
    """
    return bind_requested_case(
        request, container, principal, request.headers.get("x-case-reference")
    )


def bind_requested_case(
    request: Request,
    container: ApplicationContainer,
    principal: Principal,
    raw: str | None,
) -> CaseReference:
    """Bind the case, and keep it with the request for the refusal log.

    Before it is bound it is only what the caller claims, and is kept as that.
    """
    request.state.claimed_case = raw or ""
    reference = container.bind_case(principal, raw)
    request.state.case_reference = reference.value
    return reference
