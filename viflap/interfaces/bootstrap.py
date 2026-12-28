"""Assembling a runnable deployment.

Composition root: the one place that knows about every layer at once. Everything
else receives what it needs and constructs nothing, which is what keeps the
dependency arrows pointing inward.

Two assemblies are offered, and the distinction between them is enforced rather
than documented.

:func:`build_demonstration_container` builds a system with **untrained**
calibrators. It exists so the API, the governance constraints and the interface
can be exercised without model files. Every comparison it performs returns
*absence* for every stream, because an unfitted calibrator refuses to produce a
likelihood ratio. That is the designed behaviour: a demonstration deployment
cannot be mistaken for an operational one, because it produces no evidence at
all rather than plausible-looking numbers.

:func:`build_container` requires trained artefacts and refuses to start without
them.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from viflap.application.comparison import CompareIncidents
from viflap.application.ingestion import IngestIncident
from viflap.application.ports import (
    AuditRecord,
    CaseRegister,
    EvidenceBundle,
    IncidentRecord,
    StreamComparator,
    ValidityAssessor,
)
from viflap.application.search import SearchDatabase
from viflap.domain.errors import AuditIntegrityError, ConfigurationError
from viflap.domain.evidence import EvidenceStream
from viflap.domain.governance import CaseReference
from viflap.domain.linkage import IncidentId
from viflap.infrastructure.audit import FileAuditLog
from viflap.infrastructure.clock import SystemClock
from viflap.infrastructure.fusion_provider import FittedFusionProvider
from viflap.infrastructure.memory_repositories import InMemoryStore, InMemoryUnitOfWork
from viflap.interfaces.api.dependencies import (
    ApplicationContainer,
    Deployment,
    PrincipalResolver,
)
from viflap.interfaces.api.identity import DemonstrationIdentities

if TYPE_CHECKING:
    from fastapi import FastAPI

__all__ = [
    "DEMONSTRATION_CASE",
    "build_container",
    "build_demonstration_app",
    "build_demonstration_container",
]

#: Two invented complaints. The incidents are divided between them, so that a search
#: from the first shows what searching is for: links between separate complaints.
DEMONSTRATION_CASE = "DEMO-2026-0001"
DEMONSTRATION_OTHER_CASE = "DEMO-2026-0002"

DEMONSTRATION_NOTICE = (
    "Demonstration. The incidents are invented and no trained models are loaded, "
    "so every comparison is declined and no evidence values are shown. Sign-in "
    "needs no password and protects nothing."
)

#: Invented incidents. The words are all there is: no recording, transcript or
#: transaction stands behind them.
DEMONSTRATION_INCIDENTS = (
    "Caller said a relative was in hospital and needed money",
    "Caller asked for a mobile money PIN to reverse a payment",
    "Caller offered a prize and asked for a release fee",
    "Caller said a parcel was held and a fee was due",
    "Caller posed as a bank and asked for a one-time code",
    "Caller said a payment was sent by mistake and wanted it back",
)

#: Where the demonstration writes its audit chain unless VIFLAP_AUDIT_LOG says
#: otherwise. The container image sets it to a path on the mounted volume.
DEFAULT_DEMONSTRATION_AUDIT_LOG = "data/audit/demonstration.jsonl"


def build_container(
    comparators: Sequence[StreamComparator],
    fusion: FittedFusionProvider,
    audit_path: Path | str,
    extractors: Mapping[EvidenceStream, object] | None = None,
    store: InMemoryStore | None = None,
    validity_assessor: ValidityAssessor | None = None,
    principals: PrincipalResolver | None = None,
    cases: CaseRegister | None = None,
    deployment: Deployment | None = None,
    audit_head_path: Path | str | None = None,
) -> ApplicationContainer:
    """Assemble a container from trained components.

    Raises
    ------
    ConfigurationError
        If no comparator is supplied. A deployment with no evidence streams
        would start, accept queries, and decline every one — which looks like a
        data problem and is a configuration problem, so it fails at startup
        instead. Likewise if acoustic evidence would be enrolled with nothing to
        check the recordings for synthetic speech: every comparison would
        withhold it, and nobody would learn why until the first query.

        Likewise if nobody said how callers are recognised. There is no default,
        because the only thing to default to is believing whatever they type.
    """
    if not comparators:
        raise ConfigurationError(
            "no stream comparators were supplied; the deployment would accept "
            "queries and decline every one"
        )

    gated = [stream.value for stream in extractors or {} if stream.is_gated_by_validity]
    if gated and validity_assessor is None:
        raise ConfigurationError(
            "acoustic evidence would be enrolled with nothing to check recordings "
            "for synthetic speech; supply a validity assessor",
            streams=gated,
        )

    if principals is None:
        raise ConfigurationError(
            "no way of establishing who is calling was supplied; pass a "
            "SignedIdentityResolver"
        )

    unit_of_work = InMemoryUnitOfWork(store)
    audit = FileAuditLog(audit_path, audit_head_path)
    clock = SystemClock()

    compare = CompareIncidents(
        comparators=list(comparators),
        fusion=fusion,
        audit=audit,
        clock=clock,
        incidents=unit_of_work.incidents,
    )
    search = SearchDatabase(
        comparison=compare,
        incidents=unit_of_work.incidents,
        evidence=unit_of_work.evidence,
        audit=audit,
        clock=clock,
    )
    ingest = (
        IngestIncident(
            extractors=dict(extractors or {}),
            unit_of_work=unit_of_work,
            audit=audit,
            clock=clock,
            validity_assessor=validity_assessor,
        )
        if extractors is not None
        else None
    )

    return ApplicationContainer(
        compare=compare,
        search=search,
        ingest=ingest,
        incidents=unit_of_work.incidents,
        evidence=unit_of_work.evidence,
        audit=audit,
        clock=clock,
        principals=principals,
        cases=cases,
        deployment=deployment or Deployment(),
    )


def build_demonstration_container(
    audit_path: Path | str, audit_head_path: Path | str | None = None
) -> ApplicationContainer:
    """Assemble a container with untrained models, for interface work only.

    Produces a system that runs and answers, and whose every answer is an
    absence. This is deliberate. The alternative — seeding it with a plausible
    calibration so the demonstration produces numbers — would create a
    deployment whose output is indistinguishable in form from an operational
    one and meaningless in content, and someone would eventually screenshot it.
    """
    from viflap.analysis.calibration.calibrators import LogisticCalibrator
    from viflap.analysis.fusion.models import LinearLogisticFusion
    from viflap.infrastructure.comparators import CalibratedStreamComparator

    class _UnfittedComparator(CalibratedStreamComparator):
        def _score(
            self, first: EvidenceBundle, second: EvidenceBundle
        ) -> tuple[float, Mapping[str, float]]:  # pragma: no cover - never reached
            raise AssertionError("an unfitted comparator must refuse before scoring")

    comparators = [
        _UnfittedComparator(stream, LogisticCalibrator(), f"demonstration-{stream.value}")
        for stream in EvidenceStream.ordered()
    ]

    class _UnfittedFusion(FittedFusionProvider):
        def supports_pattern(self, pattern: object) -> bool:
            return bool(pattern)

    fusion = _UnfittedFusion(LinearLogisticFusion())
    identities = DemonstrationIdentities()
    container = build_container(
        comparators,
        fusion,
        audit_path,
        store=_demonstration_store(),
        principals=identities,
        audit_head_path=audit_head_path,
        deployment=Deployment(
            mode="demonstration",
            notice=DEMONSTRATION_NOTICE,
            sign_in=identities,
            example_case_reference=DEMONSTRATION_CASE,
            example_incidents=tuple(
                _demonstration_id(index)
                for index in range(len(DEMONSTRATION_INCIDENTS) // 2)
            ),
        ),
    )
    # A damaged trail takes no entries. Start anyway, so an auditor can read and
    # check it: every operation on evidence will refuse.
    with suppress(AuditIntegrityError):
        container.audit.record(
            AuditRecord(
                timestamp=container.clock.now(),
                actor_id="demonstration",
                actor_roles=(),
                action="load_demonstration",
                case_reference=DEMONSTRATION_CASE,
                parameters={"incidents": len(DEMONSTRATION_INCIDENTS)},
            )
        )
    return container


def _demonstration_id(index: int) -> str:
    return f"DEMO-2026-{index + 1:05d}"


def _demonstration_store() -> InMemoryStore:
    """Invented incidents, so there is something to search.

    Each stream holds a label rather than data. The labels are never scored,
    because something refuses first: for voice, that no synthetic-speech check was
    run, and for the others, that no model is trained. They are there so that each
    stream reports that true reason and not a lack of data.
    """
    store = InMemoryStore()
    now = SystemClock().now()
    half = len(DEMONSTRATION_INCIDENTS) // 2
    for index, description in enumerate(DEMONSTRATION_INCIDENTS):
        incident_id = IncidentId(_demonstration_id(index))
        metadata = {"demonstration": True, "description": description}
        store.incidents[incident_id.value] = IncidentRecord(
            incident_id=incident_id,
            case_reference=CaseReference(
                DEMONSTRATION_CASE if index < half else DEMONSTRATION_OTHER_CASE
            ),
            enrolled_at=now,
            enrolled_by="demonstration",
            metadata=metadata,
        )
        store.evidence[incident_id.value] = EvidenceBundle(
            incident_id=incident_id,
            payloads=dict.fromkeys(EvidenceStream.ordered(), "placeholder, not data"),
            validity=None,
            metadata=metadata,
        )
    return store


def build_demonstration_app() -> FastAPI:
    """The demonstration as an ASGI application, for ``uvicorn --factory``.

    uvicorn calls a factory with no arguments and serves what it returns, so
    this takes the audit path from ``VIFLAP_AUDIT_LOG``, and the path of the
    record of where it ends from ``VIFLAP_AUDIT_HEAD``, and wraps the
    container in the API. Pointing uvicorn at
    :func:`build_demonstration_container` directly cannot work: it needs an
    audit path and returns a container, not an application.
    """
    from viflap.interfaces.api.app import create_app

    audit_path = os.environ.get("VIFLAP_AUDIT_LOG", DEFAULT_DEMONSTRATION_AUDIT_LOG)
    head_path = os.environ.get("VIFLAP_AUDIT_HEAD") or None
    return create_app(build_demonstration_container(audit_path, head_path))
