"""An operation starts from an incident of the case it names.

A search exists to link separate complaints, so it has to reach incidents of every
case. What it may not do is start from someone else's. Otherwise any filed
complaint opens a search about any incident, and the case in the trail says
nothing about why the search was made.
"""

from __future__ import annotations

from viflap.application.ports import IncidentRepository
from viflap.domain.errors import IncidentOutsideCase
from viflap.domain.governance import CaseReference
from viflap.domain.linkage import IncidentId

__all__ = ["require_start_within_case"]


def require_start_within_case(
    incidents: IncidentRepository, case: CaseReference, *starts: IncidentId
) -> None:
    """Refuse unless one of ``starts`` was filed under ``case``.

    An incident that is not enrolled is left for the caller to report as missing.
    The refusal does not say which case the incident belongs to.

    Raises
    ------
    IncidentOutsideCase
    """
    known = [start for start in starts if incidents.exists(start)]
    if known and all(incidents.get(start).case_reference != case for start in known):
        raise IncidentOutsideCase(
            "no incident this request starts from was filed under the case it names",
            value=", ".join(start.value for start in known),
        )
