"""What may reach a reported number, and how its absence is described.

Three defects are pinned here. A recording nobody had checked for synthetic
speech was compared as though it had passed the check. "The check could not
decide" was reported as "judged synthetic". And the fused value, unlike the
stream values it is made from, was not held to what the validation data support.
"""

from __future__ import annotations

import numpy as np
import pytest

from viflap.analysis.calibration.calibrators import LogisticCalibrator
from viflap.analysis.fusion.base import FusionObservation, FusionTrainingSet
from viflap.analysis.fusion.models import LinearLogisticFusion
from viflap.application.comparison import CompareIncidents, ComparisonRequest
from viflap.application.ports import EvidenceBundle, IncidentRecord
from viflap.domain.errors import (
    ConfigurationError,
    IncidentOutsideCase,
    ModelNotTrainedError,
)
from viflap.domain.evidence import (
    AbsenceReason,
    EvidenceStream,
    StreamAbsent,
    ValidityAssessment,
    ValidityVerdict,
)
from viflap.domain.governance import CaseReference, OutputLanguagePolicy
from viflap.domain.hypotheses import PriorOdds
from viflap.domain.linkage import IncidentId, IncidentPair
from viflap.infrastructure.audit import FileAuditLog
from viflap.infrastructure.comparators import CalibratedStreamComparator
from viflap.infrastructure.fusion_provider import FittedFusionProvider
from viflap.infrastructure.memory_repositories import InMemoryStore, InMemoryUnitOfWork
from viflap.interfaces.bootstrap import build_container

ACOUSTIC = EvidenceStream.ACOUSTIC
DEVICE = EvidenceStream.DEVICE


class ScalarComparator(CalibratedStreamComparator):
    def _score(self, first, second):
        return float(
            2.0 - abs(first.payload(self.stream) - second.payload(self.stream))
        ), {}


def _calibrator() -> LogisticCalibrator:
    gen = np.random.default_rng(5)
    labels = (gen.random(400) < 0.5).astype(int)
    scores = np.where(labels == 1, gen.normal(1.5, 1.0, 400), gen.normal(-1.5, 1.0, 400))
    return LogisticCalibrator().fit(scores, labels)


def _training(streams: list[EvidenceStream]) -> FusionTrainingSet:
    gen = np.random.default_rng(6)
    observations = []
    for index in range(400):
        same = index % 2 == 0
        observations.append(
            FusionObservation(
                {s: float(gen.normal(2.0 if same else -2.0, 1.5)) for s in streams},
                same,
                group_id=str(index),
            )
        )
    return FusionTrainingSet(observations)


def _provider(streams: list[EvidenceStream], **options) -> FittedFusionProvider:
    training = _training(streams)
    options.setdefault("stream_spreads", dict.fromkeys(streams, 0.8))
    return FittedFusionProvider.from_training(
        LinearLogisticFusion().fit(training), training, **options
    )


def _assessment(verdict: ValidityVerdict) -> ValidityAssessment:
    return ValidityAssessment(f"REC-{verdict.value}", verdict, 0.0, 2.3, "test-detector")


@pytest.fixture
def compare(tmp_path, clock, investigator, case_reference):
    streams = [ACOUSTIC, DEVICE]
    store = InMemoryStore()
    for name in ("ZP-2025-00001", "ZP-2025-00002"):
        store.incidents[name] = IncidentRecord(
            IncidentId(name), case_reference, clock.now(), "enrol-1"
        )
    use_case = CompareIncidents(
        [ScalarComparator(s, _calibrator(), f"scalar-{s.value}", 0.8) for s in streams],
        _provider(streams),
        FileAuditLog(tmp_path / "audit.jsonl"),
        clock,
        InMemoryUnitOfWork(store).incidents,
    )

    def run(
        first: ValidityVerdict | None,
        second: ValidityVerdict | None,
        case: CaseReference = case_reference,
    ):
        bundles = [
            EvidenceBundle(
                IncidentId(name),
                {ACOUSTIC: 0.0, DEVICE: 0.0},
                validity=_assessment(verdict) if verdict else None,
            )
            for name, verdict in (("ZP-2025-00001", first), ("ZP-2025-00002", second))
        ]
        return use_case.execute(
            ComparisonRequest(
                IncidentPair(bundles[0].incident_id, bundles[1].incident_id, case),
                PriorOdds.uniform_over_database(10),
                investigator,
            ),
            bundles[0],
            bundles[1],
        )

    return run


ADMITTED = ValidityVerdict.ADMITTED
EXCLUDED = ValidityVerdict.EXCLUDED
UNDECIDED = ValidityVerdict.INDETERMINATE


class TestTheValidityGateFailsClosed:
    @pytest.mark.parametrize(
        ("first", "second", "reason"),
        [
            (None, None, AbsenceReason.VALIDITY_NOT_ASSESSED),
            (ADMITTED, None, AbsenceReason.VALIDITY_NOT_ASSESSED),
            (UNDECIDED, ADMITTED, AbsenceReason.VALIDITY_UNDETERMINED),
            (UNDECIDED, None, AbsenceReason.VALIDITY_UNDETERMINED),
            (UNDECIDED, EXCLUDED, AbsenceReason.EXCLUDED_BY_VALIDITY_GATE),
            (None, EXCLUDED, AbsenceReason.EXCLUDED_BY_VALIDITY_GATE),
        ],
    )
    def test_only_two_admissions_let_acoustic_evidence_through(
        self, compare, first, second, reason
    ) -> None:
        outcome = compare(first, second).outcomes[ACOUSTIC]
        assert isinstance(outcome, StreamAbsent)
        assert outcome.reason is reason
        OutputLanguagePolicy.assert_permitted(outcome.detail)

    def test_two_admitted_recordings_are_compared(self, compare) -> None:
        assert ACOUSTIC in compare(ADMITTED, ADMITTED).contributing


class TestAnUndecidedCheckIsNotAFindingOfSynthesis:
    @pytest.mark.parametrize("verdict", [UNDECIDED, None])
    def test_the_caveat_does_not_say_judged_synthetic(self, compare, verdict) -> None:
        result = compare(verdict, ADMITTED)
        text = " ".join(result.caveats())
        assert "judged" not in text
        assert "not a finding" in text
        assert not result.acoustic_was_excluded
        for caveat in result.caveats():
            OutputLanguagePolicy.assert_permitted(caveat)

    def test_only_an_exclusion_counts_as_a_finding(self) -> None:
        assert AbsenceReason.EXCLUDED_BY_VALIDITY_GATE.is_finding
        assert not AbsenceReason.VALIDITY_UNDETERMINED.is_finding
        assert not AbsenceReason.VALIDITY_NOT_ASSESSED.is_finding


class TestTheFusedValueRespectsItsBounds:
    @pytest.mark.parametrize("streams", [[ACOUSTIC], [ACOUSTIC, DEVICE]])
    @pytest.mark.parametrize("extreme", [-60.0, 60.0])
    def test_value_and_interval_stay_inside(self, streams, extreme) -> None:
        provider = _provider(streams)
        log_lrs = dict.fromkeys(streams, extreme)
        fused = provider.fuse(log_lrs)
        lower, upper = provider.uncertainty_for(log_lrs, fused)
        bounds = provider.bounds
        assert bounds.lower_log_lr <= lower <= fused <= upper <= bounds.upper_log_lr
        # A limited value is less certain than others, never perfectly precise.
        assert upper - lower > 0.5
        # The raw output really was outside, so the clip is what is being tested.
        assert bounds.clips(provider.fuse_unbounded(log_lrs))

    def test_the_reader_is_told_the_value_was_limited(self) -> None:
        notes = _provider([ACOUSTIC]).notes_for({ACOUSTIC: 60.0})
        assert any("validation data" in note for note in notes)
        assert not _provider([ACOUSTIC]).notes_for({ACOUSTIC: 0.5})

    def test_a_provider_without_bounds_refuses_to_report(self) -> None:
        model = LinearLogisticFusion().fit(_training([ACOUSTIC]))
        with pytest.raises(ModelNotTrainedError, match="bounds"):
            FittedFusionProvider(model).fuse({ACOUSTIC: 1.0})

    def test_assumed_spread_and_correlation_are_declared(self) -> None:
        provider = _provider([ACOUSTIC, DEVICE], stream_spreads={ACOUSTIC: 0.8})
        text = " ".join(provider.notes_for({ACOUSTIC: 0.5, DEVICE: 0.5}))
        assert "assumed" in text
        assert "device" in text

    def test_the_same_comparison_gives_the_same_interval_every_time(self) -> None:
        provider = _provider([ACOUSTIC, DEVICE])
        log_lrs = {ACOUSTIC: 1.0, DEVICE: 0.5}
        fused = provider.fuse(log_lrs)
        first = provider.uncertainty_for(log_lrs, fused)
        assert provider.uncertainty_for(log_lrs, fused) == first


class TestADeploymentCannotEnrolUncheckedSpeech:
    def test_an_acoustic_extractor_needs_an_assessor(self, tmp_path) -> None:
        with pytest.raises(ConfigurationError, match="synthetic speech"):
            build_container(
                [ScalarComparator(ACOUSTIC, _calibrator(), "scalar")],
                _provider([ACOUSTIC]),
                tmp_path / "audit.jsonl",
                extractors={ACOUSTIC: lambda request: 0.0},
            )


class TestTheCaseThatAuthorisesAComparison:
    def test_a_direct_call_is_held_to_it_too(self, compare, tmp_path):
        """The rule belongs to the comparison, not only to the service around it."""
        passed = ValidityVerdict.ADMITTED
        with pytest.raises(IncidentOutsideCase):
            compare(passed, passed, case=CaseReference.parse("ZP-2025-09999"))
        entry = (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()[-1]
        assert "refused: neither incident is of this case" in entry
