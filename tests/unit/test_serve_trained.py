"""The trained server must not flatter itself, and must check what it enrols."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.experiment import DegradedRecording
from scripts.serve_trained import (
    NOTICE,
    build_parser,
    choose_enrolled,
    detector_speakers,
    enrol,
    fit_fusion,
    require_unseen,
)
from viflap.analysis.calibration.calibrators import LogisticCalibrator
from viflap.domain.errors import (
    ConfigurationError,
    InsufficientDataError,
    InvalidEvidenceError,
)
from viflap.domain.evidence import EvidenceStream, ValidityAssessment, ValidityVerdict
from viflap.domain.linkage import IncidentId
from viflap.interfaces.bootstrap import build_demonstration_container


def _plans(*speakers: str) -> list[SimpleNamespace]:
    return [SimpleNamespace(speaker_id=speaker) for speaker in speakers]


class TestTheModelHasNotHeardTheseSpeakers:
    def test_a_model_that_lists_no_training_speakers_is_refused(self) -> None:
        """The old default, models/acoustic.npz, is one of these."""
        system = SimpleNamespace(training_speakers=frozenset())
        with pytest.raises(ConfigurationError, match="speakers"):
            require_unseen(system, _plans("1"), _plans("2"))

    @pytest.mark.parametrize("heard", ["1", "2"])
    def test_a_model_trained_on_a_served_speaker_is_refused(self, heard) -> None:
        system = SimpleNamespace(training_speakers=frozenset({heard, "9"}))
        with pytest.raises(InvalidEvidenceError, match="leakage"):
            require_unseen(system, _plans("1"), _plans("2"))

    def test_a_disjoint_model_is_accepted(self) -> None:
        system = SimpleNamespace(training_speakers=frozenset({"9"}))
        require_unseen(system, _plans("1"), _plans("2"))

    def test_the_defaults_name_the_pinned_model_and_both_corpora(self) -> None:
        arguments = build_parser().parse_args([])
        assert arguments.model.name == "acoustic_pinned.npz"
        assert len(arguments.corpus) == 2


class TestTheDetectorHasNotHeardThemEither:
    def test_its_training_speakers_are_not_enrolled(self) -> None:
        chosen = choose_enrolled(_plans("1", "2", "2", "3"), frozenset({"2"}), 5)
        assert [plan.speaker_id for plan in chosen] == ["1", "3"]

    def test_a_report_about_another_detector_is_refused(self, tmp_path) -> None:
        report = tmp_path / "report.json"
        report.write_text(json.dumps({"detector_id": "x", "train_speakers": ["2"]}))
        assert detector_speakers(report, "x") == {"2"}
        with pytest.raises(ConfigurationError, match="detector"):
            detector_speakers(report, "y")


class TestEveryRecordingIsChecked:
    def test_the_verdict_is_stored_with_the_evidence(self, tmp_path) -> None:
        class Gate:
            def assess(self, recording_id, signal, sample_rate):
                verdict = (
                    ValidityVerdict.ADMITTED
                    if recording_id == "r0"
                    else ValidityVerdict.INDETERMINATE
                )
                return ValidityAssessment(recording_id, verdict, 0.0, 2.3, "gate")

        container = build_demonstration_container(tmp_path / "audit.jsonl")
        recordings = [
            DegradedRecording(np.zeros(8), 8000, "1", "s", f"r{i}", "c", "m")
            for i in range(2)
        ]
        ids = enrol(container, [(r, object()) for r in recordings], Gate(), "ZP-2025-01847")
        verdicts = [
            container.evidence.load(record.incident_id).validity.verdict
            for record in container.incidents.list_enrolled()
            if record.incident_id.value in ids
        ]
        assert verdicts == [ValidityVerdict.ADMITTED, ValidityVerdict.INDETERMINATE]

    def test_one_that_cannot_be_checked_is_enrolled_unchecked(self, tmp_path) -> None:
        """Its voice evidence is then withheld. The server must still start."""

        class Gate:
            def assess(self, recording_id, signal, sample_rate):
                raise InsufficientDataError("too little speech")

        container = build_demonstration_container(tmp_path / "audit.jsonl")
        recording = DegradedRecording(np.zeros(8), 8000, "1", "s", "r0", "c", "m")
        (only,) = enrol(container, [(recording, object())], Gate(), "ZP-2025-01847")
        assert container.evidence.load(IncidentId(only)).validity is None


def test_the_notice_says_what_the_synthetic_speech_check_was_not_tested_on() -> None:
    assert "voice cloning" in NOTICE
    assert "not been tested" in NOTICE


def test_the_fused_value_is_held_to_what_the_comparisons_support() -> None:
    gen = np.random.default_rng(1)
    labels = np.repeat([1, 0], 200)
    scores = gen.normal(np.where(labels == 1, 2.0, -2.0), 1.0)
    calibrator = LogisticCalibrator().fit(scores, labels)
    trials = SimpleNamespace(
        scores=scores, labels=labels, speakers=tuple(str(i % 40) for i in range(400))
    )
    provider = fit_fusion(calibrator, trials)
    assert provider.fuse({EvidenceStream.ACOUSTIC: 500.0}) == provider.bounds.upper_log_lr
