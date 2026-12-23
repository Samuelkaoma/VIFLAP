"""Serve the API backed by trained artefacts, so the interface shows real output.

``build_demonstration_container`` returns absence for every stream by design, so
an interface pointed at it shows no values and only half of it can be judged. This
script assembles the other kind of container: a real acoustic comparator, a
calibrator fitted on development speakers, a fitted fusion model, and a
population of incidents enrolled from evaluation recordings.

What is real here and what is not
---------------------------------
Real: the acoustic likelihood ratios. They come from the trained i-vector/PLDA
system, through a calibrator fitted on speakers it never saw, applied to
recordings from speakers neither of them saw. That is checked at startup, not
assumed: the model must list its training speakers, and none of them may appear
among the development or enrolled ones.

Real: the synthetic-speech check. Every enrolled recording passes through the
trained detector first, and none of its training speakers are enrolled. It is a
weak detector. Its mean equal error rate is 29% on kinds of synthesis left out of
its training, and all of those were signal-processing vocoders. It has not been
tested on neural voice cloning. How many synthetic recordings pass at the
thresholds used here has not been measured either.

A proxy: the material. It is read English passed through a model of a telephone
channel, not telephone calls in a Zambian language.

Not real: the incidents. A LibriSpeech reader is not a fraud suspect, and the
case references are fabricated identifiers for recordings. Nothing here supports
a claim about any person, and the enrolled population is a corpus partition
wearing incident numbers so that the interface has something structural to
render.

Not present: the other four streams. This corpus carries no transcripts,
timings, transactions or handset identifiers, and no calibrated model is
deployed for any of them. They are registered anyway, as comparators with no
fitted calibration, so that each reports its own absence with a reason instead
of vanishing from the result.

That distinction is the whole point of registering them. A stream that is simply
missing from the payload is indexed identically to one that was never attempted,
and an interface cannot tell the reader which happened. It also means the
interface is exercised on the case it will actually meet — one stream carrying
evidence and four explaining themselves — rather than on a result where every
stream happens to be present.

Startup loads, degrades and embeds about a thousand recordings before the port
opens. It needs about 4 GB of free memory and can take a long time.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from scripts.corpus import materialise, scan_corpora, split_by_speaker
from scripts.experiment import build_trials, degrade_many, embed_many
from viflap.analysis.calibration.calibrators import LogisticCalibrator, as_reported
from viflap.analysis.channel.degradation import DegradationCondition
from viflap.analysis.fusion.base import FusionObservation, FusionTrainingSet
from viflap.analysis.fusion.models import LinearLogisticFusion
from viflap.analysis.speaker.pipeline import SpeakerComparisonSystem
from viflap.analysis.spoof.countermeasure import SpoofingCountermeasure
from viflap.analysis.spoof.gate import ValidityGate
from viflap.application.ports import AuditRecord, EvidenceBundle, IncidentRecord
from viflap.domain.errors import (
    AuditIntegrityError,
    ConfigurationError,
    InsufficientDataError,
)
from viflap.domain.evidence import EvidenceStream, ValidityAssessment
from viflap.domain.governance import CaseReference
from viflap.domain.linkage import IncidentId
from viflap.evaluation.splits import verify_disjoint
from viflap.infrastructure.comparators import (
    AcousticStreamComparator,
    CalibratedStreamComparator,
)
from viflap.infrastructure.fusion_provider import FittedFusionProvider
from viflap.infrastructure.memory_repositories import InMemoryStore
from viflap.interfaces.api.dependencies import Deployment
from viflap.interfaces.api.identity import DemonstrationIdentities
from viflap.interfaces.bootstrap import build_container

NOTICE = (
    "Research prototype. The incidents are invented and the recordings are public "
    "readings in English, passed through a simulated telephone channel. Only the "
    "acoustic stream has a trained model. The synthetic-speech check is weak, and has "
    "not been tested on neural voice cloning. Sign-in needs no password and protects "
    "nothing. Nothing here is evidence about any person."
)

#: The channel every enrolled recording is passed through. One condition, not a
#: mixture: the enrolled population must be comparable with itself, and mixing
#: channels within a database silently makes some pairs easier than others.
SERVING_CONDITION = DegradationCondition(bitrate_kbps=12.20)


def require_unseen(system, *partitions) -> None:
    """Refuse a model that was trained on anyone it is about to be judged on.

    A model scores voices it was trained on better than voices it has never
    heard, so the values shown would be stronger than the system can produce.
    """
    if not system.training_speakers:
        raise ConfigurationError(
            "this model file does not list its training speakers, so nothing can "
            "show that the enrolled ones are new to it; use a model that lists them"
        )
    for partition in partitions:
        verify_disjoint(
            sorted(system.training_speakers),
            sorted({plan.speaker_id for plan in partition}),
        )


def detector_speakers(report: Path, detector_id: str) -> frozenset[str]:
    """Who the synthetic-speech detector was trained on, from its own report."""
    contents = json.loads(report.read_text(encoding="utf-8"))
    if contents.get("detector_id") != detector_id:
        raise ConfigurationError(
            "this report describes another detector, so its list of training "
            "speakers does not apply",
            report=str(report),
        )
    return frozenset(contents["train_speakers"])


def choose_enrolled(evaluation, heard_by_detector: AbstractSet[str], limit: int) -> list:
    """Evaluation recordings of speakers the detector has not heard either."""
    unheard = [plan for plan in evaluation if plan.speaker_id not in heard_by_detector]
    return unheard[:limit]


def _residual_spread(calibrator: LogisticCalibrator, trials) -> float:
    """Spread of calibrated log-LRs within a class, in nats.

    Sets the width of the interval the interface displays. Measured rather than
    assumed: a fixed half-width would state a precision nobody established, and
    the comparator's contract treats zero as "never measured" and falls back to
    something deliberately wide.
    """
    calibrated = as_reported(calibrator, trials.scores)
    same = calibrated[trials.labels == 1]
    different = calibrated[trials.labels == 0]
    spreads = [float(np.std(part)) for part in (same, different) if part.size > 1]
    return float(np.mean(spreads)) if spreads else 0.0


def prepare(
    corpus: Sequence[Path],
    model_path: Path,
    heard_by_detector: AbstractSet[str],
    *,
    n_enrolled: int,
    workers: int | None,
) -> tuple[SpeakerComparisonSystem, LogisticCalibrator, float, list, list]:
    """Train-free preparation: degrade, embed, fit the calibrator and fusion."""
    system = SpeakerComparisonSystem.load(model_path)
    # Split on plans and read only the development and evaluation audio. The
    # training partition is never touched here, and materialising it would cost
    # gigabytes this process has no use for.
    split = split_by_speaker(scan_corpora(corpus))
    require_unseen(system, split.development, split.evaluation)

    development = materialise(split.development)
    evaluation = materialise(
        choose_enrolled(split.evaluation, heard_by_detector, n_enrolled)
    )

    print(
        f"degrading {len(development) + len(evaluation)} recordings through "
        f"{SERVING_CONDITION.label}",
        flush=True,
    )
    degraded_dev = degrade_many(development, [SERVING_CONDITION], workers=workers)
    degraded_eval = degrade_many(evaluation, [SERVING_CONDITION], workers=workers)

    print("embedding", flush=True)
    dev_embedded, _ = embed_many(degraded_dev, model_path, workers=workers)
    eval_embedded, refused = embed_many(degraded_eval, model_path, workers=workers)
    print(
        f"  {len(eval_embedded)} enrolled, {len(refused)} refused by the front-end",
        flush=True,
    )

    dev_trials = build_trials(dev_embedded, system, seed=11)
    calibrator = LogisticCalibrator().fit(dev_trials.scores, dev_trials.labels)
    spread = _residual_spread(calibrator, dev_trials)
    print(
        f"  calibrator fitted on {dev_trials.n_speakers} development speakers "
        f"({dev_trials.n_same_source} same-source, "
        f"{dev_trials.n_different_source} different-source trials); "
        f"residual spread {spread:.2f} nats",
        flush=True,
    )
    return system, calibrator, spread, dev_trials, eval_embedded


def fit_fusion(calibrator: LogisticCalibrator, dev_trials) -> FittedFusionProvider:
    """Fit the fusion model on development comparisons.

    Only the acoustic stream is present, so what is fitted is the single-stream
    case: an affine map from one calibrated log-LR to the fused value. That is
    the honest thing to fit against this corpus. It is not a demonstration of
    the dependence correction, which needs several streams and is hypothesis H5's
    business rather than H1's.
    """
    calibrated = as_reported(calibrator, dev_trials.scores)
    observations = [
        FusionObservation(
            log_lrs={EvidenceStream.ACOUSTIC: float(value)},
            is_same_source=bool(label == 1),
            group_id=speaker,
        )
        for value, label, speaker in zip(
            calibrated, dev_trials.labels, dev_trials.speakers, strict=True
        )
    ]
    training = FusionTrainingSet(observations)
    return FittedFusionProvider.from_training(
        LinearLogisticFusion().fit(training),
        training,
        stream_spreads={EvidenceStream.ACOUSTIC: _spread_of(calibrated, dev_trials)},
    )


def _spread_of(calibrated, trials) -> float:
    same = calibrated[trials.labels == 1]
    different = calibrated[trials.labels == 0]
    parts = [float(np.std(p)) for p in (same, different) if p.size > 1]
    return float(np.mean(parts)) if parts else 0.0


class _UndeployedComparator(CalibratedStreamComparator):
    """A stream with no calibrated model, which therefore reports absence.

    The base class already refuses before scoring when its calibrator is not
    fitted, so ``_score`` is unreachable. It is overridden to assert rather than
    to return something, because a subclass that quietly produced a number here
    would be the exact failure the calibration boundary exists to prevent.
    """

    def _score(self, first, second):
        raise AssertionError("an unfitted comparator must refuse before scoring")


def undeployed_comparators() -> list[CalibratedStreamComparator]:
    """One comparator per stream that has no trained model in this deployment."""
    return [
        _UndeployedComparator(stream, LogisticCalibrator(), f"undeployed-{stream.value}")
        for stream in EvidenceStream.ordered()
        if stream is not EvidenceStream.ACOUSTIC
    ]


def _checked(gate, recording) -> ValidityAssessment | None:
    """The gate's verdict, or none where the recording is too short to judge.

    With no verdict the acoustic stream is withheld, which is the safe outcome, and
    one such recording does not stop the server.
    """
    try:
        return gate.assess(recording.recording_id, recording.signal, recording.sample_rate)
    except InsufficientDataError:
        return None


def enrol(container, embedded: Sequence[tuple], gate, case_reference: str) -> list[str]:
    """Enrol embedded recordings as incidents.

    One incident per recording, identified by the recording rather than by the
    speaker. Two recordings of one reader become two incidents, which is the
    structure the search is meant to reason about: the question is whether two
    incidents share an actor, and the answer is not carried in the identifiers.

    Each recording passes the synthetic-speech check here, and its verdict is
    kept with the evidence. Without one, the acoustic stream is withheld.
    """
    reference = CaseReference.parse(case_reference, container.case_format)
    enrolled: list[str] = []

    for index, (recording, embedding) in enumerate(embedded):
        incident_id = IncidentId(f"ZP-2025-{index + 1:05d}")
        container.incidents.add(
            IncidentRecord(
                incident_id=incident_id,
                case_reference=reference,
                enrolled_at=datetime.now(UTC),
                enrolled_by="scripts.serve_trained",
                metadata={
                    "source_recording": recording.recording_id,
                    "channel_condition": recording.condition_label,
                    "codec_mode": recording.codec_mode,
                },
            )
        )
        container.evidence.store_bundle(
            EvidenceBundle(
                incident_id=incident_id,
                payloads={EvidenceStream.ACOUSTIC: embedding},
                validity=_checked(gate, recording),
                metadata={"source_recording": recording.recording_id},
            )
        )
        enrolled.append(incident_id.value)

    container.incidents.apply()
    container.evidence.apply()
    # A damaged trail takes no entries. Start anyway, so an auditor can read and
    # check it: every operation on evidence will refuse.
    with suppress(AuditIntegrityError):
        container.audit.record(
            AuditRecord(
                timestamp=container.clock.now(),
                actor_id="scripts.serve_trained",
                actor_roles=(),
                action="load_corpus",
                case_reference=reference.value,
                parameters={"incidents": len(enrolled)},
            )
        )
    return enrolled


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus",
        type=Path,
        nargs="+",
        default=[
            Path("data/corpus/librispeech"),
            Path("data/corpus/librispeech-360-full"),
        ],
        help="Every corpus the model's own split was made from. The split depends on all.",
    )
    parser.add_argument("--model", type=Path, default=Path("models/acoustic_pinned.npz"))
    parser.add_argument(
        "--countermeasure", type=Path, default=Path("models/countermeasure_union.npz")
    )
    parser.add_argument(
        "--countermeasure-report",
        type=Path,
        default=Path("data/reports/countermeasure_union.json"),
        help="Lists the speakers the detector was trained on, so none are enrolled.",
    )
    parser.add_argument("--audit", type=Path, default=Path("data/serving/audit.jsonl"))
    parser.add_argument("--case-reference", default="ZP-2025-01847")
    parser.add_argument("--enrolled", type=int, default=60)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--workers", type=int, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)

    gate = ValidityGate(SpoofingCountermeasure.load(arguments.countermeasure))
    system, calibrator, spread, dev_trials, eval_embedded = prepare(
        arguments.corpus,
        arguments.model,
        detector_speakers(arguments.countermeasure_report, gate.detector_id),
        n_enrolled=arguments.enrolled,
        workers=arguments.workers,
    )

    identities = DemonstrationIdentities()
    container = build_container(
        comparators=[
            AcousticStreamComparator(system, calibrator, residual_spread=spread),
            *undeployed_comparators(),
        ],
        fusion=fit_fusion(calibrator, dev_trials),
        audit_path=arguments.audit,
        store=InMemoryStore(),
        principals=identities,
        deployment=Deployment(
            mode="research",
            notice=NOTICE,
            sign_in=identities,
            example_case_reference=arguments.case_reference,
            example_incidents=tuple(
                f"ZP-2025-{index + 1:05d}" for index in range(min(6, len(eval_embedded)))
            ),
        ),
    )

    enrolled = enrol(container, eval_embedded, gate, arguments.case_reference)
    verdicts = [
        assessment.verdict.value if assessment is not None else "could not be checked"
        for record in container.incidents.list_enrolled()
        for assessment in [container.evidence.load(record.incident_id).validity]
    ]
    print(
        f"enrolled {len(enrolled)} incidents: {enrolled[0]} .. {enrolled[-1]}\n"
        f"synthetic-speech check: "
        f"{ {verdict: verdicts.count(verdict) for verdict in sorted(set(verdicts))} }",
        flush=True,
    )

    import uvicorn

    from viflap.interfaces.api.app import create_app

    print(
        f"\nmodel {system.model_id}\n"
        f"calibrator {calibrator.calibrator_id}\n"
        f"serving on http://{arguments.host}:{arguments.port}\n",
        flush=True,
    )
    uvicorn.run(
        create_app(container),
        host=arguments.host,
        port=arguments.port,
        log_level="warning",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
