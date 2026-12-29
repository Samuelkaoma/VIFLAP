"""Adapter presenting a fitted fusion model as a :class:`FusionProvider`.

Adds three things the raw fusion model does not carry: the naive comparator used
to measure overstatement, an uncertainty interval on the fused value, and the
empirical bounds the fused value and its interval are held to.

Why the fused value needs bounds of its own
-------------------------------------------
Each stream's value is already held to its own empirical bounds, but fusion then
applies weights and an offset, and the result can land outside anything the
validation data support. The bounds here come from the fused values of the
development comparisons, by the same construction used for a single stream.
Those comparisons also fitted the fusion weights, so the bounds are not an
independent check of them.

Where the fused interval comes from
-----------------------------------
Not from a fixed width, and not from summing the per-stream intervals. Summing
them would assume the streams' *errors* independent — the same assumption the
fusion layer exists to correct, reintroduced one level up, and in the same
direction: it would produce an interval that is too narrow, implying more
precision than the system has.

Instead the interval is obtained by resampling. Each stream's log-LR is
perturbed within its own interval, correlated according to the dependence the
fusion model estimated, and the fused value recomputed. The spread of those
recomputations is the interval. This propagates dependence through the
uncertainty as well as through the point estimate, which is what makes the two
consistent.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from viflap.analysis.calibration.elub import EmpiricalBounds, empirical_bounds
from viflap.analysis.fusion.base import FusionModel, FusionTrainingSet
from viflap.analysis.fusion.models import NaiveIndependentFusion
from viflap.domain.errors import ModelNotTrainedError
from viflap.domain.evidence import EvidenceStream
from viflap.domain.linkage import FusionMethod

__all__ = ["FittedFusionProvider"]

#: Used only where nobody measured the quantity, and declared to the reader by
#: ``notes_for`` whenever they are. They are assumptions, not measurements.
ASSUMED_SPREAD = 1.5
ASSUMED_CORRELATION = 0.4


class FittedFusionProvider:
    """Wraps a fitted fusion model for use by the application layer."""

    def __init__(
        self,
        model: FusionModel,
        bounds: EmpiricalBounds | None = None,
        stream_spreads: Mapping[EvidenceStream, float] | None = None,
        correlation: Mapping[tuple[EvidenceStream, EvidenceStream], float] | None = None,
        n_resamples: int = 400,
        confidence_level: float = 0.95,
        seed: int = 0,
    ) -> None:
        """
        Parameters
        ----------
        bounds:
            The strongest fused values the development comparisons support.
            Without them the provider refuses to report: :meth:`from_training`
            computes them.
        stream_spreads:
            Per-stream standard deviation of the calibrated log-LR on
            development trials, in nats. A stream whose spread was never
            measured gets an assumed one, and the result says so.
        correlation:
            Estimated correlation between stream errors. Defaults to a moderate
            positive value between every pair, which is the conservative choice
            here: the streams share a cause, so assuming zero correlation would
            produce an interval narrower than the evidence supports. The result
            says when an assumed correlation was used.
        """
        self._model = model
        self._bounds = bounds
        self._naive = NaiveIndependentFusion()
        self._spreads = dict(stream_spreads or {})
        self._correlation = dict(correlation or {})
        self._n_resamples = n_resamples
        self._confidence_level = confidence_level
        self._seed = seed

    @classmethod
    def from_training(
        cls,
        model: FusionModel,
        training: FusionTrainingSet,
        stream_spreads: Mapping[EvidenceStream, float] | None = None,
        correlation: Mapping[tuple[EvidenceStream, EvidenceStream], float] | None = None,
    ) -> FittedFusionProvider:
        """Wrap a fitted model, with bounds from its development comparisons."""
        fused = np.array(
            [model.fuse(observation.log_lrs) for observation in training.observations]
        )
        return cls(
            model,
            bounds=empirical_bounds(fused, training.labels()),
            stream_spreads=stream_spreads,
            correlation=correlation,
        )

    @property
    def bounds(self) -> EmpiricalBounds:
        if self._bounds is None:
            raise ModelNotTrainedError(
                "this fusion model has no empirical bounds, so nothing limits how "
                "strong a value it could report"
            )
        return self._bounds

    @property
    def model_id(self) -> str:
        return self._model.model_id

    @property
    def method(self) -> FusionMethod:
        return self._model.method

    def supports_pattern(self, pattern: frozenset[EvidenceStream]) -> bool:
        return self._model.supports_pattern(pattern)

    def fuse(self, log_lrs: Mapping[EvidenceStream, float]) -> float:
        """The fused log-LR, held to its empirical bounds."""
        return self._bounded(self.fuse_unbounded(log_lrs))

    def fuse_unbounded(self, log_lrs: Mapping[EvidenceStream, float]) -> float:
        return self._model.fuse(dict(log_lrs))

    def _bounded(self, value: float) -> float:
        bounds = self.bounds
        return min(max(value, bounds.lower_log_lr), bounds.upper_log_lr)

    def notes_for(self, log_lrs: Mapping[EvidenceStream, float]) -> tuple[str, ...]:
        """Declare a limited value, and any assumed input to the interval."""
        notes: list[str] = []
        bounds = self.bounds
        if bounds.clips(self.fuse_unbounded(log_lrs)):
            notes.append(
                f"The combined value was limited to the strongest the validation "
                f"data support, between 10^{bounds.lower_log10:.2f} and "
                f"10^{bounds.upper_log10:.2f}. The model's own figure lay outside "
                f"that range and is not reported."
            )

        streams = sorted(log_lrs, key=lambda stream: stream.value)
        unmeasured = [s.value for s in streams if s not in self._spreads]
        if unmeasured:
            notes.append(
                f"The width of the interval rests on an assumed spread for: "
                f"{', '.join(unmeasured)}. Nobody has measured it."
            )
        if any(
            self._measured_correlation(a, b) is None
            for index, a in enumerate(streams)
            for b in streams[index + 1 :]
        ):
            notes.append(
                f"The width of the interval rests on an assumed correlation of "
                f"{ASSUMED_CORRELATION} between streams. Nobody has measured it."
            )
        return tuple(notes)

    def fuse_naive(self, log_lrs: Mapping[EvidenceStream, float]) -> float:
        return self._naive.fuse(dict(log_lrs))

    def uncertainty_for(
        self, log_lrs: Mapping[EvidenceStream, float], fused: float
    ) -> tuple[float, float]:
        """Interval on the fused log-LR, held to the same bounds as the value."""
        # Only the widths are taken from the resampling. Where the model's own value
        # was limited, the samples lie around that value and not around the reported
        # one: clipping them would leave no width, and call the least certain values
        # the most precise.
        own = self.fuse_unbounded(log_lrs)
        lower, upper = self._unbounded_interval(log_lrs, own)
        below, above = max(own - lower, 0.0), max(upper - own, 0.0)
        return self._bounded(fused - below), self._bounded(fused + above)

    def _unbounded_interval(
        self, log_lrs: Mapping[EvidenceStream, float], fused: float
    ) -> tuple[float, float]:
        """Interval by correlated resampling."""
        streams = sorted(log_lrs, key=lambda stream: stream.value)
        if len(streams) == 1:
            spread = self._spread_for(streams[0])
            return (fused - 1.96 * spread, fused + 1.96 * spread)

        covariance = self._covariance(streams)
        centre = np.array([log_lrs[stream] for stream in streams])

        # A fresh generator per call. Sharing one made the interval depend on how
        # many comparisons ran before this one, and is not safe across threads.
        rng = np.random.default_rng(self._seed)
        try:
            perturbations = rng.multivariate_normal(
                np.zeros(len(streams)), covariance, size=self._n_resamples
            )
        except np.linalg.LinAlgError:  # pragma: no cover - guarded by the ridge
            spread = float(np.mean([self._spread_for(s) for s in streams]))
            return (fused - 1.96 * spread, fused + 1.96 * spread)

        fused_samples = []
        for perturbation in perturbations:
            perturbed = {
                stream: float(centre[index] + perturbation[index])
                for index, stream in enumerate(streams)
            }
            try:
                fused_samples.append(self._model.fuse(perturbed))
            except Exception:
                continue

        if len(fused_samples) < 20:
            spread = float(np.mean([self._spread_for(s) for s in streams]))
            return (fused - 1.96 * spread, fused + 1.96 * spread)

        alpha = 1.0 - self._confidence_level
        samples = np.array(fused_samples)
        return (
            float(np.percentile(samples, 100 * alpha / 2)),
            float(np.percentile(samples, 100 * (1 - alpha / 2))),
        )

    def _spread_for(self, stream: EvidenceStream) -> float:
        """Per-stream spread, defaulting wide where it was never measured."""
        return self._spreads.get(stream, ASSUMED_SPREAD)

    def _measured_correlation(
        self, first: EvidenceStream, second: EvidenceStream
    ) -> float | None:
        return self._correlation.get(
            (first, second), self._correlation.get((second, first))
        )

    def _covariance(self, streams: Sequence[EvidenceStream]) -> np.ndarray:
        """Covariance of the stream errors, with a ridge for conditioning."""
        size = len(streams)
        spreads = np.array([self._spread_for(stream) for stream in streams])
        covariance = np.eye(size)

        for i in range(size):
            for j in range(i + 1, size):
                measured = self._measured_correlation(streams[i], streams[j])
                rho = ASSUMED_CORRELATION if measured is None else measured
                covariance[i, j] = covariance[j, i] = float(np.clip(rho, -0.95, 0.95))

        covariance = covariance * np.outer(spreads, spreads)
        # Named, because some NumPy releases type this sum as Any.
        conditioned: np.ndarray = covariance + np.eye(size) * 1e-9
        return conditioned
