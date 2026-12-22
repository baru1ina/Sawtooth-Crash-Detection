from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np

from src.detection.ml.experiments.event_threshold_calibration import CalibrationShot
from src.detection.ml.postprocessing import adaptive_period_nms
from src.detection.utils.common import CrashCandidate


@dataclass(frozen=True)
class EventMatch:
    detection_index: int
    reference_index: int
    detection_time_s: float
    reference_time_s: float

    @property
    def error_s(self) -> float:
        return abs(self.detection_time_s - self.reference_time_s)


@dataclass(frozen=True)
class EventMetrics:
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    matches: tuple[EventMatch, ...] = ()


def match_events(
    detections_s: Sequence[float] | np.ndarray,
    references_s: Sequence[float] | np.ndarray,
    tolerance_s: float = 0.30e-3,
) -> tuple[EventMatch, ...]:
    """Return a maximum-cardinality, minimum-error one-to-one matching."""
    if tolerance_s < 0 or not np.isfinite(tolerance_s):
        raise ValueError("tolerance_s must be finite and non-negative")
    detections = np.asarray(detections_s, dtype=float)
    references = np.asarray(references_s, dtype=float)
    if np.any(~np.isfinite(detections)) or np.any(~np.isfinite(references)):
        raise ValueError("event times must be finite")
    d_order = np.argsort(detections, kind="stable")
    r_order = np.argsort(references, kind="stable")
    d = detections[d_order]
    r = references[r_order]
    n, m = len(d), len(r)
    # State is (number matched, negative total error); lexicographic maximum.
    count = np.zeros((n + 1, m + 1), dtype=np.int32)
    error = np.zeros((n + 1, m + 1), dtype=float)
    action = np.zeros((n + 1, m + 1), dtype=np.int8)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            options = [(count[i - 1, j], error[i - 1, j], 1),
                       (count[i, j - 1], error[i, j - 1], 2)]
            delta = abs(d[i - 1] - r[j - 1])
            if delta <= tolerance_s:
                options.append((count[i - 1, j - 1] + 1,
                                error[i - 1, j - 1] + delta, 3))
            # Prefer match, then advancing detections, for reproducible ties.
            best = max(options, key=lambda item: (item[0], -item[1], item[2]))
            count[i, j], error[i, j], action[i, j] = best
    pairs: list[EventMatch] = []
    i, j = n, m
    while i and j:
        step = action[i, j]
        if step == 3:
            pairs.append(EventMatch(
                detection_index=int(d_order[i - 1]),
                reference_index=int(r_order[j - 1]),
                detection_time_s=float(d[i - 1]),
                reference_time_s=float(r[j - 1]),
            ))
            i -= 1
            j -= 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    return tuple(reversed(pairs))


def event_metrics(detections_s, references_s, tolerance_s=0.30e-3) -> EventMetrics:
    detections = tuple(float(x) for x in detections_s)
    references = tuple(float(x) for x in references_s)
    matches = match_events(detections, references, tolerance_s)
    tp = len(matches)
    fp = len(detections) - tp
    fn = len(references) - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return EventMetrics(tp, fp, fn, precision, recall, f1, matches)


def in_intervals(time_s: float, intervals_s: Iterable[tuple[float, float]]) -> bool:
    return any(float(start) <= time_s <= float(end) for start, end in intervals_s)


def filter_reviewed(times_s, intervals_s) -> tuple[float, ...]:
    intervals = tuple(intervals_s)
    return tuple(float(t) for t in times_s if in_intervals(float(t), intervals))


def _copy_with_probability(candidate: CrashCandidate, key: str) -> CrashCandidate:
    probability = float(candidate.meta[key])
    metadata = dict(candidate.meta)
    metadata["ml_probability"] = probability
    return CrashCandidate(
        index=int(candidate.index), time=float(candidate.time), score=probability,
        direction=candidate.direction, channel=candidate.channel,
        method=candidate.method, meta=metadata,
    )


def threshold_events(
    shot: CalibrationShot,
    threshold: float,
    probability_key: str,
    intervals_s: Iterable[tuple[float, float]],
) -> tuple[float, ...]:
    """Apply the runtime threshold and canonical adaptive-period NMS."""
    intervals = tuple(intervals_s)
    accepted = [
        _copy_with_probability(candidate, probability_key)
        for candidate in shot.candidates
        if float(candidate.meta[probability_key]) >= threshold
        and in_intervals(float(candidate.time), intervals)
    ]
    merged = adaptive_period_nms(
        accepted, dt=shot.dt, period_map=shot.period_map,
        confidence_map=shot.confidence_map, index_scale=shot.downsample,
        period_fraction=0.50, min_radius_s=0.12e-3,
        max_radius_s=0.80e-3, fallback_radius_s=0.50e-3,
        confidence_threshold=0.20,
    )
    return tuple(float(item.time) for item in merged)


def event_pr_sweep(
    shots: Sequence[CalibrationShot],
    intervals_by_shot: dict[str, tuple[tuple[float, float], ...]],
    references_by_shot: dict[str, tuple[float, ...]],
    thresholds: Sequence[float],
    probability_key: str,
    tolerance_s: float = 0.30e-3,
) -> list[dict]:
    rows = []
    for threshold in thresholds:
        tp = fp = fn = 0
        for shot in shots:
            intervals = intervals_by_shot.get(shot.shot_id, ())
            detected = threshold_events(shot, float(threshold), probability_key, intervals)
            result = event_metrics(
                detected, references_by_shot.get(shot.shot_id, ()), tolerance_s
            )
            tp += result.tp; fp += result.fp; fn += result.fn
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"threshold": float(threshold), "TP": tp, "FP": fp,
                     "FN": fn, "precision": precision, "recall": recall, "F1": f1})
    return rows


def timing_summary(errors_s: Sequence[float]) -> dict:
    values = np.asarray(errors_s, dtype=float)
    if len(values) == 0:
        return {"matched_events": 0, "mae_us": None, "median_us": None,
                "p95_us": None}
    microseconds = values * 1e6
    return {"matched_events": int(len(values)), "mae_us": float(np.mean(microseconds)),
            "median_us": float(np.median(microseconds)),
            "p95_us": float(np.percentile(microseconds, 95, method="linear"))}


def empirical_cdf(errors_s: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    x = np.sort(np.asarray(errors_s, dtype=float) * 1e6)
    return x, np.arange(1, len(x) + 1, dtype=float) / len(x) if len(x) else x
