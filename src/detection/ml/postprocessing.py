from typing import Iterable, Optional

import numpy as np

from src.detection.utils.common import CrashCandidate


def _rank(candidate: CrashCandidate) -> tuple[float, float]:
    return (
        float(candidate.meta.get("ml_probability", candidate.score)),
        float(candidate.meta.get("physics_score", 0.0)),
    )


def _unique_ordered(candidates: Iterable[CrashCandidate]) -> list[CrashCandidate]:
    best: dict[int, CrashCandidate] = {}
    for candidate in candidates:
        previous = best.get(int(candidate.index))
        if previous is None or _rank(candidate) > _rank(previous):
            best[int(candidate.index)] = candidate
    return [best[index] for index in sorted(best)]


def fixed_gap_merge(
    candidates: Iterable[CrashCandidate],
    *,
    dt: float,
    gap_s: float,
) -> list[CrashCandidate]:
    """Join a chain while every neighbouring temporal gap stays small."""

    ordered = _unique_ordered(candidates)
    if not ordered:
        return []
    clusters: list[list[CrashCandidate]] = [[ordered[0]]]
    for candidate in ordered[1:]:
        gap = (candidate.index - clusters[-1][-1].index) * float(dt)
        if gap <= float(gap_s):
            clusters[-1].append(candidate)
        else:
            clusters.append([candidate])
    return [max(cluster, key=_rank) for cluster in clusters]


def _local_radius(
    candidate: CrashCandidate,
    *,
    period_map: Optional[np.ndarray],
    confidence_map: Optional[np.ndarray],
    index_scale: int,
    period_fraction: float,
    min_radius_s: float,
    max_radius_s: float,
    fallback_radius_s: float,
    confidence_threshold: float,
) -> tuple[float, Optional[float], Optional[float], str]:
    full_index = int(candidate.index) * int(index_scale)
    local_period = None
    confidence = None
    if period_map is not None and 0 <= full_index < len(period_map):
        value = float(period_map[full_index])
        if np.isfinite(value) and value > 0:
            local_period = value
    if confidence_map is not None and 0 <= full_index < len(confidence_map):
        value = float(confidence_map[full_index])
        if np.isfinite(value):
            confidence = value

    trusted = (
        local_period is not None
        and confidence is not None
        and confidence >= float(confidence_threshold)
    )
    if trusted:
        radius = float(
            np.clip(
                float(period_fraction) * local_period,
                float(min_radius_s),
                float(max_radius_s),
            )
        )
        source = "local_period"
    else:
        radius = float(fallback_radius_s)
        source = "fallback"
    return radius, local_period, confidence, source


def adaptive_period_nms(
    candidates: Iterable[CrashCandidate],
    *,
    dt: float,
    period_map: Optional[np.ndarray],
    confidence_map: Optional[np.ndarray],
    index_scale: int,
    period_fraction: float = 0.50,
    min_radius_s: float = 0.12e-3,
    max_radius_s: float = 0.80e-3,
    fallback_radius_s: float = 0.50e-3,
    confidence_threshold: float = 0.20,
) -> list[CrashCandidate]:
    """Keep the best candidate per locally period-scaled neighbourhood.

    Candidates are considered from highest to lowest ML probability. Two
    candidates conflict only inside the smaller of their two radii, preventing
    one spuriously large period estimate from suppressing a short-period event.
    """

    ordered = _unique_ordered(candidates)
    if not ordered:
        return []
    radius_by_index = {
        candidate.index: _local_radius(
            candidate,
            period_map=period_map,
            confidence_map=confidence_map,
            index_scale=index_scale,
            period_fraction=period_fraction,
            min_radius_s=min_radius_s,
            max_radius_s=max_radius_s,
            fallback_radius_s=fallback_radius_s,
            confidence_threshold=confidence_threshold,
        )
        for candidate in ordered
    }

    kept: list[CrashCandidate] = []
    suppressed_by_index: dict[int, int] = {}
    for candidate in sorted(ordered, key=_rank, reverse=True):
        radius, local_period, confidence, source = radius_by_index[candidate.index]
        suppressor = None
        for selected in kept:
            selected_radius = radius_by_index[selected.index][0]
            separation = abs(candidate.index - selected.index) * float(dt)
            if separation <= min(radius, selected_radius):
                suppressor = selected
                break
        if suppressor is not None:
            candidate.meta["event_merge_status"] = "suppressed"
            candidate.meta["event_merge_suppressed_by_index"] = int(
                suppressor.index
            )
            suppressed_by_index[suppressor.index] = (
                suppressed_by_index.get(suppressor.index, 0) + 1
            )
            continue
        candidate.meta["event_merge_radius_s"] = radius
        candidate.meta["event_merge_period_s"] = local_period
        candidate.meta["event_merge_period_confidence"] = confidence
        candidate.meta["event_merge_radius_source"] = source
        candidate.meta["event_merge_status"] = "selected"
        kept.append(candidate)

    for candidate in kept:
        candidate.meta["event_merge_suppressed_count"] = suppressed_by_index.get(
            candidate.index, 0
        )
    return sorted(kept, key=lambda candidate: candidate.index)


def statistical_gap_merge(
    candidates: Iterable[CrashCandidate],
    *,
    dt: float,
) -> list[CrashCandidate]:
    """Exploratory parameter-light split of small and large log-time gaps."""

    ordered = _unique_ordered(candidates)
    if len(ordered) < 3:
        return ordered
    gaps = np.diff([candidate.index for candidate in ordered]) * float(dt)
    positive = gaps[np.isfinite(gaps) & (gaps > 0)]
    if len(positive) < 2:
        return ordered
    values = np.log(positive)
    centers = np.array([np.min(values), np.max(values)], dtype=float)
    for _ in range(32):
        labels = np.argmin(np.abs(values[:, None] - centers[None, :]), axis=1)
        updated = np.array(
            [np.mean(values[labels == i]) if np.any(labels == i) else centers[i]
             for i in range(2)],
            dtype=float,
        )
        if np.allclose(updated, centers, rtol=0, atol=1e-9):
            break
        centers = updated
    centers.sort()
    # If the two scales are not clearly separated, do not invent clusters.
    if np.exp(centers[1] - centers[0]) < 2.0:
        return ordered
    threshold = float(np.exp(np.mean(centers)))
    return fixed_gap_merge(ordered, dt=dt, gap_s=threshold)
