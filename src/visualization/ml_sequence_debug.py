from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_MATCH_TOLERANCE_S = 0.30e-3


@dataclass(frozen=True)
class ContextEffectMarkers:
    """Event-level changes between bp(0) and the final contextual decision."""

    eliminated_false_peak_times_s: tuple[float, ...]
    wrongly_suppressed_true_event_times_s: tuple[float, ...]


def _is_near(time_s: float, references_s: Sequence[float], tolerance_s: float) -> bool:
    return any(abs(float(time_s) - float(reference)) <= tolerance_s for reference in references_s)


def classify_context_effects(
    audit_records: Sequence[Mapping[str, object]],
    final_event_times_s: Iterable[float],
    expert_event_times_s: Iterable[float],
    *,
    probability_threshold: float,
    tolerance_s: float = DEFAULT_MATCH_TOLERANCE_S,
) -> ContextEffectMarkers:
    """Classify visible event-level gains and losses relative to ``bp(0)``.

    A false peak is considered eliminated when its base probability would pass
    the working threshold, but there is neither an expert event nor a final
    accepted event nearby. A true event is considered wrongly suppressed when
    it had a base-positive proposal nearby but no final accepted event.
    """

    threshold = float(probability_threshold)
    tolerance = float(tolerance_s)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("probability_threshold must be in [0, 1]")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance_s must be positive and finite")

    final_times = tuple(
        sorted(float(value) for value in final_event_times_s if np.isfinite(value))
    )
    expert_times = tuple(
        sorted(float(value) for value in expert_event_times_s if np.isfinite(value))
    )
    base_positive_times = []
    for record in audit_records:
        time_s = float(record.get("time_s", np.nan))
        base_probability = float(record.get("base_probability", np.nan))
        if np.isfinite(time_s) and np.isfinite(base_probability) and base_probability >= threshold:
            base_positive_times.append(time_s)

    eliminated_false = tuple(
        time_s
        for time_s in base_positive_times
        if not _is_near(time_s, expert_times, tolerance)
        and not _is_near(time_s, final_times, tolerance)
    )
    wrongly_suppressed = tuple(
        event_time
        for event_time in expert_times
        if not _is_near(event_time, final_times, tolerance)
        and _is_near(event_time, base_positive_times, tolerance)
    )
    return ContextEffectMarkers(
        eliminated_false_peak_times_s=tuple(sorted(set(eliminated_false))),
        wrongly_suppressed_true_event_times_s=tuple(sorted(set(wrongly_suppressed))),
    )


def _reference_sxr_trace(prepared) -> tuple[np.ndarray, np.ndarray]:
    """Return the unnormalised reference SXR trace on the plasma interval."""

    shot = prepared.shot
    if prepared.channel_name in shot.channel_names:
        channel_index = shot.channel_names.index(prepared.channel_name)
        signal = np.asarray(shot.signals[:, channel_index], dtype=float)
        mask = np.asarray(prepared.mask, dtype=bool)
        if len(signal) == len(mask) and int(np.count_nonzero(mask)) == len(prepared.time_plasma):
            return np.asarray(prepared.time_plasma, dtype=float), signal[mask]
    return (
        np.asarray(prepared.time_plasma, dtype=float),
        np.asarray(prepared.reference_signal, dtype=float),
    )


def _scatter_probabilities(axis, times, probabilities, *, color: str, label: str) -> None:
    if not len(times):
        return
    axis.vlines(times, 0.0, probabilities, color=color, alpha=0.22, linewidth=0.8)
    axis.scatter(times, probabilities, color=color, s=14, alpha=0.85, label=label, zorder=3)


def _unique_legend(axis, *, location: str = "upper right") -> None:
    handles, labels = axis.get_legend_handles_labels()
    unique = {}
    for handle, label in zip(handles, labels):
        if label and label not in unique:
            unique[label] = handle
    if unique:
        axis.legend(unique.values(), unique.keys(), loc=location, fontsize=8, ncol=2)


def plot_sequence_context_debug(
    prepared,
    audit_records: Sequence[Mapping[str, object]],
    final_event_times_s: Iterable[float],
    expert_event_times_s: Iterable[float],
    *,
    probability_threshold: float,
    shot_id: str,
    output_dir: str | Path = "data/plots/ml_sequence_debug",
    tolerance_s: float = DEFAULT_MATCH_TOLERANCE_S,
    show: bool = True,
) -> Path:
    """Plot SXR, bp(0), bp(1), expert labels and final adaptive events."""

    records = sorted(audit_records, key=lambda item: float(item["time_s"]))
    candidate_times = np.asarray([float(item["time_s"]) for item in records], dtype=float)
    base_probabilities = np.asarray(
        [float(item["base_probability"]) for item in records], dtype=float
    )
    context_probabilities = np.asarray(
        [float(item["probability"]) for item in records], dtype=float
    )
    finite = (
        np.isfinite(candidate_times)
        & np.isfinite(base_probabilities)
        & np.isfinite(context_probabilities)
    )
    candidate_times = candidate_times[finite]
    base_probabilities = base_probabilities[finite]
    context_probabilities = context_probabilities[finite]
    final_times = tuple(sorted(float(value) for value in final_event_times_s))
    expert_times = tuple(sorted(float(value) for value in expert_event_times_s))
    markers = classify_context_effects(
        records,
        final_times,
        expert_times,
        probability_threshold=probability_threshold,
        tolerance_s=tolerance_s,
    )

    signal_time, signal = _reference_sxr_trace(prepared)
    figure, axes = plt.subplots(
        3,
        1,
        figsize=(15, 9),
        sharex=True,
        gridspec_kw={"height_ratios": (1.7, 1.0, 1.0)},
    )
    signal_axis, base_axis, context_axis = axes
    signal_axis.plot(signal_time, signal, color="black", linewidth=0.9, label="SXR")
    signal_axis.set_ylabel("SXR")
    signal_axis.set_title(
        f"{shot_id}: SXR, bp(0), bp(1) и события после adaptive_period"
    )

    _scatter_probabilities(
        base_axis,
        candidate_times,
        base_probabilities,
        color="tab:blue",
        label="bp(0), базовая модель",
    )
    _scatter_probabilities(
        context_axis,
        candidate_times,
        context_probabilities,
        color="tab:cyan",
        label="bp(1), контекстная модель",
    )
    for axis in (base_axis, context_axis):
        axis.axhline(
            float(probability_threshold),
            color="0.35",
            linestyle="--",
            linewidth=1.0,
            label=f"рабочий порог = {probability_threshold:.3f}",
        )
        axis.set_ylim(-0.03, 1.03)
        axis.set_ylabel("P")

    for event_time in expert_times:
        for axis in axes:
            axis.axvline(
                event_time,
                color="tab:green",
                linestyle="--",
                linewidth=0.8,
                alpha=0.45,
                label="экспертное событие",
            )
    for event_time in final_times:
        for axis in axes:
            axis.axvline(
                event_time,
                color="tab:purple",
                linestyle="-",
                linewidth=0.8,
                alpha=0.35,
                label="принято после adaptive_period",
            )
    if final_times:
        final_signal = np.interp(final_times, signal_time, signal)
        signal_axis.scatter(
            final_times,
            final_signal,
            marker="v",
            s=25,
            color="tab:purple",
            label="принято после adaptive_period",
            zorder=5,
        )

    false_times = markers.eliminated_false_peak_times_s
    if false_times:
        false_signal = np.interp(false_times, signal_time, signal)
        signal_axis.scatter(
            false_times,
            false_signal,
            marker="x",
            s=55,
            linewidth=1.8,
            color="tab:orange",
            label="устранённый ложный пик",
            zorder=6,
        )
        false_indices = [
            int(np.argmin(np.abs(candidate_times - event_time)))
            for event_time in false_times
        ]
        base_axis.scatter(
            np.asarray(false_times),
            base_probabilities[false_indices],
            marker="x",
            s=48,
            linewidth=1.8,
            color="tab:orange",
            label="устранённый ложный пик",
            zorder=6,
        )
        context_axis.scatter(
            np.asarray(false_times),
            context_probabilities[false_indices],
            marker="x",
            s=48,
            linewidth=1.8,
            color="tab:orange",
            label="устранённый ложный пик",
            zorder=6,
        )
    missed_times = markers.wrongly_suppressed_true_event_times_s
    if missed_times:
        missed_signal = np.interp(missed_times, signal_time, signal)
        signal_axis.scatter(
            missed_times,
            missed_signal,
            marker="X",
            s=65,
            color="tab:red",
            label="ошибочно подавленное истинное событие",
            zorder=7,
        )
        for event_time in missed_times:
            for axis in axes:
                axis.axvline(event_time, color="tab:red", linestyle=":", alpha=0.8)

    for axis in axes:
        axis.grid(True, alpha=0.25)
        _unique_legend(axis)
    context_axis.set_xlabel("Время, с")
    figure.tight_layout()

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    safe_shot_id = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in str(shot_id)
    )
    output_path = output / f"{safe_shot_id}_bp0_bp1_adaptive_debug.png"
    figure.savefig(output_path, dpi=170, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(figure)
    return output_path
