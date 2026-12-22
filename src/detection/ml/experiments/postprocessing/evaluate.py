import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from config.channels import get_feature_map_profile
from config.path import (
    DEFAULT_EXPERT_LABELS_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_POSTPROCESSING_EVAL_PATH,
)
from src.detection.ml.models.feature_ml_detector import (
    FeatureMLCrashDetector,
    load_feature_ml_payload,
)
from src.detection.ml.postprocessing import (
    adaptive_period_nms,
    fixed_gap_merge,
    statistical_gap_merge,
)
from src.detection.ml.train.expert_labels import ExpertEvent, load_expert_labels
from src.detection.utils.pipeline_utils import prepare_shot_for_detection
from src.logger import setup_logger


def _inside_reviewed(shot, time_s: float) -> bool:
    return any(interval.contains(float(time_s)) for interval in shot.reviewed_intervals)


def _match_events(detections, events: tuple[ExpertEvent, ...], default_tolerance_s):
    available = set(range(len(detections)))
    matches = []
    for event_index, event in enumerate(events):
        tolerance = default_tolerance_s
        choices = sorted(
            (
                (abs(float(detections[index]) - event.time_s), index)
                for index in available
                if abs(float(detections[index]) - event.time_s) <= tolerance
            ),
            key=lambda item: item[0],
        )
        if choices:
            distance, detection_index = choices[0]
            available.remove(detection_index)
            matches.append((event_index, detection_index, distance))
    return matches, sorted(available)


def _period_bin(period_s: float | None) -> str:
    if period_s is None or not np.isfinite(period_s):
        return "unknown"
    if period_s < 1.5e-3:
        return "lt_1.5_ms"
    if period_s <= 3.0e-3:
        return "1.5_to_3_ms"
    return "gt_3_ms"


def _local_value(values, prepared, time_s):
    if values is None or len(values) == 0:
        return None
    index = int(np.argmin(np.abs(np.asarray(prepared.time_plasma) - float(time_s))))
    value = float(values[index])
    return value if np.isfinite(value) else None


def _summary_template():
    return {
        "expert_events": 0,
        "detections": 0,
        "matched": 0,
        "false_positives": 0,
        "duplicates": 0,
        "other_false_positives": 0,
        "missed": 0,
        "absolute_error_s": [],
        "by_period": defaultdict(lambda: {"expert_events": 0, "matched": 0}),
    }


def _finalize_summary(summary):
    result = dict(summary)
    errors = result.pop("absolute_error_s")
    result["precision"] = (
        result["matched"] / result["detections"] if result["detections"] else None
    )
    result["recall"] = (
        result["matched"] / result["expert_events"]
        if result["expert_events"]
        else None
    )
    precision = result["precision"]
    recall = result["recall"]
    result["f1"] = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall > 0
        else None
    )
    result["mean_absolute_error_s"] = float(np.mean(errors)) if errors else None
    result["by_period"] = {
        name: {
            **values,
            "recall": (
                values["matched"] / values["expert_events"]
                if values["expert_events"]
                else None
            ),
        }
        for name, values in result["by_period"].items()
    }
    return result


def evaluate(
    *,
    source_dir: str,
    model_path: str,
    expert_labels_path: str,
    output_path: str,
    fixed_gap_s: float = 0.5e-3,
    period_fraction: float = 0.50,
    min_radius_s: float = 0.12e-3,
    max_radius_s: float = 0.80e-3,
    confidence_threshold: float = 0.20,
    default_tolerance_s: float = 0.30e-3,
    debug: bool = False,
):
    logger = setup_logger(log_to_file=False)
    labels = load_expert_labels(expert_labels_path)
    payload = load_feature_ml_payload(model_path)
    config = payload["proposal_config"]
    downsample = int(payload["downsample"])
    feature_profile = get_feature_map_profile(payload["feature_map_profile"])
    summaries = {
        name: _summary_template() for name in ("fixed", "adaptive_period", "statistical")
    }
    shot_reports = []

    for shot in labels.shots:
        if shot.shot_label not in {"sawtooth", "no_sawtooth"}:
            continue
        filename = shot.relative_path or f"{shot.shot_id}.SHT"
        started = perf_counter()
        try:
            prepared = prepare_shot_for_detection(
                source_dir=source_dir,
                filename=filename,
                logger=logger,
                channel_name="SXR 50 mkm",
                channels=list(config["proposal_channels"]),
                require_sawtooth=False,
                auto_reference_sxr=True,
                minimum_snr=2.0,
                feature_channel_profile=feature_profile,
                enable_plasma_plateau_gate=True,
                plateau_level_fraction=float(config["plateau_level_fraction"]),
                plateau_hold_s=float(config["plateau_hold_s"]),
                period_min_s=0.5e-3,
            )
        except Exception as exc:
            shot_reports.append({
                "shot_id": shot.shot_id,
                "status": "preparation_error",
                "error": str(exc),
            })
            continue
        if prepared is None:
            shot_reports.append({"shot_id": shot.shot_id, "status": "preparation_failed"})
            continue
        detector = FeatureMLCrashDetector(
            dt=prepared.dt * downsample,
            downsample=downsample,
            model_path=model_path,
            payload=payload,
            event_merge_strategy="adaptive_period",
            event_merge_window_s=fixed_gap_s,
            event_merge_period_fraction=period_fraction,
            event_merge_min_radius_s=min_radius_s,
            event_merge_max_radius_s=max_radius_s,
            event_merge_confidence_threshold=confidence_threshold,
        )
        try:
            detector.detect_candidates(prepared, debug=debug)
        except Exception as exc:
            shot_reports.append({
                "shot_id": shot.shot_id,
                "status": "detection_error",
                "error": str(exc),
            })
            continue
        accepted = [
            candidate
            for candidate in detector.last_accepted_candidates
            if candidate.time is not None and _inside_reviewed(shot, candidate.time)
        ]
        strategies = {
            "fixed": fixed_gap_merge(
                accepted, dt=detector.dt, gap_s=fixed_gap_s
            ),
            "adaptive_period": adaptive_period_nms(
                accepted,
                dt=detector.dt,
                period_map=prepared.merge_period_map,
                confidence_map=prepared.period_confidence_map,
                index_scale=downsample,
                period_fraction=period_fraction,
                min_radius_s=min_radius_s,
                max_radius_s=max_radius_s,
                fallback_radius_s=fixed_gap_s,
                confidence_threshold=confidence_threshold,
            ),
            "statistical": statistical_gap_merge(accepted, dt=detector.dt),
        }
        expert_events = tuple(
            event for event in shot.positive_events if _inside_reviewed(shot, event.time_s)
        )
        event_periods = [
            _local_value(prepared.merge_period_map, prepared, event.time_s)
            for event in expert_events
        ]
        strategy_report = {}
        for name, candidates in strategies.items():
            times = [float(candidate.time) for candidate in candidates]
            matches, unmatched = _match_events(times, expert_events, default_tolerance_s)
            summary = summaries[name]
            summary["expert_events"] += len(expert_events)
            summary["detections"] += len(times)
            summary["matched"] += len(matches)
            summary["false_positives"] += len(unmatched)
            duplicates = sum(
                any(
                    abs(times[index] - event.time_s)
                    <= default_tolerance_s
                    for event in expert_events
                )
                for index in unmatched
            )
            summary["duplicates"] += duplicates
            summary["other_false_positives"] += len(unmatched) - duplicates
            summary["missed"] += len(expert_events) - len(matches)
            summary["absolute_error_s"].extend(match[2] for match in matches)
            matched_event_indices = {match[0] for match in matches}
            for index, period in enumerate(event_periods):
                period_bin = _period_bin(period)
                summary["by_period"][period_bin]["expert_events"] += 1
                if index in matched_event_indices:
                    summary["by_period"][period_bin]["matched"] += 1
            strategy_report[name] = {
                "times_s": times,
                "matched": len(matches),
                "false_positives": len(unmatched),
                "duplicates": duplicates,
                "other_false_positives": len(unmatched) - duplicates,
                "missed": len(expert_events) - len(matches),
            }

        shot_reports.append({
            "shot_id": shot.shot_id,
            "relative_path": filename,
            "status": "evaluated",
            "elapsed_s": perf_counter() - started,
            "estimated_period_s": float(prepared.estimated_period),
            "expert_events_s": [event.time_s for event in expert_events],
            "expert_local_periods_s": event_periods,
            "accepted_before_merge": [
                {
                    "time_s": float(candidate.time),
                    "ml_probability": float(
                        candidate.meta.get("ml_probability", candidate.score)
                    ),
                    "physics_score": float(candidate.meta.get("physics_score", 0.0)),
                    "local_period_s": _local_value(
                        prepared.merge_period_map, prepared, candidate.time
                    ),
                    "period_confidence": _local_value(
                        prepared.period_confidence_map, prepared, candidate.time
                    ),
                }
                for candidate in accepted
            ],
            "strategies": strategy_report,
        })

    report = {
        "model_path": str(model_path),
        "expert_labels_path": str(expert_labels_path),
        "settings": {
            "fixed_gap_s": fixed_gap_s,
            "period_fraction": period_fraction,
            "min_radius_s": min_radius_s,
            "max_radius_s": max_radius_s,
            "confidence_threshold": confidence_threshold,
            "default_tolerance_s": default_tolerance_s,
        },
        "summary": {
            name: _finalize_summary(summary) for name, summary in summaries.items()
        },
        "shots": shot_reports,
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"Postprocessing comparison saved to {path.resolve()}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", default="data/raw")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--expert-labels", default=DEFAULT_EXPERT_LABELS_PATH)
    parser.add_argument("--output", default=DEFAULT_POSTPROCESSING_EVAL_PATH)
    parser.add_argument("--fixed-gap-ms", type=float, default=0.5)
    parser.add_argument("--period-fraction", type=float, default=0.50)
    parser.add_argument("--min-radius-ms", type=float, default=0.12)
    parser.add_argument("--max-radius-ms", type=float, default=0.80)
    parser.add_argument("--confidence-threshold", type=float, default=0.20)
    parser.add_argument("--tolerance-ms", type=float, default=0.30)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    evaluate(
        source_dir=args.source_dir,
        model_path=args.model_path,
        expert_labels_path=args.expert_labels,
        output_path=args.output,
        fixed_gap_s=args.fixed_gap_ms * 1e-3,
        period_fraction=args.period_fraction,
        min_radius_s=args.min_radius_ms * 1e-3,
        max_radius_s=args.max_radius_ms * 1e-3,
        confidence_threshold=args.confidence_threshold,
        default_tolerance_s=args.tolerance_ms * 1e-3,
        debug=args.debug,
    )


if __name__ == "__main__":
    main()
