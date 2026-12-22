import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import joblib
import numpy as np

from config.channels import get_feature_map_profile
from src.detection.ml.models.feature_ml_detector import (
    FeatureMLCrashDetector,
    load_feature_ml_payload,
)
from src.detection.ml.postprocessing import adaptive_period_nms
from src.detection.ml.train.expert_labels import load_expert_labels
from src.detection.ml.train.pseudo_labels import load_pseudo_labels
from src.detection.utils.common import CrashCandidate
from src.detection.utils.pipeline_utils import prepare_shot_for_detection
from src.logger import setup_logger


@dataclass(frozen=True)
class CalibrationShot:
    shot_id: str
    dt: float
    downsample: int
    candidates: tuple[CrashCandidate, ...]
    event_times_s: tuple[float, ...]
    uncertain_times_s: tuple[float, ...]
    period_map: np.ndarray | None
    confidence_map: np.ndarray | None


def _copy_candidate(candidate: CrashCandidate) -> CrashCandidate:
    return CrashCandidate(
        index=int(candidate.index),
        time=float(candidate.time),
        score=float(candidate.score),
        direction=candidate.direction,
        channel=candidate.channel,
        method=candidate.method,
        meta=dict(candidate.meta),
    )


def _effective_event_times(teacher, expert) -> tuple[float, ...]:
    pseudo = (
        event.time_s
        for event in teacher.events
        if expert is None or not expert.is_reviewed(event.time_s)
    )
    positive = (() if expert is None else (event.time_s for event in expert.positive_events))
    return tuple(sorted((*pseudo, *positive)))


def _match_events(
    detections_s: list[float],
    events_s: tuple[float, ...],
    tolerance_s: float,
) -> tuple[int, int, int]:
    available = set(range(len(detections_s)))
    matched = 0
    for event_time in events_s:
        choices = sorted(
            (
                (abs(detections_s[index] - event_time), index)
                for index in available
                if abs(detections_s[index] - event_time) <= tolerance_s
            ),
            key=lambda item: item[0],
        )
        if choices:
            available.remove(choices[0][1])
            matched += 1
    return matched, len(available), len(events_s) - matched


def evaluate_event_threshold(
    shots: tuple[CalibrationShot, ...],
    threshold: float,
    *,
    tolerance_s: float = 0.30e-3,
    uncertain_exclusion_s: float = 0.60e-3,
    period_fraction: float = 0.50,
    min_radius_s: float = 0.12e-3,
    max_radius_s: float = 0.80e-3,
    fallback_radius_s: float = 0.50e-3,
    confidence_threshold: float = 0.20,
) -> dict:
    matched = false_positives = missed = detections = 0
    shots_with_misses = 0
    for shot in shots:
        accepted = []
        for candidate in shot.candidates:
            probability = float(candidate.meta["ml_probability"])
            if probability < threshold:
                continue
            if any(
                abs(float(candidate.time) - uncertain_time) < uncertain_exclusion_s
                for uncertain_time in shot.uncertain_times_s
            ):
                continue
            accepted.append(_copy_candidate(candidate))
        merged = adaptive_period_nms(
            accepted,
            dt=shot.dt,
            period_map=shot.period_map,
            confidence_map=shot.confidence_map,
            index_scale=shot.downsample,
            period_fraction=period_fraction,
            min_radius_s=min_radius_s,
            max_radius_s=max_radius_s,
            fallback_radius_s=fallback_radius_s,
            confidence_threshold=confidence_threshold,
        )
        times = [float(candidate.time) for candidate in merged]
        shot_matched, shot_false, shot_missed = _match_events(
            times, shot.event_times_s, tolerance_s
        )
        matched += shot_matched
        false_positives += shot_false
        missed += shot_missed
        detections += len(times)
        shots_with_misses += int(shot_missed > 0)
    precision = matched / detections if detections else 0.0
    recall = matched / (matched + missed) if matched + missed else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": float(threshold),
        "shots": len(shots),
        "expert_and_wavelet_events": int(matched + missed),
        "detections": int(detections),
        "matched": int(matched),
        "false_positives": int(false_positives),
        "missed": int(missed),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "false_positives_per_shot": (
            float(false_positives / len(shots)) if shots else 0.0
        ),
        "shots_with_misses": int(shots_with_misses),
    }


def select_event_threshold(
    shots: tuple[CalibrationShot, ...],
    thresholds: np.ndarray,
    minimum_event_recall: float = 0.90,
    **metric_options,
) -> tuple[float, list[dict]]:
    sweep = [
        evaluate_event_threshold(shots, float(threshold), **metric_options)
        for threshold in thresholds
    ]
    eligible = [item for item in sweep if item["recall"] >= minimum_event_recall]
    if eligible:
        # Preserve the explicitly required event recall, then minimize the
        # actual false events left after runtime postprocessing.
        selected = min(
            eligible,
            key=lambda item: (
                item["false_positives"],
                -item["f1"],
                -item["threshold"],
            ),
        )
    else:
        selected = max(
            sweep,
            key=lambda item: (
                item["recall"],
                item["f1"],
                -item["false_positives"],
            ),
        )
    return float(selected["threshold"]), sweep


def collect_validation_shots(
    *,
    model_path: str | Path,
    pseudo_labels_path: str | Path,
    expert_labels_path: str | Path,
) -> tuple[tuple[CalibrationShot, ...], dict]:
    logger = setup_logger(log_to_file=False)
    payload = load_feature_ml_payload(model_path)
    feature_profile = get_feature_map_profile(payload["feature_map_profile"])
    pseudo = load_pseudo_labels(pseudo_labels_path)
    expert_by_id = load_expert_labels(expert_labels_path).by_shot_id()
    config = payload["proposal_config"]
    downsample = int(payload["downsample"])
    result = []
    skipped = []
    for teacher in pseudo.validation:
        expert = expert_by_id.get(teacher.shot_id)
        try:
            prepared = prepare_shot_for_detection(
                source_dir=pseudo.source_dir,
                filename=teacher.relative_path,
                logger=logger,
                channel_name=teacher.channel,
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
            if prepared is None:
                skipped.append({"shot_id": teacher.shot_id, "reason": "preparation_failed"})
                continue
            detector = FeatureMLCrashDetector(
                dt=prepared.dt * downsample,
                downsample=downsample,
                model_path=model_path,
                payload=payload,
                probability_threshold=0.0,
                event_merge_strategy="adaptive_period",
            )
            detector.detect_candidates(prepared)
            uncertain = () if expert is None else tuple(
                event.time_s for event in expert.uncertain_events
            )
            result.append(
                CalibrationShot(
                    shot_id=teacher.shot_id,
                    dt=float(detector.dt),
                    downsample=downsample,
                    candidates=tuple(
                        _copy_candidate(candidate)
                        for candidate in detector.last_accepted_candidates
                    ),
                    event_times_s=_effective_event_times(teacher, expert),
                    uncertain_times_s=uncertain,
                    period_map=getattr(prepared, "merge_period_map", None),
                    confidence_map=getattr(prepared, "period_confidence_map", None),
                )
            )
        except Exception as exc:
            logger.error(f"Calibration skipped {teacher.shot_id}: {exc}")
            skipped.append({"shot_id": teacher.shot_id, "reason": str(exc)})
    return tuple(result), {"skipped": skipped}


def calibrate(
    *,
    model_path: str | Path,
    pseudo_labels_path: str | Path,
    expert_labels_path: str | Path,
    output_model_path: str | Path,
    output_report_path: str | Path,
    minimum_event_recall: float = 0.90,
) -> dict:
    shots, collection = collect_validation_shots(
        model_path=model_path,
        pseudo_labels_path=pseudo_labels_path,
        expert_labels_path=expert_labels_path,
    )
    if not shots:
        raise RuntimeError("No validation shots were available for threshold calibration")
    thresholds = np.round(np.arange(0.20, 0.801, 0.005), 6)
    selected_threshold, sweep = select_event_threshold(
        shots, thresholds, minimum_event_recall=minimum_event_recall
    )
    selected_metrics = next(
        item for item in sweep if item["threshold"] == selected_threshold
    )
    payload = load_feature_ml_payload(model_path)
    previous_threshold = float(payload["selected_threshold"])
    payload["selected_threshold"] = selected_threshold
    payload["threshold_calibration"] = {
        "method": "validation_final_events_adaptive_period",
        "selection_policy": "minimize_false_events_with_recall_constraint",
        "minimum_event_recall": minimum_event_recall,
        "previous_threshold": previous_threshold,
        "selected_threshold": selected_threshold,
        "minimum_event_recall": minimum_event_recall,
        "pseudo_labels_path": str(pseudo_labels_path),
        "expert_labels_path": str(expert_labels_path),
    }
    output_model = Path(output_model_path)
    output_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, output_model)
    report = {
        "model_path": str(model_path),
        "output_model_path": str(output_model),
        "previous_threshold": previous_threshold,
        "selected_threshold": selected_threshold,
        "selected_metrics": selected_metrics,
        "validation_shots": len(shots),
        **collection,
        "sweep": sweep,
    }
    output_report = Path(output_report_path)
    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        default="data/model_data/feature_ml_posr_sklearn_hgb_core_mhd_precursors.joblib",
    )
    parser.add_argument(
        "--pseudo-labels",
        default="data/dataset/wavelet_pseudo_labels_grouped_v2.json",
    )
    parser.add_argument(
        "--expert-labels", default="data/annotations/expert_events_.json"
    )
    parser.add_argument(
        "--output-model",
        default="data/model_data/experiments/event_threshold_v1/feature_ml_core_mhd_precursors.joblib",
    )
    parser.add_argument(
        "--output-report",
        default="data/process/event_threshold_v1/calibration.json",
    )
    parser.add_argument("--minimum-event-recall", type=float, default=0.90)
    args = parser.parse_args()
    report = calibrate(
        model_path=args.model_path,
        pseudo_labels_path=args.pseudo_labels,
        expert_labels_path=args.expert_labels,
        output_model_path=args.output_model,
        output_report_path=args.output_report,
        minimum_event_recall=args.minimum_event_recall,
    )
    print(json.dumps({
        "previous_threshold": report["previous_threshold"],
        "selected_threshold": report["selected_threshold"],
        "selected_metrics": report["selected_metrics"],
        "skipped": report["skipped"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
