import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from config.channels import get_feature_map_profile
from src.detection.ml.experiments.event_threshold_calibration import (
    CalibrationShot,
    _copy_candidate,
    _effective_event_times,
    select_event_threshold,
)
from src.detection.ml.experiments.sequence_reranker import build_sequence_features
from src.detection.ml.models.feature_ml_detector import (
    FeatureMLCrashDetector,
    load_feature_ml_payload,
)
from src.detection.ml.train.expert_labels import load_expert_labels
from src.detection.ml.train.feature_classifier import _positive_probability
from src.detection.ml.train.pseudo_labels import load_pseudo_labels
from src.detection.utils.pipeline_utils import prepare_shot_for_detection
from src.logger import setup_logger


def _probability_view(
    shots: tuple[CalibrationShot, ...], metadata_key: str
) -> tuple[CalibrationShot, ...]:
    result = []
    for shot in shots:
        candidates = []
        for original in shot.candidates:
            candidate = _copy_candidate(original)
            probability = float(candidate.meta[metadata_key])
            candidate.meta["ml_probability"] = probability
            candidate.score = probability
            candidates.append(candidate)
        result.append(
            CalibrationShot(
                shot_id=shot.shot_id,
                dt=shot.dt,
                downsample=shot.downsample,
                candidates=tuple(candidates),
                event_times_s=shot.event_times_s,
                uncertain_times_s=shot.uncertain_times_s,
                period_map=shot.period_map,
                confidence_map=shot.confidence_map,
            )
        )
    return tuple(result)


def collect_sequence_validation_shots(
    *,
    runtime_model_path: str | Path,
    sequence_model_path: str | Path,
    pseudo_labels_path: str | Path,
    expert_labels_path: str | Path,
) -> tuple[tuple[CalibrationShot, ...], dict]:
    logger = setup_logger(log_to_file=False)
    runtime_payload = load_feature_ml_payload(runtime_model_path)
    sequence_payload = joblib.load(sequence_model_path)
    if sequence_payload.get("status") != "experimental_not_for_runtime":
        raise ValueError("Expected an experimental sequence-reranker artifact")
    if sequence_payload.get("feature_profile") != runtime_payload.get(
        "feature_map_profile"
    ):
        raise ValueError("Sequence and runtime feature profiles differ")
    if list(sequence_payload.get("base_feature_names", ())) != list(
        runtime_payload["feature_schema"]["feature_names"]
    ):
        raise ValueError("Sequence and runtime base feature schemas differ")

    pseudo = load_pseudo_labels(pseudo_labels_path)
    expert_by_id = load_expert_labels(expert_labels_path).by_shot_id()
    config = runtime_payload["proposal_config"]
    downsample = int(runtime_payload["downsample"])
    feature_profile = get_feature_map_profile(runtime_payload["feature_map_profile"])
    scoring_payload = dict(runtime_payload)
    scoring_payload["model"] = sequence_payload["base_model"]
    scoring_payload["selected_threshold"] = 0.0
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
                model_path=runtime_model_path,
                payload=scoring_payload,
                probability_threshold=0.0,
                event_merge_strategy="adaptive_period",
            )
            detector.detect_candidates(prepared)
            candidates = [_copy_candidate(item) for item in detector.last_accepted_candidates]
            if candidates:
                base_probabilities = np.asarray(
                    [item.meta["ml_probability"] for item in candidates], dtype=float
                )
                times = np.asarray([item.time for item in candidates], dtype=float)
                shot_ids = np.asarray([teacher.shot_id] * len(candidates))
                sequence_X = build_sequence_features(
                    base_probabilities,
                    shot_ids,
                    times,
                    {teacher.shot_id: float(prepared.estimated_period)},
                )
                sequence_probabilities = _positive_probability(
                    sequence_payload["sequence_model"], sequence_X
                )
                for candidate, base_probability, sequence_probability in zip(
                    candidates, base_probabilities, sequence_probabilities
                ):
                    candidate.meta["base_ml_probability"] = float(base_probability)
                    candidate.meta["ml_probability"] = float(sequence_probability)
                    candidate.score = float(sequence_probability)
            uncertain = () if expert is None else tuple(
                event.time_s for event in expert.uncertain_events
            )
            result.append(
                CalibrationShot(
                    shot_id=teacher.shot_id,
                    dt=float(detector.dt),
                    downsample=downsample,
                    candidates=tuple(candidates),
                    event_times_s=_effective_event_times(teacher, expert),
                    uncertain_times_s=uncertain,
                    period_map=getattr(prepared, "merge_period_map", None),
                    confidence_map=getattr(prepared, "period_confidence_map", None),
                )
            )
        except Exception as exc:
            logger.error(f"Sequence calibration skipped {teacher.shot_id}: {exc}")
            skipped.append({"shot_id": teacher.shot_id, "reason": str(exc)})
    return tuple(result), {"skipped": skipped}


def calibrate_sequence(
    *,
    runtime_model_path: str | Path,
    sequence_model_path: str | Path,
    pseudo_labels_path: str | Path,
    expert_labels_path: str | Path,
    output_model_path: str | Path,
    output_report_path: str | Path,
    minimum_event_recall: float = 0.90,
) -> dict:
    shots, collection = collect_sequence_validation_shots(
        runtime_model_path=runtime_model_path,
        sequence_model_path=sequence_model_path,
        pseudo_labels_path=pseudo_labels_path,
        expert_labels_path=expert_labels_path,
    )
    if not shots:
        raise RuntimeError("No validation shots were available for sequence calibration")
    thresholds = np.round(np.arange(0.20, 0.996, 0.005), 6)
    selected_threshold, sweep = select_event_threshold(
        shots, thresholds, minimum_event_recall=minimum_event_recall
    )
    base_threshold, base_sweep = select_event_threshold(
        _probability_view(shots, "base_ml_probability"),
        thresholds,
        minimum_event_recall=minimum_event_recall,
    )
    selected_metrics = next(
        item for item in sweep if item["threshold"] == selected_threshold
    )
    base_selected_metrics = next(
        item for item in base_sweep if item["threshold"] == base_threshold
    )
    sequence_payload = joblib.load(sequence_model_path)
    previous_threshold = float(sequence_payload["selected_threshold"])
    sequence_payload["event_selected_threshold"] = selected_threshold
    sequence_payload["event_threshold_calibration"] = {
        "method": "validation_final_events_adaptive_period",
        "selection_policy": "minimize_false_events_with_recall_constraint",
        "minimum_event_recall": minimum_event_recall,
        "previous_threshold": previous_threshold,
        "selected_threshold": selected_threshold,
        "runtime_model_path": str(runtime_model_path),
        "pseudo_labels_path": str(pseudo_labels_path),
        "expert_labels_path": str(expert_labels_path),
    }
    output_model = Path(output_model_path)
    output_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(sequence_payload, output_model)
    report = {
        "sequence_model_path": str(sequence_model_path),
        "runtime_model_path": str(runtime_model_path),
        "output_model_path": str(output_model),
        "previous_threshold": previous_threshold,
        "selected_threshold": selected_threshold,
        "minimum_event_recall": minimum_event_recall,
        "selected_metrics": selected_metrics,
        "embedded_base_selected_threshold": base_threshold,
        "embedded_base_selected_metrics": base_selected_metrics,
        "validation_shots": len(shots),
        **collection,
        "sweep": sweep,
        "embedded_base_sweep": base_sweep,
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
        "--runtime-model",
        default="data/model_data/feature_ml_posr_sklearn_hgb_core_mhd_precursors.joblib",
    )
    parser.add_argument(
        "--sequence-model",
        default="data/model_data/experiments/sequence_v2/sequence_reranker.joblib",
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
        default="data/model_data/experiments/sequence_v2/sequence_reranker_event_calibrated.joblib",
    )
    parser.add_argument(
        "--output-report",
        default="data/process/sequence_v2/sequence_event_calibration.json",
    )
    parser.add_argument("--minimum-event-recall", type=float, default=0.90)
    args = parser.parse_args()
    report = calibrate_sequence(
        runtime_model_path=args.runtime_model,
        sequence_model_path=args.sequence_model,
        pseudo_labels_path=args.pseudo_labels,
        expert_labels_path=args.expert_labels,
        output_model_path=args.output_model,
        output_report_path=args.output_report,
        minimum_event_recall=args.minimum_event_recall,
    )
    print(
        json.dumps(
            {
                "previous_threshold": report["previous_threshold"],
                "selected_threshold": report["selected_threshold"],
                "selected_metrics": report["selected_metrics"],
                "embedded_base_selected_threshold": report[
                    "embedded_base_selected_threshold"
                ],
                "embedded_base_selected_metrics": report[
                    "embedded_base_selected_metrics"
                ],
                "skipped": report["skipped"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
