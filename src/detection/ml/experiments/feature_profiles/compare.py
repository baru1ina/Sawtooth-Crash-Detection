import argparse
import json
from pathlib import Path
from typing import Iterable

from config.channels import FEATURE_MAP_PROFILES, get_feature_map_profile
from config.path import (
    DEFAULT_EXPERT_LABELS_PATH,
    DEFAULT_PSEUDO_LABELS_PATH,
    FEATURE_ML_PROFILES,
    feature_ml_artifact_paths,
    feature_profile_comparison_path,
)
from src.detection.ml.multichannel_features import MultichannelFeatureBuilder
from src.detection.ml.train.feature_classifier import (
    save_feature_dataset,
    save_model,
    save_report,
    train_feature_classifier,
)
from src.detection.ml.train.feature_ml_pipeline import (
    FeatureMLTrainingArtifacts,
    train_feature_ml_from_pseudo_labels,
)


_METRIC_KEYS = (
    "samples",
    "positive_samples",
    "negative_samples",
    "precision",
    "candidate_recall",
    "specificity",
    "f1",
    "teacher_event_recall",
    "average_precision",
    "roc_auc",
)


def _global_metrics(metrics: dict) -> dict:
    return {key: metrics.get(key) for key in _METRIC_KEYS}


def _profile_summary(
    profile: str,
    report: dict,
    artifacts: dict[str, str],
) -> dict:
    selected = report["metrics_at_selected_threshold"]
    return {
        "profile": profile,
        "feature_schema_version": int(report["feature_schema"]["schema_version"]),
        "feature_count": len(report["feature_names"]),
        "selected_threshold": float(report["selected_threshold"]),
        "train": _global_metrics(selected["train"]),
        "validation": _global_metrics(selected["validation"]),
        "artifacts": artifacts,
    }


def _format_metric(value) -> str:
    return "—" if value is None else f"{float(value):.4f}"


def _render_markdown(summary: dict) -> str:
    lines = [
        "# Сравнение профилей признаков",
        "",
        "Все профили обучены на одном candidate dataset и одном split по разрядам.",
        "Статистика приведена целиком по validation без разбивки по категориям.",
        "",
        "| Профиль | Признаки | Порог | F1 | Precision | Candidate recall | "
        "Specificity | Teacher-event recall | AP | ROC AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in summary["results"]:
        metrics = result["validation"]
        lines.append(
            "| {profile} | {features} | {threshold} | {f1} | {precision} | "
            "{recall} | {specificity} | {teacher_recall} | {ap} | {roc_auc} |".format(
                profile=result["profile"],
                features=result["feature_count"],
                threshold=_format_metric(result["selected_threshold"]),
                f1=_format_metric(metrics["f1"]),
                precision=_format_metric(metrics["precision"]),
                recall=_format_metric(metrics["candidate_recall"]),
                specificity=_format_metric(metrics["specificity"]),
                teacher_recall=_format_metric(metrics["teacher_event_recall"]),
                ap=_format_metric(metrics["average_precision"]),
                roc_auc=_format_metric(metrics["roc_auc"]),
            )
        )
    return "\n".join(lines) + "\n"


def _train_profile_on_dataset(dataset, logger, backend: str, random_state: int, profile: str):
    feature_builder = MultichannelFeatureBuilder(get_feature_map_profile(profile))
    model, train_rows, validation_rows, report = train_feature_classifier(
        dataset,
        logger=logger,
        backend=backend,
        random_state=random_state,
        feature_builder=feature_builder,
    )
    paths = feature_ml_artifact_paths(
        dataset.config.proposal_source,
        report["backend"],
        profile,
    )
    features_path = save_feature_dataset(
        train_rows,
        validation_rows,
        paths["features"],
        feature_builder=feature_builder,
    )
    effective_dt = dataset.config.downsample * next(
        shot.dt_s
        for shot in dataset.train + dataset.validation
        if shot.dt_s is not None
    )
    model_path = save_model(
        model,
        report,
        paths["model"],
        effective_dt,
        feature_builder=feature_builder,
    )
    metrics_path = save_report(report, paths["metrics"])
    return report, {
        "features": features_path.as_posix(),
        "model": model_path.as_posix(),
        "metrics": metrics_path.as_posix(),
    }


def compare_feature_profiles(
    logger,
    profiles: Iterable[str] = FEATURE_ML_PROFILES,
    pseudo_labels_path: str | Path = DEFAULT_PSEUDO_LABELS_PATH,
    expert_labels_path: str | Path | None = DEFAULT_EXPERT_LABELS_PATH,
    source_dir: str | Path | None = None,
    proposal_source: str = "posr",
    backend: str = "sklearn_hgb",
    downsample: int = 5,
    proposal_threshold: float = 1.0,
    proposal_coincidence_window_s: float = 0.10e-3,
    event_merge_window_s: float = 0.50e-3,
    cpd_penalty: float = 3.0,
    cpd_model: str = "rbf",
    plateau_level_fraction: float = 0.8,
    plateau_hold_s: float = 0.5e-3,
    random_state: int = 42,
    output_path: str | Path | None = None,
    debug: bool = False,
) -> dict:
    profiles = tuple(dict.fromkeys(str(profile) for profile in profiles))
    if not profiles:
        raise ValueError("At least one feature profile is required")
    unknown = tuple(profile for profile in profiles if profile not in FEATURE_MAP_PROFILES)
    if unknown:
        raise ValueError(f"Unknown feature profiles: {unknown}")

    first_profile = profiles[0]
    first: FeatureMLTrainingArtifacts = train_feature_ml_from_pseudo_labels(
        logger=logger,
        pseudo_labels_path=pseudo_labels_path,
        expert_labels_path=expert_labels_path,
        source_dir=source_dir,
        backend=backend,
        random_state=random_state,
        downsample=downsample,
        posr_threshold=proposal_threshold,
        proposal_source=proposal_source,
        cpd_penalty=cpd_penalty,
        cpd_model=cpd_model,
        proposal_coincidence_window_s=proposal_coincidence_window_s,
        event_merge_window_s=event_merge_window_s,
        feature_profile=first_profile,
        plateau_level_fraction=plateau_level_fraction,
        plateau_hold_s=plateau_hold_s,
        debug=debug,
    )
    first_artifacts = {
        "features": first.features_path.as_posix(),
        "model": first.model_path.as_posix(),
        "metrics": first.metrics_path.as_posix(),
    }
    results = [_profile_summary(first_profile, first.report, first_artifacts)]

    for profile in profiles[1:]:
        logger.info(f"Training feature profile {profile!r} on shared candidates")
        report, artifacts = _train_profile_on_dataset(
            first.dataset,
            logger,
            backend,
            random_state,
            profile,
        )
        results.append(_profile_summary(profile, report, artifacts))

    summary = {
        "schema_version": 1,
        "proposal_source": first.dataset.config.proposal_source,
        "backend": first.report["backend"],
        "random_state": random_state,
        "candidate_dataset_summary": first.dataset.summary(),
        "results": results,
    }
    output = Path(
        output_path
        or feature_profile_comparison_path(proposal_source, first.report["backend"])
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    markdown_path = output.with_suffix(".md")
    markdown_path.write_text(_render_markdown(summary), encoding="utf-8")
    summary["output_json"] = output.as_posix()
    summary["output_markdown"] = markdown_path.as_posix()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and compare feature-ML profiles on one shared split"
    )
    parser.add_argument(
        "--profiles",
        nargs="+",
        choices=FEATURE_ML_PROFILES,
        default=FEATURE_ML_PROFILES,
    )
    parser.add_argument("--pseudo-labels", default=DEFAULT_PSEUDO_LABELS_PATH)
    parser.add_argument("--expert-labels", default=DEFAULT_EXPERT_LABELS_PATH)
    parser.add_argument("--source-dir", default=None)
    parser.add_argument(
        "--proposal-source",
        choices=("posr", "cpd", "hybrid"),
        default="posr",
    )
    parser.add_argument("--backend", default="sklearn_hgb")
    parser.add_argument("--downsample", type=int, default=5)
    parser.add_argument("--proposal-threshold", type=float, default=1.0)
    parser.add_argument("--proposal-coincidence-window", type=float, default=0.10e-3)
    parser.add_argument("--event-merge-window", type=float, default=0.50e-3)
    parser.add_argument("--cpd-penalty", type=float, default=3.0)
    parser.add_argument("--cpd-model", default="rbf")
    parser.add_argument("--plateau-level-fraction", type=float, default=0.8)
    parser.add_argument("--plateau-hold", type=float, default=0.5e-3)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output", default=None)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    from src.logger import setup_logger

    result = compare_feature_profiles(
        logger=setup_logger(log_to_file=False),
        profiles=args.profiles,
        pseudo_labels_path=args.pseudo_labels,
        expert_labels_path=args.expert_labels,
        source_dir=args.source_dir,
        proposal_source=args.proposal_source,
        backend=args.backend,
        downsample=args.downsample,
        proposal_threshold=args.proposal_threshold,
        proposal_coincidence_window_s=args.proposal_coincidence_window,
        event_merge_window_s=args.event_merge_window,
        cpd_penalty=args.cpd_penalty,
        cpd_model=args.cpd_model,
        plateau_level_fraction=args.plateau_level_fraction,
        plateau_hold_s=args.plateau_hold,
        random_state=args.random_state,
        output_path=args.output,
        debug=args.debug,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
