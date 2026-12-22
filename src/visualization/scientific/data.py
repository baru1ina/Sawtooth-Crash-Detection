from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Optional

import joblib
import matplotlib
import numpy as np
import scipy
import sklearn
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.detection.ml.experiments.event_threshold_calibration import CalibrationShot
from src.detection.ml.experiments.sequence_event_calibration import (
    collect_sequence_validation_shots,
)
from src.detection.ml.models.feature_ml_detector import load_feature_ml_payload
from src.detection.ml.train.expert_labels import load_expert_labels
from src.detection.ml.train.pseudo_labels import load_pseudo_labels
from src.visualization.scientific.metrics import (
    event_metrics, event_pr_sweep, filter_reviewed, timing_summary,
    threshold_events,
)


DEFAULT_EXPERT = "data/annotations/expert_events_.json"
DEFAULT_PSEUDO = "data/dataset/wavelet_pseudo_labels_grouped_v2.json"
DEFAULT_BASE_MODEL = "data/model_data/feature_ml_posr_sklearn_hgb_core_mhd_precursors.joblib"
DEFAULT_SEQUENCE_MODEL = (
    "data/model_data/experiments/sequence_v2/sequence_reranker_event_calibrated.joblib"
)


@dataclass(frozen=True)
class PublicationDataset:
    shots: tuple[CalibrationShot, ...]
    intervals_by_shot: dict[str, tuple[tuple[float, float], ...]]
    expert_by_shot: dict[str, tuple[float, ...]]
    wavelet_by_shot: dict[str, tuple[float, ...]]
    relative_path_by_shot: dict[str, str]
    channel_by_shot: dict[str, str]
    metadata: dict


def _require_files(paths) -> None:
    missing = [str(path) for path in map(Path, paths) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required publication artifacts are missing: " + ", ".join(missing))


def _sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_publication_dataset(
    *, runtime_model_path=DEFAULT_BASE_MODEL, sequence_model_path=DEFAULT_SEQUENCE_MODEL,
    pseudo_labels_path=DEFAULT_PSEUDO, expert_labels_path=DEFAULT_EXPERT,
) -> PublicationDataset:
    """Run existing model scoring once and retain expert-only evaluation views."""
    _require_files((runtime_model_path, sequence_model_path, pseudo_labels_path, expert_labels_path))
    shots, collection = collect_sequence_validation_shots(
        runtime_model_path=runtime_model_path,
        sequence_model_path=sequence_model_path,
        pseudo_labels_path=pseudo_labels_path,
        expert_labels_path=expert_labels_path,
    )
    expert = load_expert_labels(expert_labels_path).by_shot_id()
    pseudo = load_pseudo_labels(pseudo_labels_path)
    teacher = {item.shot_id: item for item in pseudo.validation}
    intervals = {
        shot_id: tuple((x.start_s, x.end_s) for x in label.reviewed_intervals)
        for shot_id, label in expert.items()
    }
    expert_events = {
        shot_id: tuple(x.time_s for x in label.positive_events)
        for shot_id, label in expert.items()
    }
    wavelet = {
        shot_id: filter_reviewed((x.time_s for x in item.events), intervals.get(shot_id, ()))
        for shot_id, item in teacher.items()
    }
    sequence_payload = joblib.load(sequence_model_path)
    calibration_report = Path("data/process/sequence_v2/sequence_event_calibration.json")
    report = (json.loads(calibration_report.read_text(encoding="utf-8"))
              if calibration_report.is_file() else {})
    return PublicationDataset(
        shots=shots,
        intervals_by_shot={s.shot_id: intervals.get(s.shot_id, ()) for s in shots},
        expert_by_shot={s.shot_id: expert_events.get(s.shot_id, ()) for s in shots},
        wavelet_by_shot={s.shot_id: wavelet.get(s.shot_id, ()) for s in shots},
        relative_path_by_shot={s.shot_id: teacher[s.shot_id].relative_path for s in shots},
        channel_by_shot={s.shot_id: teacher[s.shot_id].channel for s in shots},
        metadata={
            "protocol": "expert_only_reviewed_intervals",
            "validation_shots": len(shots),
            "expert_events": sum(len(expert_events.get(s.shot_id, ())) for s in shots),
            "tolerance_s": 0.30e-3,
            "runtime_model_path": str(runtime_model_path),
            "sequence_model_path": str(sequence_model_path),
            "runtime_model_sha256": _sha256(runtime_model_path),
            "sequence_model_sha256": _sha256(sequence_model_path),
            "pseudo_labels_path": str(pseudo_labels_path),
            "expert_labels_path": str(expert_labels_path),
            "pseudo_labels_sha256": _sha256(pseudo_labels_path),
            "expert_labels_sha256": _sha256(expert_labels_path),
            "sequence_working_threshold": float(sequence_payload["event_selected_threshold"]),
            "base_working_threshold": float(report.get(
                "embedded_base_selected_threshold", sequence_payload.get("selected_threshold", 0.5)
            )),
            "label_provenance_note": (
                "Expert coordinates may include times initially proposed by the wavelet "
                "detector and subsequently reviewed by an expert."
            ),
            "collection": collection,
            "library_versions": {"matplotlib": matplotlib.__version__,
                                 "numpy": np.__version__, "scipy": scipy.__version__,
                                 "scikit_learn": sklearn.__version__},
        },
    )


def save_publication_dataset(dataset: PublicationDataset, path) -> Path:
    output = Path(path); output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dataset, output)
    return output


def _refresh_cached_label_views(
    dataset: PublicationDataset,
    *,
    expert_labels_path: str,
    pseudo_labels_path: str,
) -> None:
    """Refresh mutable annotation views without recomputing model scores."""
    expert = load_expert_labels(expert_labels_path).by_shot_id()
    pseudo = load_pseudo_labels(pseudo_labels_path)
    teacher = {item.shot_id: item for item in pseudo.validation}
    shot_ids = tuple(shot.shot_id for shot in dataset.shots)
    intervals = {
        shot_id: tuple(
            (interval.start_s, interval.end_s)
            for interval in expert[shot_id].reviewed_intervals
        ) if shot_id in expert else ()
        for shot_id in shot_ids
    }
    expert_events = {
        shot_id: tuple(
            event.time_s for event in expert[shot_id].positive_events
        ) if shot_id in expert else ()
        for shot_id in shot_ids
    }
    wavelet = {
        shot_id: filter_reviewed(
            (event.time_s for event in teacher[shot_id].events),
            intervals[shot_id],
        ) if shot_id in teacher else ()
        for shot_id in shot_ids
    }
    object.__setattr__(dataset, "intervals_by_shot", intervals)
    object.__setattr__(dataset, "expert_by_shot", expert_events)
    object.__setattr__(dataset, "wavelet_by_shot", wavelet)
    object.__setattr__(dataset, "relative_path_by_shot", {
        shot_id: teacher[shot_id].relative_path
        for shot_id in shot_ids if shot_id in teacher
    })
    object.__setattr__(dataset, "channel_by_shot", {
        shot_id: teacher[shot_id].channel
        for shot_id in shot_ids if shot_id in teacher
    })
    dataset.metadata.update({
        "expert_labels_path": str(expert_labels_path),
        "pseudo_labels_path": str(pseudo_labels_path),
        "expert_labels_sha256": _sha256(expert_labels_path),
        "pseudo_labels_sha256": _sha256(pseudo_labels_path),
        "expert_events": sum(len(values) for values in expert_events.values()),
    })


def load_or_build_dataset(path, **kwargs) -> PublicationDataset:
    cache = Path(path)
    if cache.is_file():
        value = joblib.load(cache)
        if not isinstance(value, PublicationDataset):
            raise ValueError(f"Unexpected publication cache at {cache}")
        runtime_model = kwargs.get("runtime_model_path", DEFAULT_BASE_MODEL)
        sequence_model = kwargs.get("sequence_model_path", DEFAULT_SEQUENCE_MODEL)
        expert_labels = kwargs.get("expert_labels_path", DEFAULT_EXPERT)
        pseudo_labels = kwargs.get("pseudo_labels_path", DEFAULT_PSEUDO)
        _refresh_cached_label_views(
            value,
            expert_labels_path=expert_labels,
            pseudo_labels_path=pseudo_labels,
        )
        value.metadata.update({
            "runtime_model_sha256": _sha256(runtime_model),
            "sequence_model_sha256": _sha256(sequence_model),
            "library_versions": {"matplotlib": matplotlib.__version__,
                                 "numpy": np.__version__, "scipy": scipy.__version__,
                                 "scikit_learn": sklearn.__version__},
        })
        joblib.dump(value, cache)
        return value
    return joblib.load(save_publication_dataset(build_publication_dataset(**kwargs), cache))


def candidate_pr_data(profile: str, dataset_path: str, model_path: str) -> dict:
    _require_files((dataset_path, model_path))
    arrays = np.load(dataset_path, allow_pickle=False)
    payload = load_feature_ml_payload(model_path)
    X = arrays["X_validation"]
    y = arrays["y_validation"].astype(int)
    model = payload["model"]
    score = (np.asarray(model.predict_proba(X))[:, 1] if hasattr(model, "predict_proba")
             else np.asarray(model.predict(X), dtype=float))
    precision, recall, thresholds = precision_recall_curve(y, score)
    working = float(payload["selected_threshold"])
    predicted = score >= working
    tp = int(np.sum(predicted & (y == 1))); fp = int(np.sum(predicted & (y == 0)))
    fn = int(np.sum(~predicted & (y == 1)))
    return {
        "profile": profile, "feature_count": int(X.shape[1]),
        "precision": precision, "recall": recall, "thresholds": thresholds,
        "average_precision": float(average_precision_score(y, score)),
        "working_threshold": working,
        "working_precision": tp / (tp + fp) if tp + fp else 0.0,
        "working_recall": tp / (tp + fn) if tp + fn else 0.0,
        "samples": int(len(y)), "positive_samples": int(np.sum(y == 1)),
        "dataset_path": dataset_path, "model_path": model_path,
    }


def default_threshold_grid(dataset: PublicationDataset, key: str) -> np.ndarray:
    scores = np.asarray([float(c.meta[key]) for s in dataset.shots for c in s.candidates])
    if len(scores) == 0:
        return np.asarray([0.0, 1.0])
    quantiles = np.quantile(scores, np.linspace(0, 1, 151))
    return np.unique(np.r_[0.0, quantiles, 1.0])


def event_curves(dataset: PublicationDataset) -> dict[str, list[dict]]:
    base_thresholds = np.unique(np.r_[
        default_threshold_grid(dataset, "base_ml_probability"),
        float(dataset.metadata["base_working_threshold"]),
    ])
    sequence_thresholds = np.unique(np.r_[
        default_threshold_grid(dataset, "ml_probability"),
        float(dataset.metadata["sequence_working_threshold"]),
    ])
    return {
        "feature_ml": event_pr_sweep(
            dataset.shots, dataset.intervals_by_shot, dataset.expert_by_shot,
            base_thresholds, "base_ml_probability",
        ),
        "feature_ml_sequence": event_pr_sweep(
            dataset.shots, dataset.intervals_by_shot, dataset.expert_by_shot,
            sequence_thresholds, "ml_probability",
        ),
    }


def detections_at_working_points(dataset: PublicationDataset) -> dict[str, dict[str, tuple[float, ...]]]:
    base_t = float(dataset.metadata["base_working_threshold"])
    seq_t = float(dataset.metadata["sequence_working_threshold"])
    return {
        "wavelet": dict(dataset.wavelet_by_shot),
        "feature_ml": {s.shot_id: threshold_events(
            s, base_t, "base_ml_probability", dataset.intervals_by_shot[s.shot_id]
        ) for s in dataset.shots},
        "feature_ml_sequence": {s.shot_id: threshold_events(
            s, seq_t, "ml_probability", dataset.intervals_by_shot[s.shot_id]
        ) for s in dataset.shots},
    }


def timing_results(dataset: PublicationDataset) -> tuple[dict[str, list[float]], dict[str, dict]]:
    detections = detections_at_working_points(dataset)
    errors: dict[str, list[float]] = {name: [] for name in detections}
    for name, by_shot in detections.items():
        for shot_id, times in by_shot.items():
            matched = event_metrics(times, dataset.expert_by_shot.get(shot_id, ())).matches
            errors[name].extend(pair.error_s for pair in matched)
    return errors, {name: timing_summary(values) for name, values in errors.items()}


def write_json(value, path) -> Path:
    output = Path(path); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output
