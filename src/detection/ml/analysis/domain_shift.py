import argparse
import contextlib
import io
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from config.channels import get_feature_map_profile
from src.detection.ml.models.feature_ml_detector import (
    FeatureMLCrashDetector,
    load_feature_ml_payload,
)
from src.detection.ml.train.manifest import ShotRecord
from src.detection.ml.train.pseudo_labels import WaveletLabelConfig, label_prepared_shot
from src.detection.utils.pipeline_utils import prepare_shot_for_detection


class _QuietLogger:
    def info(self, *_args, **_kwargs):
        pass

    def warning(self, *_args, **_kwargs):
        pass

    def error(self, *_args, **_kwargs):
        pass

    def newline(self, *_args, **_kwargs):
        pass


def match_candidate_labels(
    candidate_times_s: np.ndarray,
    event_times_s: np.ndarray,
    tolerance_s: float = 0.30e-3,
) -> np.ndarray:
    candidate_times_s = np.asarray(candidate_times_s, dtype=float)
    event_times_s = np.asarray(event_times_s, dtype=float)
    if not len(event_times_s):
        return np.zeros(len(candidate_times_s), dtype=int)
    distances = np.min(
        np.abs(candidate_times_s[:, None] - event_times_s[None, :]), axis=1
    )
    return (distances <= tolerance_s).astype(int)


def proposal_event_recall(
    candidate_times_s: np.ndarray,
    event_times_s: np.ndarray,
    tolerance_s: float = 0.30e-3,
) -> float | None:
    candidate_times_s = np.asarray(candidate_times_s, dtype=float)
    event_times_s = np.asarray(event_times_s, dtype=float)
    if not len(event_times_s):
        return None
    if not len(candidate_times_s):
        return 0.0
    matched = sum(
        np.min(np.abs(candidate_times_s - event_time)) <= tolerance_s
        for event_time in event_times_s
    )
    return float(matched / len(event_times_s))


def robust_median_shift(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    reference = np.asarray(reference, dtype=float)
    values = np.asarray(values, dtype=float)
    median = np.nanmedian(reference, axis=0)
    q25 = np.nanpercentile(reference, 25, axis=0)
    q75 = np.nanpercentile(reference, 75, axis=0)
    scale = q75 - q25
    fallback = np.nanmedian(np.abs(reference - median), axis=0) * 1.4826
    scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, fallback)
    scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, 1.0)
    return np.abs(np.nanmedian(values, axis=0) - median) / scale


def finite_fraction(values: np.ndarray) -> np.ndarray:
    """Return the observed-value fraction for every feature column."""
    values = np.asarray(values, dtype=float)
    if values.shape[0] == 0:
        return np.zeros(values.shape[1], dtype=float)
    return np.mean(np.isfinite(values), axis=0)


def permutation_ap_importance(
    model,
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_repeats: int = 2,
    random_state: int = 42,
) -> np.ndarray:
    X = np.asarray(X)
    y = np.asarray(y, dtype=int)
    baseline = average_precision_score(y, model.predict_proba(X)[:, 1])
    rng = np.random.default_rng(random_state)
    result = np.zeros(X.shape[1], dtype=float)
    working = X.copy()
    for feature_index in range(X.shape[1]):
        original = working[:, feature_index].copy()
        scores = []
        for _ in range(n_repeats):
            working[:, feature_index] = rng.permutation(original)
            scores.append(
                baseline
                - average_precision_score(y, model.predict_proba(working)[:, 1])
            )
        working[:, feature_index] = original
        result[feature_index] = float(np.mean(scores))
    return result


def _json_number(value):
    value = float(value)
    return value if np.isfinite(value) else None


def _collect_group(
    *,
    group_name: str,
    files: list[Path],
    root: Path,
    runtime_model_path: str,
    sequence_model_path: str,
) -> tuple[list[dict], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    payload = load_feature_ml_payload(runtime_model_path)
    config = payload["proposal_config"]
    downsample = int(payload["downsample"])
    profile = get_feature_map_profile(payload["feature_map_profile"])
    logger = _QuietLogger()
    wavelet_config = WaveletLabelConfig()
    shot_reports = []
    group_features = []
    group_labels = []
    group_base = []
    group_sequence = []

    for path in files:
        relative_path = path.relative_to(root).as_posix()
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
                io.StringIO()
            ):
                prepared = prepare_shot_for_detection(
                    source_dir=str(root),
                    filename=relative_path,
                    logger=logger,
                    channel_name="SXR 50 mkm",
                    channels=list(config["proposal_channels"]),
                    require_sawtooth=False,
                    auto_reference_sxr=True,
                    minimum_snr=2.0,
                    feature_channel_profile=profile,
                    enable_plasma_plateau_gate=True,
                    plateau_level_fraction=float(config["plateau_level_fraction"]),
                    plateau_hold_s=float(config["plateau_hold_s"]),
                    period_min_s=0.5e-3,
                )
            if prepared is None:
                shot_reports.append(
                    {"shot_id": path.stem, "status": "preparation_failed"}
                )
                continue
            record = ShotRecord(
                shot_id=path.stem.casefold(),
                category=group_name,
                relative_path=relative_path,
            )
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
                io.StringIO()
            ):
                teacher = label_prepared_shot(record, prepared, wavelet_config)
                detector = FeatureMLCrashDetector(
                    dt=prepared.dt * downsample,
                    downsample=downsample,
                    model_path=runtime_model_path,
                    payload=payload,
                    sequence_model_path=sequence_model_path,
                )
                detector.detect_candidates(prepared)
                proposals = detector.last_scored_candidates
                features = detector.candidate_feature_matrix(
                    prepared, proposals, period=float(prepared.estimated_period)
                )
            audit = detector.audit_records()
            candidate_times = np.asarray([item["time_s"] for item in audit], dtype=float)
            base_probability = np.asarray(
                [item["base_probability"] for item in audit], dtype=float
            )
            sequence_probability = np.asarray(
                [item["probability"] for item in audit], dtype=float
            )
            event_times = np.asarray([event.time_s for event in teacher.events], dtype=float)
            labels = match_candidate_labels(candidate_times, event_times)
            has_both = len(np.unique(labels)) == 2
            shot_reports.append(
                {
                    "shot_id": path.stem,
                    "relative_path": relative_path,
                    "status": "evaluated",
                    "estimated_period_ms": float(prepared.estimated_period * 1e3),
                    "proposals": int(len(labels)),
                    "wavelet_events": int(len(event_times)),
                    "positive_candidates": int(np.sum(labels)),
                    "proposal_event_recall": proposal_event_recall(
                        candidate_times, event_times
                    ),
                    "base_average_precision": (
                        float(average_precision_score(labels, base_probability))
                        if has_both
                        else None
                    ),
                    "sequence_average_precision": (
                        float(average_precision_score(labels, sequence_probability))
                        if has_both
                        else None
                    ),
                    "base_roc_auc": (
                        float(roc_auc_score(labels, base_probability))
                        if has_both
                        else None
                    ),
                    "sequence_roc_auc": (
                        float(roc_auc_score(labels, sequence_probability))
                        if has_both
                        else None
                    ),
                    "base_probability_positive_median": (
                        _json_number(np.median(base_probability[labels == 1]))
                        if np.any(labels == 1)
                        else None
                    ),
                    "sequence_probability_positive_median": (
                        _json_number(np.median(sequence_probability[labels == 1]))
                        if np.any(labels == 1)
                        else None
                    ),
                }
            )
            group_features.append(features)
            group_labels.append(labels)
            group_base.append(base_probability)
            group_sequence.append(sequence_probability)
        except Exception as exc:
            shot_reports.append(
                {"shot_id": path.stem, "status": "error", "error": str(exc)}
            )
    n_features = len(payload["feature_schema"]["feature_names"])
    return (
        shot_reports,
        np.vstack(group_features) if group_features else np.empty((0, n_features)),
        np.concatenate(group_labels) if group_labels else np.empty(0, dtype=int),
        np.concatenate(group_base) if group_base else np.empty(0),
        np.concatenate(group_sequence) if group_sequence else np.empty(0),
    )


def _mean_available(reports: list[dict], key: str) -> float | None:
    values = [item[key] for item in reports if item.get(key) is not None]
    return float(np.mean(values)) if values else None


def _group_summary(
    reports: list[dict], labels: np.ndarray, base: np.ndarray, sequence: np.ndarray
) -> dict:
    valid = [item for item in reports if item.get("status") == "evaluated"]
    both = len(np.unique(labels)) == 2
    return {
        "files": len(reports),
        "evaluated": len(valid),
        "failed": len(reports) - len(valid),
        "proposals": int(len(labels)),
        "wavelet_positive_candidates": int(np.sum(labels)),
        "mean_shot_proposal_event_recall": _mean_available(
            valid, "proposal_event_recall"
        ),
        "mean_shot_base_average_precision": _mean_available(
            valid, "base_average_precision"
        ),
        "mean_shot_sequence_average_precision": _mean_available(
            valid, "sequence_average_precision"
        ),
        "pooled_base_average_precision": (
            float(average_precision_score(labels, base)) if both else None
        ),
        "pooled_sequence_average_precision": (
            float(average_precision_score(labels, sequence)) if both else None
        ),
        "positive_base_probability_median": (
            _json_number(np.median(base[labels == 1])) if np.any(labels == 1) else None
        ),
        "positive_sequence_probability_median": (
            _json_number(np.median(sequence[labels == 1]))
            if np.any(labels == 1)
            else None
        ),
    }


def run_diagnostics(
    *,
    source_dir: str | Path,
    runtime_model_path: str,
    sequence_model_path: str,
    training_features_path: str,
    output_dir: str | Path,
) -> dict:
    root = Path(source_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    groups = {
        name: sorted((root / name).glob("**/*.SHT"))
        for name in ("39", "44")
    }
    collected = {
        name: _collect_group(
            group_name=name,
            files=files,
            root=root,
            runtime_model_path=runtime_model_path,
            sequence_model_path=sequence_model_path,
        )
        for name, files in groups.items()
    }
    training = np.load(training_features_path, allow_pickle=False)
    X_train = training["X_train"]
    y_train = training["y_train"].astype(int)
    X_validation = training["X_validation"]
    y_validation = training["y_validation"].astype(int)
    feature_names = training["feature_names"].astype(str)
    sequence_payload = joblib.load(sequence_model_path)
    base_model = sequence_payload["base_model"]
    rng = np.random.default_rng(42)
    sample = rng.choice(
        len(X_validation), size=min(5000, len(X_validation)), replace=False
    )
    importance = permutation_ap_importance(
        base_model,
        X_validation[sample],
        y_validation[sample],
        n_repeats=2,
        random_state=42,
    )
    train_positive = X_train[y_train == 1]
    shifts = {}
    availability = {}
    for name, (_, features, labels, _, _) in collected.items():
        positive = features[labels == 1]
        shifts[name] = robust_median_shift(train_positive, positive)
        availability[name] = finite_fraction(positive)
    # A negative permutation delta is sampling noise, not evidence that the
    # model relies on the column. Only a reproducible AP loss can make a
    # shifted feature diagnostically important.
    positive_importance = np.maximum(importance, 0.0)
    importance_scale = positive_importance / max(
        float(np.max(positive_importance)), 1e-12
    )
    # A missing diagnostic is useful to report, but it must not become a
    # numerical "shift". Rank only columns observed in both external groups.
    common = (availability["39"] > 0.5) & (availability["44"] > 0.5)
    shift_excess = np.nan_to_num(
        shifts["39"] - shifts["44"], nan=0.0, posinf=0.0, neginf=0.0
    )
    diagnostic_score = importance_scale * np.maximum(shift_excess, 0.0) * common
    top = np.argsort(diagnostic_score)[::-1][:20]

    report = {
        "source_dir": str(root),
        "runtime_model_path": runtime_model_path,
        "sequence_model_path": sequence_model_path,
        "training_features_path": training_features_path,
        "wavelet_role": "diagnostic_reference_only",
        "groups": {},
        "top_shifted_important_features": [
            {
                "feature": str(feature_names[index]),
                "permutation_importance_ap": float(importance[index]),
                "positive_shift_39_iqr": float(shifts["39"][index]),
                "positive_shift_44_iqr": float(shifts["44"][index]),
                "availability_39": float(availability["39"][index]),
                "availability_44": float(availability["44"][index]),
                "diagnostic_score": float(diagnostic_score[index]),
            }
            for index in top
        ],
    }
    for name, (shot_reports, features, labels, base, sequence) in collected.items():
        report["groups"][name] = {
            "summary": _group_summary(shot_reports, labels, base, sequence),
            "shots": shot_reports,
        }

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for axis, probability_name, position in (
        (axes[0], "base", 3),
        (axes[1], "sequence", 4),
    ):
        for name, color in (("39", "tab:orange"), ("44", "tab:blue")):
            labels = collected[name][2]
            probabilities = collected[name][position]
            positive = probabilities[labels == 1]
            axis.hist(
                positive,
                bins=np.linspace(0, 1, 41),
                density=True,
                histtype="step",
                linewidth=2,
                color=color,
                label=f"{name}: wavelet-positive",
            )
        axis.set_title(f"{probability_name.capitalize()} probability")
        axis.set_xlabel("probability")
        axis.set_ylabel("density")
        axis.grid(alpha=0.2)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output / "positive_probability_shift.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 7))
    labels_top = [feature_names[index] for index in top][::-1]
    positions = np.arange(len(top))
    ax.barh(positions - 0.18, shifts["39"][top][::-1], height=0.36, label="39")
    ax.barh(positions + 0.18, shifts["44"][top][::-1], height=0.36, label="44")
    ax.set_yticks(positions, labels_top, fontsize=8)
    ax.set_xlabel("absolute median shift relative to train positives, train IQR")
    ax.set_title("Important features shifted on wavelet-positive candidates")
    ax.grid(axis="x", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "important_feature_shift.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    for name, color, marker in (("39", "tab:orange", "o"), ("44", "tab:blue", "s")):
        valid = [
            item
            for item in report["groups"][name]["shots"]
            if item.get("sequence_average_precision") is not None
        ]
        ax.scatter(
            [item["base_average_precision"] for item in valid],
            [item["sequence_average_precision"] for item in valid],
            label=name,
            color=color,
            marker=marker,
            alpha=0.8,
        )
    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    ax.set(xlabel="base AP", ylabel="sequence AP", xlim=(0, 1), ylim=(0, 1))
    ax.set_title("Per-shot ranking against the wavelet diagnostic reference")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "per_shot_ranking.png", dpi=160)
    plt.close(fig)

    report_path = output / "domain_shift_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", default="data/holdout")
    parser.add_argument(
        "--runtime-model",
        default="data/model_data/feature_ml_posr_sklearn_hgb_core_mhd_precursors.joblib",
    )
    parser.add_argument(
        "--sequence-model",
        default="data/model_data/experiments/sequence_v2/sequence_reranker_event_calibrated.joblib",
    )
    parser.add_argument(
        "--training-features",
        default="data/dataset/experiments/sequence_v1/feature_candidates_posr_core_mhd_precursors.npz",
    )
    parser.add_argument(
        "--output-dir", default="data/process/domain_shift_39_44"
    )
    args = parser.parse_args()
    report = run_diagnostics(
        source_dir=args.source_dir,
        runtime_model_path=args.runtime_model,
        sequence_model_path=args.sequence_model,
        training_features_path=args.training_features,
        output_dir=args.output_dir,
    )
    print(json.dumps({
        name: values["summary"] for name, values in report["groups"].items()
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
