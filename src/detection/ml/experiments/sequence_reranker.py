import argparse
from collections import Counter
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

from src.detection.ml.experiments.sequence_types import ColumnSubsetClassifier
from src.detection.ml.train.feature_classifier import _make_model, _positive_probability


SEQUENCE_SCHEMA_VERSION = 1
SEQUENCE_FEATURE_NAMES = (
    "base_probability",
    "position_fraction",
    "previous_raw_gap_over_period",
    "next_raw_gap_over_period",
    "left_period_support",
    "right_period_support",
    "left_period_gap_ratio",
    "right_period_gap_ratio",
    "period_bridge_support",
    "period_bridge_symmetry",
    "left_double_period_support",
    "right_double_period_support",
    "local_probability_rank",
    "local_probability_mean",
    "local_probability_max",
    "candidate_density_per_period",
)


def _nonconstant_columns(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    keep = np.zeros(X.shape[1], dtype=bool)
    for index in range(X.shape[1]):
        finite = X[np.isfinite(X[:, index]), index]
        keep[index] = len(finite) >= 2 and float(np.min(finite)) != float(np.max(finite))
    if not np.any(keep):
        raise ValueError("Training fold has no non-constant features")
    return keep


def shot_series(shot_id: str) -> str:
    value = str(shot_id).strip().casefold()
    number = value[3:] if value.startswith("sht") else value
    return number[:3]


def _best_in_window(
    times: np.ndarray,
    probabilities: np.ndarray,
    index: int,
    period: float,
    low_factor: float,
    high_factor: float,
    direction: int,
) -> tuple[float, float]:
    center = float(times[index])
    if direction < 0:
        start = np.searchsorted(times, center - high_factor * period, side="left")
        stop = np.searchsorted(times, center - low_factor * period, side="right")
    else:
        start = np.searchsorted(times, center + low_factor * period, side="left")
        stop = np.searchsorted(times, center + high_factor * period, side="right")
    if start >= stop:
        return 0.0, np.nan
    best = int(start + np.argmax(probabilities[start:stop]))
    return (
        float(probabilities[best]),
        abs(float(times[best]) - center) / period,
    )


def build_sequence_features(
    probabilities: np.ndarray,
    shot_ids: np.ndarray,
    candidate_times_s: np.ndarray,
    periods_by_shot: dict[str, float],
) -> np.ndarray:
    """Create label-free temporal context for every raw candidate."""

    probabilities = np.asarray(probabilities, dtype=float)
    shot_ids = np.asarray(shot_ids).astype(str)
    candidate_times_s = np.asarray(candidate_times_s, dtype=float)
    if not (len(probabilities) == len(shot_ids) == len(candidate_times_s)):
        raise ValueError("Sequence feature inputs must have equal length")
    if np.any(~np.isfinite(probabilities)):
        raise ValueError("Base probabilities must be finite")

    result = np.full((len(probabilities), len(SEQUENCE_FEATURE_NAMES)), np.nan)
    for shot_id in sorted(set(shot_ids)):
        shot_rows = np.flatnonzero(shot_ids == shot_id)
        order = np.argsort(candidate_times_s[shot_rows], kind="stable")
        rows = shot_rows[order]
        times = candidate_times_s[rows]
        probs = probabilities[rows]
        period = float(periods_by_shot.get(shot_id, np.nan))
        if not np.isfinite(period) or period <= 0:
            raise ValueError(f"Missing positive period for {shot_id}")

        for local_index, row in enumerate(rows):
            center = float(times[local_index])
            previous_gap = (
                (center - float(times[local_index - 1])) / period
                if local_index > 0
                else np.nan
            )
            next_gap = (
                (float(times[local_index + 1]) - center) / period
                if local_index + 1 < len(times)
                else np.nan
            )
            left_support, left_gap = _best_in_window(
                times, probs, local_index, period, 0.45, 1.55, -1
            )
            right_support, right_gap = _best_in_window(
                times, probs, local_index, period, 0.45, 1.55, 1
            )
            left_double, _ = _best_in_window(
                times, probs, local_index, period, 1.55, 2.55, -1
            )
            right_double, _ = _best_in_window(
                times, probs, local_index, period, 1.55, 2.55, 1
            )
            local_start = int(np.searchsorted(times, center - 0.30 * period, side="left"))
            local_stop = int(np.searchsorted(times, center + 0.30 * period, side="right"))
            local_probs = probs[local_start:local_stop]
            density_start = int(np.searchsorted(times, center - period, side="left"))
            density_stop = int(np.searchsorted(times, center + period, side="right"))
            symmetry = (
                abs(left_gap - right_gap) / max(left_gap + right_gap, 1e-12)
                if np.isfinite(left_gap) and np.isfinite(right_gap)
                else np.nan
            )
            result[row] = (
                probs[local_index],
                local_index / max(len(times) - 1, 1),
                previous_gap,
                next_gap,
                left_support,
                right_support,
                left_gap,
                right_gap,
                min(left_support, right_support),
                symmetry,
                left_double,
                right_double,
                float(np.mean(local_probs <= probs[local_index])),
                float(np.mean(local_probs)),
                float(np.max(local_probs)),
                float(density_stop - density_start),
            )
    return result


def _load_rows(path: str | Path, split: str) -> dict[str, np.ndarray]:
    payload = np.load(path, allow_pickle=False)
    return {
        "X": payload[f"X_{split}"],
        "y": payload[f"y_{split}"].astype(int),
        "shot_ids": payload[f"{split}_shot_ids"].astype(str),
        "categories": payload[f"{split}_categories"].astype(str),
        "times": payload[f"{split}_candidate_times_s"].astype(float),
        "sources": payload[f"{split}_label_sources"].astype(str),
        "feature_names": payload["feature_names"].astype(str),
        "feature_profile": str(payload["feature_profile"]),
    }


def _candidate_metadata(
    path: str | Path,
    split: str,
    rows: dict[str, np.ndarray],
) -> tuple[dict[str, float], np.ndarray, dict[str, int], np.ndarray]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    synthetic_score = float(payload["config"]["threshold"])
    periods: dict[str, float] = {}
    event_counts: dict[str, int] = {}
    flat_ids: list[str] = []
    flat_times: list[float] = []
    event_keys: list[str] = []
    injected: list[bool] = []
    for shot in payload[split]:
        if shot["status"] != "candidates_built" or not shot["candidates"]:
            continue
        shot_id = str(shot["shot_id"]).casefold()
        periods[shot_id] = float(shot["estimated_period_s"])
        event_counts[shot_id] = int(shot.get("teacher_event_count", 0))
        for candidate in shot["candidates"]:
            flat_ids.append(shot_id)
            flat_times.append(float(candidate["time_s"]))
            metadata = candidate.get("metadata", {})
            # New candidate files carry an explicit marker.  The strict legacy
            # signature keeps already-built experiments auditable without
            # silently counting expert-injected proposals at validation time.
            legacy_injected = (
                int(candidate["label"]) == 1
                and metadata.get("proposal_count") == 1
                and metadata.get("time_spread_s") == 0
                and metadata.get("source_scores") == [synthetic_score]
            )
            injected.append(
                bool(metadata.get("injected_expert_candidate", False))
                or legacy_injected
            )
            teacher_time = candidate.get("closest_teacher_time_s")
            if (
                int(candidate["label"]) == 1
                and teacher_time is not None
            ):
                event_keys.append(f"{shot_id}:{float(teacher_time):.12f}")
            else:
                event_keys.append("")
    if flat_ids != rows["shot_ids"].tolist():
        raise ValueError(f"Candidate row order differs from feature rows for {split}")
    if not np.allclose(flat_times, rows["times"], rtol=0, atol=1e-12):
        raise ValueError(f"Candidate times differ from feature rows for {split}")
    injected_array = np.asarray(injected, dtype=bool)
    expected_injected = sum(
        int(shot.get("injected_expert_candidate_count", 0))
        for shot in payload[split]
    )
    if int(np.sum(injected_array)) != expected_injected:
        raise ValueError(
            f"Detected {int(np.sum(injected_array))} injected rows in {split}, "
            f"expected {expected_injected}"
        )
    return periods, np.asarray(event_keys), event_counts, injected_array


def _without_rows(
    rows: dict[str, np.ndarray], excluded: np.ndarray
) -> dict[str, np.ndarray]:
    """Remove non-runtime candidates while preserving split metadata."""

    keep = ~np.asarray(excluded, dtype=bool)
    if len(keep) != len(rows["y"]):
        raise ValueError("Excluded candidate mask has the wrong length")
    result = dict(rows)
    for key in ("X", "y", "shot_ids", "categories", "times", "sources"):
        result[key] = rows[key][keep]
    return result


def _fit_base(X: np.ndarray, y: np.ndarray, random_state: int):
    _, model = _make_model("sklearn_hgb", random_state=random_state)
    feature_mask = _nonconstant_columns(X)
    model.fit(X[:, feature_mask], y)
    return ColumnSubsetClassifier(model=model, feature_mask=feature_mask)


def _fit_sequence(X: np.ndarray, y: np.ndarray, random_state: int):
    model = HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.04,
        max_leaf_nodes=15,
        min_samples_leaf=25,
        l2_regularization=1.0,
        class_weight="balanced",
        random_state=random_state,
    )
    feature_mask = _nonconstant_columns(X)
    model.fit(X[:, feature_mask], y)
    return ColumnSubsetClassifier(model=model, feature_mask=feature_mask)


def _group_oof_base(rows: dict[str, np.ndarray], random_state: int) -> np.ndarray:
    groups = np.asarray([shot_series(value) for value in rows["shot_ids"]])
    output = np.full(len(rows["y"]), np.nan)
    splitter = GroupKFold(min(5, len(np.unique(groups))))
    for fold, (train, validation) in enumerate(
        splitter.split(rows["X"], rows["y"], groups), start=1
    ):
        model = _fit_base(
            rows["X"][train],
            rows["y"][train],
            random_state + fold,
        )
        output[validation] = _positive_probability(model, rows["X"][validation])
    if np.any(~np.isfinite(output)):
        raise RuntimeError("Incomplete grouped base OOF probabilities")
    return output


def _nested_oof_predictions(
    rows: dict[str, np.ndarray],
    periods_by_shot: dict[str, float],
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce the full two-level fit inside every held-out train fold."""

    groups = np.asarray([shot_series(value) for value in rows["shot_ids"]])
    base_output = np.full(len(rows["y"]), np.nan)
    sequence_output = np.full(len(rows["y"]), np.nan)
    outer = GroupKFold(min(5, len(np.unique(groups))))
    for outer_fold, (outer_train, outer_validation) in enumerate(
        outer.split(rows["X"], rows["y"], groups), start=1
    ):
        inner_groups = groups[outer_train]
        inner_base = np.full(len(outer_train), np.nan)
        inner = GroupKFold(min(4, len(np.unique(inner_groups))))
        for inner_fold, (inner_train, inner_validation) in enumerate(
            inner.split(
                rows["X"][outer_train],
                rows["y"][outer_train],
                inner_groups,
            ),
            start=1,
        ):
            inner_model = _fit_base(
                rows["X"][outer_train][inner_train],
                rows["y"][outer_train][inner_train],
                random_state + outer_fold * 20 + inner_fold,
            )
            inner_base[inner_validation] = _positive_probability(
                inner_model,
                rows["X"][outer_train][inner_validation],
            )
        if np.any(~np.isfinite(inner_base)):
            raise RuntimeError("Incomplete inner base probabilities")
        inner_sequence_X = build_sequence_features(
            inner_base,
            rows["shot_ids"][outer_train],
            rows["times"][outer_train],
            periods_by_shot,
        )
        sequence_model = _fit_sequence(
            inner_sequence_X,
            rows["y"][outer_train],
            random_state + 100 + outer_fold,
        )
        base_model = _fit_base(
            rows["X"][outer_train],
            rows["y"][outer_train],
            random_state + outer_fold,
        )
        outer_base = _positive_probability(base_model, rows["X"][outer_validation])
        outer_sequence_X = build_sequence_features(
            outer_base,
            rows["shot_ids"][outer_validation],
            rows["times"][outer_validation],
            periods_by_shot,
        )
        base_output[outer_validation] = outer_base
        sequence_output[outer_validation] = _positive_probability(
            sequence_model, outer_sequence_X
        )
    if np.any(~np.isfinite(base_output)) or np.any(~np.isfinite(sequence_output)):
        raise RuntimeError("Incomplete nested OOF probabilities")
    return base_output, sequence_output


def _threshold_grid(probabilities: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=float)
    quantiles = np.quantile(probabilities, np.linspace(0.0, 1.0, 401))
    return np.unique(np.concatenate([np.linspace(0.01, 0.99, 393), quantiles]))


def _f1_threshold(y: np.ndarray, probabilities: np.ndarray) -> float:
    best_threshold = 0.5
    best_key = (-1.0, -1.0, -1.0)
    for threshold in _threshold_grid(probabilities):
        predicted = probabilities >= threshold
        f1 = float(f1_score(y, predicted, zero_division=0))
        recall = float(np.mean(predicted[y == 1])) if np.any(y == 1) else 0.0
        key = (f1, recall, -abs(float(threshold) - 0.5))
        if key > best_key:
            best_key = key
            best_threshold = float(threshold)
    return best_threshold


def _equal_fp_threshold(
    y: np.ndarray,
    probabilities: np.ndarray,
    fp_budget: int,
) -> float:
    best_threshold = 1.0
    best_key = (-1, -1, -1.0)
    for threshold in _threshold_grid(probabilities):
        predicted = probabilities >= threshold
        fp = int(np.sum(predicted & (y == 0)))
        tp = int(np.sum(predicted & (y == 1)))
        if fp <= fp_budget and (tp, -fp, -float(threshold)) > best_key:
            best_key = (tp, -fp, -float(threshold))
            best_threshold = float(threshold)
    return best_threshold


def _event_recall_preserving_threshold(
    y: np.ndarray,
    probabilities: np.ndarray,
    event_keys: np.ndarray,
    event_counts_by_shot: dict[str, int],
    shot_ids: np.ndarray,
    minimum_event_recall: float,
) -> float:
    """Minimize false candidates while retaining baseline train event recall."""

    best_threshold = 0.5
    best_key = None
    for threshold in _threshold_grid(probabilities):
        metrics = _metrics(
            y,
            probabilities,
            float(threshold),
            event_keys,
            event_counts_by_shot,
            shot_ids,
        )
        if metrics["event_recall"] + 1e-12 < minimum_event_recall:
            continue
        key = (
            metrics["confusion_matrix"]["fp"],
            -metrics["f1"],
            -metrics["candidate_recall"],
            -float(threshold),
        )
        if best_key is None or key < best_key:
            best_key = key
            best_threshold = float(threshold)
    if best_key is None:
        raise RuntimeError("No threshold preserves baseline event recall")
    return best_threshold


def _cascade_threshold(
    y: np.ndarray,
    base_probabilities: np.ndarray,
    base_threshold: float,
    sequence_probabilities: np.ndarray,
    event_keys: np.ndarray,
    event_counts_by_shot: dict[str, int],
    shot_ids: np.ndarray,
) -> float:
    """Select a train-only rescue threshold without degrading base precision."""

    base_metrics = _metrics(
        y,
        base_probabilities,
        base_threshold,
        event_keys,
        event_counts_by_shot,
        shot_ids,
    )
    base_decisions = base_probabilities >= base_threshold
    best_threshold = 1.0
    best_key = None
    for threshold in _threshold_grid(sequence_probabilities):
        decisions = base_decisions | (sequence_probabilities >= threshold)
        metrics = _metrics(
            y,
            decisions.astype(float),
            0.5,
            event_keys,
            event_counts_by_shot,
            shot_ids,
        )
        if metrics["precision"] + 1e-12 < base_metrics["precision"]:
            continue
        key = (
            metrics["event_recall"],
            metrics["f1"],
            -metrics["confusion_matrix"]["fp"],
            float(threshold),
        )
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = float(threshold)
    if best_key is None:
        raise RuntimeError("No sequence rescue threshold preserves base precision")
    return best_threshold


def _metrics(
    y: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    event_keys: np.ndarray,
    event_counts_by_shot: dict[str, int],
    shot_ids: np.ndarray,
) -> dict:
    predicted = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    detected_keys = {
        key
        for key, target, decision in zip(event_keys, y, predicted)
        if key and target == 1 and decision
    }
    event_count = int(sum(event_counts_by_shot.get(shot_id, 0) for shot_id in set(shot_ids)))
    detected_by_shot = Counter(key.split(":", 1)[0] for key in detected_keys)
    missed_per_shot = {
        shot_id: int(count - detected_by_shot.get(shot_id, 0))
        for shot_id, count in event_counts_by_shot.items()
        if count > 0
    }
    return {
        "threshold": float(threshold),
        "samples": int(len(y)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "candidate_recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "average_precision": float(average_precision_score(y, probabilities)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "event_count": event_count,
        "detected_events": int(len(detected_keys)),
        "event_recall": float(len(detected_keys) / event_count) if event_count else None,
        "false_candidates_per_shot": float(fp / len(set(shot_ids))),
        "mean_missed_events_per_sawtooth_shot": (
            float(np.mean(list(missed_per_shot.values()))) if missed_per_shot else 0.0
        ),
        "shots_with_missed_events": int(sum(value > 0 for value in missed_per_shot.values())),
        "missed_events_by_shot": dict(sorted(missed_per_shot.items())),
    }


def run_experiment(
    features_path: str | Path,
    candidates_path: str | Path,
    random_state: int = 42,
) -> tuple[dict, dict]:
    train = _load_rows(features_path, "train")
    validation = _load_rows(features_path, "validation")
    train_periods, train_keys, train_event_counts, train_injected = _candidate_metadata(
        candidates_path, "train", train
    )
    validation_periods, validation_keys, validation_event_counts, validation_injected = _candidate_metadata(
        candidates_path, "validation", validation
    )
    # Injected expert positives are legitimate supervised training examples,
    # but they do not exist at runtime and must not inflate validation.
    validation = _without_rows(validation, validation_injected)
    validation_keys = validation_keys[~validation_injected]

    base_oof, nested_sequence_oof = _nested_oof_predictions(
        train, train_periods, random_state
    )
    train_sequence_X = build_sequence_features(
        base_oof, train["shot_ids"], train["times"], train_periods
    )
    sequence_oof = nested_sequence_oof

    train_y = train["y"]
    base_threshold = _f1_threshold(train_y, base_oof)
    sequence_f1_threshold = _f1_threshold(train_y, sequence_oof)
    train_base_metrics = _metrics(
        train_y,
        base_oof,
        base_threshold,
        train_keys,
        train_event_counts,
        train["shot_ids"],
    )
    sequence_threshold = _event_recall_preserving_threshold(
        train_y,
        sequence_oof,
        train_keys,
        train_event_counts,
        train["shot_ids"],
        train_base_metrics["event_recall"],
    )
    base_train_predictions = base_oof >= base_threshold
    base_fp_budget = int(np.sum(base_train_predictions & (train_y == 0)))
    equal_fp_threshold = _equal_fp_threshold(train_y, sequence_oof, base_fp_budget)
    cascade_threshold = _cascade_threshold(
        train_y,
        base_oof,
        base_threshold,
        sequence_oof,
        train_keys,
        train_event_counts,
        train["shot_ids"],
    )

    base_model = _fit_base(train["X"], train_y, random_state)
    validation_base = _positive_probability(base_model, validation["X"])
    validation_sequence_X = build_sequence_features(
        validation_base,
        validation["shot_ids"],
        validation["times"],
        validation_periods,
    )
    sequence_model = _fit_sequence(
        train_sequence_X, train_y, random_state
    )
    validation_sequence = _positive_probability(sequence_model, validation_sequence_X)

    common = {
        "y": validation["y"],
        "event_keys": validation_keys,
        "event_counts_by_shot": validation_event_counts,
        "shot_ids": validation["shot_ids"],
    }
    baseline_metrics = _metrics(
        common["y"],
        validation_base,
        base_threshold,
        common["event_keys"],
        common["event_counts_by_shot"],
        common["shot_ids"],
    )
    sequence_metrics = _metrics(
        common["y"],
        validation_sequence,
        sequence_threshold,
        common["event_keys"],
        common["event_counts_by_shot"],
        common["shot_ids"],
    )
    sequence_f1_metrics = _metrics(
        common["y"],
        validation_sequence,
        sequence_f1_threshold,
        common["event_keys"],
        common["event_counts_by_shot"],
        common["shot_ids"],
    )
    sequence_equal_fp_metrics = _metrics(
        common["y"],
        validation_sequence,
        equal_fp_threshold,
        common["event_keys"],
        common["event_counts_by_shot"],
        common["shot_ids"],
    )
    cascade_validation_scores = np.where(
        validation_base >= base_threshold,
        1.0,
        validation_sequence,
    )
    cascade_metrics = _metrics(
        common["y"],
        cascade_validation_scores,
        cascade_threshold,
        common["event_keys"],
        common["event_counts_by_shot"],
        common["shot_ids"],
    )
    cascade_metrics["sequence_rescue_threshold"] = cascade_threshold
    report = {
        "schema_version": SEQUENCE_SCHEMA_VERSION,
        "status": "experimental",
        "feature_profile": train["feature_profile"],
        "supervision": "unified_expert_overrides_wavelet",
        "threshold_selection": "grouped_oof_train_only",
        "external_test_used": False,
        "injected_expert_candidates": {
            "train_included": int(np.sum(train_injected)),
            "validation_excluded": int(np.sum(validation_injected)),
            "event_denominator_includes_unproposed_events": True,
        },
        "train": {
            "shots_with_features": len(set(train["shot_ids"])),
            "supervised_rows": int(len(train_y)),
            "label_sources": dict(Counter(train["sources"])),
            "series": sorted({shot_series(value) for value in train["shot_ids"]}),
        },
        "validation": {
            "shots_with_features": len(set(validation["shot_ids"])),
            "supervised_rows": int(len(validation["y"])),
            "label_sources": dict(Counter(validation["sources"])),
            "series": sorted({shot_series(value) for value in validation["shot_ids"]}),
        },
        "sequence_feature_names": list(SEQUENCE_FEATURE_NAMES),
        "baseline": baseline_metrics,
        "sequence": sequence_metrics,
        "safe_rescue_cascade": cascade_metrics,
        "sequence_at_candidate_f1_threshold": sequence_f1_metrics,
        "sequence_at_train_baseline_fp_budget": sequence_equal_fp_metrics,
        "delta": {
            key: sequence_metrics[key] - baseline_metrics[key]
            for key in (
                "precision",
                "candidate_recall",
                "f1",
                "average_precision",
                "roc_auc",
                "event_recall",
                "false_candidates_per_shot",
                "mean_missed_events_per_sawtooth_shot",
            )
        },
    }
    artifact = {
        "schema_version": SEQUENCE_SCHEMA_VERSION,
        "status": "experimental_not_for_runtime",
        "feature_profile": train["feature_profile"],
        "base_model": base_model,
        "sequence_model": sequence_model,
        "base_feature_names": list(train["feature_names"]),
        "sequence_feature_names": list(SEQUENCE_FEATURE_NAMES),
        "selected_threshold": sequence_threshold,
        "safe_rescue_threshold": cascade_threshold,
        "candidate_f1_threshold": sequence_f1_threshold,
        "equal_fp_threshold": equal_fp_threshold,
        "random_state": random_state,
    }
    return report, artifact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features",
        default="data/dataset/experiments/sequence_v1/feature_candidates_posr_core_mhd_precursors.npz",
    )
    parser.add_argument(
        "--candidates",
        default="data/dataset/experiments/sequence_v1/feature_ml_candidates_posr.json",
    )
    parser.add_argument(
        "--report", default="data/process/sequence_v1/sequence_reranker_metrics.json"
    )
    parser.add_argument(
        "--artifact",
        default="data/model_data/experiments/sequence_v1/sequence_reranker.joblib",
    )
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    report, artifact = run_experiment(args.features, args.candidates, args.random_state)
    report_path = Path(args.report)
    artifact_path = Path(args.artifact)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    joblib.dump(artifact, artifact_path)
    print(
        json.dumps(
            {
                "baseline": report["baseline"],
                "sequence": report["sequence"],
                "safe_rescue_cascade": report["safe_rescue_cascade"],
                "delta": report["delta"],
            },
            indent=2,
        )
    )
    print(f"Report: {report_path}")
    print(f"Artifact: {artifact_path}")


if __name__ == "__main__":
    main()
