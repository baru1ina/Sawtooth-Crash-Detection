import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score

from src.detection.ml.analysis.domain_shift import _collect_group
from src.detection.ml.models.feature_ml_detector import load_feature_ml_payload
from src.detection.ml.train.feature_classifier import _make_model


EXPERIMENT_STATUS = "experimental_not_for_runtime"


def _average_tie_ranks(values: np.ndarray) -> np.ndarray:
    """Return zero-to-one ranks, assigning identical values their mean rank."""
    values = np.asarray(values, dtype=float)
    result = np.full(values.shape, np.nan, dtype=float)
    finite_positions = np.flatnonzero(np.isfinite(values))
    if not len(finite_positions):
        return result
    if len(finite_positions) == 1:
        result[finite_positions[0]] = 0.5
        return result

    finite_values = values[finite_positions]
    order = np.argsort(finite_values, kind="mergesort")
    sorted_values = finite_values[order]
    sorted_ranks = np.empty(len(order), dtype=float)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        sorted_ranks[start:stop] = 0.5 * (start + stop - 1)
        start = stop
    unsorted_ranks = np.empty(len(order), dtype=float)
    unsorted_ranks[order] = sorted_ranks / (len(order) - 1)
    result[finite_positions] = unsorted_ranks
    return result


def within_shot_percentile_features(
    X: np.ndarray, shot_ids: np.ndarray
) -> np.ndarray:
    """Calculate every feature's empirical percentile inside its own shot."""
    X = np.asarray(X, dtype=float)
    shot_ids = np.asarray(shot_ids)
    if X.ndim != 2 or shot_ids.shape != (X.shape[0],):
        raise ValueError("X and shot_ids have incompatible shapes")
    ranks = np.full_like(X, np.nan, dtype=float)
    for shot_id in np.unique(shot_ids):
        positions = np.flatnonzero(shot_ids == shot_id)
        for feature_index in range(X.shape[1]):
            ranks[positions, feature_index] = _average_tie_ranks(
                X[positions, feature_index]
            )
    return ranks


def augment_with_shot_percentiles(X: np.ndarray, shot_ids: np.ndarray) -> np.ndarray:
    return np.column_stack([X, within_shot_percentile_features(X, shot_ids)])


def _positive_probability(model, X: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict_proba(X), dtype=float)[:, 1]


def _group_shot_ids(shot_reports: list[dict]) -> np.ndarray:
    return np.concatenate(
        [
            np.repeat(item["shot_id"], int(item["proposals"]))
            for item in shot_reports
            if item.get("status") == "evaluated"
        ]
    )


def _score_summary(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    positive = probabilities[labels == 1]
    return {
        "average_precision": float(average_precision_score(labels, probabilities)),
        "positive_probability_median": (
            float(np.median(positive)) if len(positive) else None
        ),
    }


def _per_shot_ap_summary(
    labels: np.ndarray,
    baseline: np.ndarray,
    candidate: np.ndarray,
    shot_ids: np.ndarray,
) -> dict:
    rows = []
    for shot_id in np.unique(shot_ids):
        mask = shot_ids == shot_id
        if len(np.unique(labels[mask])) != 2:
            continue
        baseline_ap = float(average_precision_score(labels[mask], baseline[mask]))
        candidate_ap = float(average_precision_score(labels[mask], candidate[mask]))
        rows.append(
            {
                "shot_id": str(shot_id),
                "baseline_ap": baseline_ap,
                "candidate_ap": candidate_ap,
                "delta_ap": candidate_ap - baseline_ap,
            }
        )
    deltas = np.asarray([row["delta_ap"] for row in rows], dtype=float)
    return {
        "evaluated_shots": len(rows),
        "improved_shots": int(np.sum(deltas > 0)) if len(deltas) else 0,
        "degraded_shots": int(np.sum(deltas < 0)) if len(deltas) else 0,
        "median_delta_ap": float(np.median(deltas)) if len(deltas) else None,
        "mean_delta_ap": float(np.mean(deltas)) if len(deltas) else None,
        "shots": rows,
    }


def run_experiment(
    *,
    training_features_path: str | Path,
    runtime_model_path: str,
    sequence_model_path: str,
    source_dir: str | Path,
    output_dir: str | Path,
    seeds: tuple[int, ...] = (42, 7, 21, 73, 101),
) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    data = np.load(training_features_path, allow_pickle=False)
    X_train = data["X_train"]
    y_train = data["y_train"].astype(int)
    train_shot_ids = data["train_shot_ids"].astype(str)
    X_validation = data["X_validation"]
    y_validation = data["y_validation"].astype(int)
    validation_shot_ids = data["validation_shot_ids"].astype(str)
    feature_names = data["feature_names"].astype(str)

    X_train_augmented = augment_with_shot_percentiles(X_train, train_shot_ids)
    X_validation_augmented = augment_with_shot_percentiles(
        X_validation, validation_shot_ids
    )

    root = Path(source_dir)
    runtime_payload = load_feature_ml_payload(runtime_model_path)
    groups = {}
    for group_name in ("39", "44"):
        reports, features, labels, base, _sequence = _collect_group(
            group_name=group_name,
            files=sorted((root / group_name).glob("**/*.SHT")),
            root=root,
            runtime_model_path=runtime_model_path,
            sequence_model_path=sequence_model_path,
        )
        shot_ids = _group_shot_ids(reports)
        if len(shot_ids) != len(features):
            raise RuntimeError(f"Shot-id alignment failed for external group {group_name}")
        groups[group_name] = {
            "reports": reports,
            "features": features,
            "augmented": augment_with_shot_percentiles(features, shot_ids),
            "labels": labels,
            "base": base,
            "shot_ids": shot_ids,
        }

    sequence_payload = joblib.load(sequence_model_path)
    baseline_model = sequence_payload["base_model"]
    baseline_validation = _positive_probability(baseline_model, X_validation)
    report = {
        "status": EXPERIMENT_STATUS,
        "transform": "raw_plus_within_shot_percentile",
        "training_features_path": str(training_features_path),
        "source_dir": str(root),
        "wavelet_role": "diagnostic_reference_only_on_external_groups",
        "baseline": {
            "validation": _score_summary(y_validation, baseline_validation),
            "external": {
                name: _score_summary(values["labels"], values["base"])
                for name, values in groups.items()
            },
        },
        "seeds": {},
    }

    transformed_names = [*feature_names, *[f"shot_percentile__{x}" for x in feature_names]]
    external_probabilities: dict[str, dict[int, np.ndarray]] = {
        name: {} for name in groups
    }
    for seed in seeds:
        artifact_path = output / f"shot_rank_hgb_seed{seed}.joblib"
        if artifact_path.exists():
            saved = joblib.load(artifact_path)
            model = saved["model"]
            backend = "sklearn_hgb"
        else:
            backend, model = _make_model("sklearn_hgb", random_state=seed)
            model.fit(X_train_augmented, y_train)
        validation_probability = _positive_probability(model, X_validation_augmented)
        external = {}
        for name, values in groups.items():
            probability = _positive_probability(model, values["augmented"])
            external_probabilities[name][seed] = probability
            external[name] = {
                **_score_summary(values["labels"], probability),
                "per_shot": _per_shot_ap_summary(
                    values["labels"],
                    values["base"],
                    probability,
                    values["shot_ids"],
                ),
            }
        report["seeds"][str(seed)] = {
            "backend": backend,
            "validation": _score_summary(y_validation, validation_probability),
            "external": {
                name: metrics
                for name, metrics in external.items()
            },
        }
        joblib.dump(
            {
                "status": EXPERIMENT_STATUS,
                "transform": "raw_plus_within_shot_percentile",
                "model": model,
                "seed": seed,
                "feature_profile": str(data["feature_profile"]),
                "raw_feature_names": feature_names.tolist(),
                "transformed_feature_names": list(transformed_names),
                "runtime_payload": runtime_payload,
            },
            artifact_path,
        )

    report["ensemble"] = {"external": {}}
    for name, values in groups.items():
        ensemble_probability = np.mean(
            np.vstack([external_probabilities[name][seed] for seed in seeds]), axis=0
        )
        report["ensemble"]["external"][name] = {
            **_score_summary(values["labels"], ensemble_probability),
            "per_shot": _per_shot_ap_summary(
                values["labels"],
                values["base"],
                ensemble_probability,
                values["shot_ids"],
            ),
        }

    rank_train = X_train_augmented[:, X_train.shape[1]:]
    rank_validation = X_validation_augmented[:, X_validation.shape[1]:]
    report["rank_only_seeds"] = {}
    rank_only_probabilities: dict[str, dict[int, np.ndarray]] = {
        name: {} for name in groups
    }
    rank_only_validation_probabilities = []
    for seed in seeds:
        backend, model = _make_model("sklearn_hgb", random_state=seed)
        model.fit(rank_train, y_train)
        validation_probability = _positive_probability(model, rank_validation)
        rank_only_validation_probabilities.append(validation_probability)
        external = {}
        for name, values in groups.items():
            rank_features = values["augmented"][:, values["features"].shape[1]:]
            probability = _positive_probability(model, rank_features)
            rank_only_probabilities[name][seed] = probability
            external[name] = {
                **_score_summary(values["labels"], probability),
                "per_shot": _per_shot_ap_summary(
                    values["labels"],
                    values["base"],
                    probability,
                    values["shot_ids"],
                ),
            }
        report["rank_only_seeds"][str(seed)] = {
            "backend": backend,
            "validation": _score_summary(y_validation, validation_probability),
            "external": external,
        }
        joblib.dump(
            {
                "status": EXPERIMENT_STATUS,
                "transform": "within_shot_percentile_only",
                "model": model,
                "seed": seed,
                "feature_profile": str(data["feature_profile"]),
                "raw_feature_names": feature_names.tolist(),
                "transformed_feature_names": [
                    f"shot_percentile__{x}" for x in feature_names
                ],
                "runtime_payload": runtime_payload,
            },
            output / f"shot_rank_only_hgb_seed{seed}.joblib",
        )

    report["rank_only_ensemble"] = {
        "validation": _score_summary(
            y_validation,
            np.mean(np.vstack(rank_only_validation_probabilities), axis=0),
        ),
        "external": {},
    }
    for name, values in groups.items():
        probability = np.mean(
            np.vstack([rank_only_probabilities[name][seed] for seed in seeds]), axis=0
        )
        report["rank_only_ensemble"]["external"][name] = {
            **_score_summary(values["labels"], probability),
            "per_shot": _per_shot_ap_summary(
                values["labels"],
                values["base"],
                probability,
                values["shot_ids"],
            ),
        }

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for axis, group_name in zip(axes, ("39", "44")):
        labels = groups[group_name]["labels"]
        axis.hist(
            groups[group_name]["base"][labels == 1],
            bins=np.linspace(0, 1, 41),
            density=True,
            histtype="step",
            linewidth=2,
            label="baseline",
        )
        for seed in seeds:
            probability = external_probabilities[group_name][seed]
            axis.hist(
                probability[labels == 1],
                bins=np.linspace(0, 1, 41),
                density=True,
                histtype="step",
                linewidth=1.5,
                label=f"shot-rank seed {seed}",
            )
        axis.set_title(f"External group {group_name}")
        axis.set_xlabel("probability on wavelet-positive candidate")
        axis.grid(alpha=0.2)
        axis.legend()
    axes[0].set_ylabel("density")
    fig.tight_layout()
    fig.savefig(output / "positive_probability_comparison.png", dpi=170)
    plt.close(fig)

    report_path = output / "shot_rank_experiment.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-features",
        default="data/dataset/experiments/sequence_v1/feature_candidates_posr_core_mhd_precursors.npz",
    )
    parser.add_argument(
        "--runtime-model",
        default="data/model_data/feature_ml_posr_sklearn_hgb_core_mhd_precursors.joblib",
    )
    parser.add_argument(
        "--sequence-model",
        default="data/model_data/experiments/sequence_v2/sequence_reranker_event_calibrated.joblib",
    )
    parser.add_argument("--source-dir", default="data/holdout")
    parser.add_argument(
        "--output-dir", default="data/process/shot_rank_experiment"
    )
    args = parser.parse_args()
    report = run_experiment(
        training_features_path=args.training_features,
        runtime_model_path=args.runtime_model,
        sequence_model_path=args.sequence_model,
        source_dir=args.source_dir,
        output_dir=args.output_dir,
    )
    print(
        json.dumps(
            {
                "baseline": report["baseline"],
                "seeds": {
                    seed: {
                        "validation": values["validation"],
                        "external": {
                            group: {
                                key: metric
                                for key, metric in metrics.items()
                                if key != "per_shot"
                            }
                            for group, metrics in values["external"].items()
                        },
                    }
                    for seed, values in report["seeds"].items()
                },
                "ensemble": {
                    group: {
                        key: metric
                        for key, metric in metrics.items()
                        if key != "per_shot"
                    }
                    for group, metrics in report["ensemble"]["external"].items()
                },
                "rank_only_ensemble": {
                    "validation": report["rank_only_ensemble"]["validation"],
                    "external": {
                        group: {
                            key: metric
                            for key, metric in metrics.items()
                            if key != "per_shot"
                        }
                        for group, metrics in report["rank_only_ensemble"][
                            "external"
                        ].items()
                    },
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
