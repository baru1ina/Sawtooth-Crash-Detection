import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

from config.path import FEATURE_ML_PROFILES, feature_ml_artifact_paths


matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402  (backend must be selected first)


SUPPORTED_SCORING = ("average_precision", "roc_auc", "accuracy")


def split_feature_name(name: str) -> dict[str, str]:
    """Split a schema name into stable family/group/channel/measurement fields."""

    parts = str(name).split("__")
    family = parts[0]
    if family == "sxr" and len(parts) == 2:
        return {
            "family": "reference_sxr",
            "group": "reference_sxr",
            "channel": "reference_sxr",
            "measurement": parts[1],
        }
    if family == "sxr_channel" and len(parts) == 3:
        return {
            "family": "sxr_channel",
            "group": f"sxr_channel:{parts[1]}",
            "channel": parts[1],
            "measurement": parts[2],
        }
    if family == "proposal" and len(parts) == 2:
        return {
            "family": "proposal",
            "group": "proposal",
            "channel": "proposal",
            "measurement": parts[1],
        }
    if family == "channel" and len(parts) == 3:
        return {
            "family": "diagnostic_channel",
            "group": "diagnostic:unassigned",
            "channel": parts[1],
            "measurement": parts[2],
        }
    if family == "group" and len(parts) == 3:
        return {
            "family": "diagnostic_group",
            "group": f"diagnostic:{parts[1]}",
            "channel": parts[1],
            "measurement": parts[2],
        }
    return {
        "family": family,
        "group": family,
        "channel": parts[1] if len(parts) > 1 else "",
        "measurement": parts[-1],
    }


def feature_metadata(
    feature_names: Iterable[str], diagnostic_channels: Iterable[dict[str, Any]] = ()
) -> pd.DataFrame:
    """Build schema metadata and merge channel features into physical groups."""

    channel_groups = {
        str(channel["key"]): str(channel["group"])
        for channel in diagnostic_channels
        if "key" in channel and "group" in channel
    }
    rows = []
    for name in feature_names:
        fields = split_feature_name(str(name))
        if fields["family"] == "diagnostic_channel":
            diagnostic_group = channel_groups.get(fields["channel"], "unassigned")
            fields["group"] = f"diagnostic:{diagnostic_group}"
        rows.append({"feature": str(name), **fields})
    return pd.DataFrame(rows)


def _finite_correlation(values: np.ndarray, other: np.ndarray) -> float:
    mask = np.isfinite(values) & np.isfinite(other)
    if np.count_nonzero(mask) < 2:
        return np.nan
    left = values[mask]
    right = other[mask]
    if np.std(left) == 0 or np.std(right) == 0:
        return np.nan
    return float(np.corrcoef(left, right)[0, 1])


def build_feature_summary(
    X_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    probabilities: np.ndarray,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    """Describe coverage, missingness, distribution and output association."""

    rows: list[dict[str, Any]] = []
    for index, meta in metadata.iterrows():
        train = np.asarray(X_train[:, index], dtype=float)
        validation = np.asarray(X_validation[:, index], dtype=float)
        finite_validation = validation[np.isfinite(validation)]
        positive = validation[(y_validation == 1) & np.isfinite(validation)]
        negative = validation[(y_validation == 0) & np.isfinite(validation)]

        def statistic(values: np.ndarray, function, default=np.nan):
            return float(function(values)) if len(values) else default

        rows.append(
            {
                **meta.to_dict(),
                "train_coverage": float(np.mean(np.isfinite(train))),
                "train_missing_fraction": float(np.mean(~np.isfinite(train))),
                "validation_coverage": float(np.mean(np.isfinite(validation))),
                "validation_missing_fraction": float(
                    np.mean(~np.isfinite(validation))
                ),
                "validation_unique_finite": int(len(np.unique(finite_validation))),
                "validation_mean": statistic(finite_validation, np.mean),
                "validation_std": statistic(finite_validation, np.std),
                "validation_median": statistic(finite_validation, np.median),
                "validation_q05": statistic(
                    finite_validation, lambda values: np.quantile(values, 0.05)
                ),
                "validation_q95": statistic(
                    finite_validation, lambda values: np.quantile(values, 0.95)
                ),
                "positive_mean": statistic(positive, np.mean),
                "negative_mean": statistic(negative, np.mean),
                "correlation_with_target": _finite_correlation(
                    validation, y_validation.astype(float)
                ),
                "correlation_with_probability": _finite_correlation(
                    validation, probabilities
                ),
            }
        )
    return pd.DataFrame(rows)


def _score_model(model, X: np.ndarray, y: np.ndarray, scoring: str) -> float:
    if scoring == "accuracy":
        return float(accuracy_score(y, model.predict(X)))
    probabilities = np.asarray(model.predict_proba(X), dtype=float)[:, 1]
    if scoring == "average_precision":
        return float(average_precision_score(y, probabilities))
    if scoring == "roc_auc":
        return float(roc_auc_score(y, probabilities))
    raise ValueError(f"Unsupported scoring {scoring!r}; expected {SUPPORTED_SCORING}")


def individual_permutation_importance(
    model,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: np.ndarray,
    scoring: str,
    n_repeats: int,
    random_state: int,
    n_jobs: int,
) -> pd.DataFrame:
    """Measure validation-score loss after independently shuffling each feature."""

    result = permutation_importance(
        model,
        X,
        y,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    table = pd.DataFrame(
        {
            "feature": feature_names,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )
    return table.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def grouped_permutation_importance(
    model,
    X: np.ndarray,
    y: np.ndarray,
    metadata: pd.DataFrame,
    scoring: str,
    n_repeats: int,
    random_state: int,
) -> tuple[float, pd.DataFrame]:
    """Shuffle physical feature groups jointly and preserve within-group relations."""

    baseline = _score_model(model, X, y, scoring)
    random = np.random.default_rng(random_state)
    rows = []
    for group, members in metadata.groupby("group", sort=True):
        indices = members.index.to_numpy(dtype=int)
        losses = []
        for _ in range(n_repeats):
            permutation = random.permutation(len(X))
            shuffled = np.array(X, copy=True)
            shuffled[:, indices] = X[permutation][:, indices]
            losses.append(baseline - _score_model(model, shuffled, y, scoring))
        rows.append(
            {
                "group": group,
                "feature_count": int(len(indices)),
                "importance_mean": float(np.mean(losses)),
                "importance_std": float(np.std(losses)),
            }
        )
    table = pd.DataFrame(rows).sort_values(
        "importance_mean", ascending=False
    ).reset_index(drop=True)
    return baseline, table


def strong_correlations(
    correlation_matrix: pd.DataFrame,
    min_abs_correlation: float,
    min_pair_samples: int,
    values: pd.DataFrame,
) -> pd.DataFrame:
    """Return unique feature pairs above an absolute-correlation threshold."""

    names = correlation_matrix.columns.to_numpy(dtype=str)
    correlations = correlation_matrix.to_numpy(dtype=float)
    rows = []
    for left in range(len(names)):
        for right in range(left + 1, len(names)):
            correlation = correlations[left, right]
            if not np.isfinite(correlation) or abs(correlation) < min_abs_correlation:
                continue
            pair_samples = int(
                np.count_nonzero(
                    np.isfinite(values.iloc[:, left].to_numpy(dtype=float))
                    & np.isfinite(values.iloc[:, right].to_numpy(dtype=float))
                )
            )
            if pair_samples >= min_pair_samples:
                rows.append(
                    {
                        "feature_left": names[left],
                        "feature_right": names[right],
                        "correlation": float(correlation),
                        "abs_correlation": float(abs(correlation)),
                        "pair_samples": pair_samples,
                    }
                )
    columns = (
        "feature_left",
        "feature_right",
        "correlation",
        "abs_correlation",
        "pair_samples",
    )
    return pd.DataFrame(rows, columns=columns).sort_values(
        "abs_correlation", ascending=False
    ).reset_index(drop=True)


def save_correlation_heatmap(
    correlation_matrix: pd.DataFrame,
    pairs: pd.DataFrame,
    importance: pd.DataFrame,
    output_path: Path,
    max_features: int,
) -> list[str]:
    """Plot a readable subset selected from strongest pairs, then importance."""

    selected: list[str] = []
    for row in pairs.itertuples(index=False):
        for name in (row.feature_left, row.feature_right):
            if name not in selected:
                selected.append(name)
            if len(selected) >= max_features:
                break
        if len(selected) >= max_features:
            break
    for name in importance["feature"]:
        if len(selected) >= max_features:
            break
        if name not in selected:
            selected.append(str(name))

    subset = correlation_matrix.loc[selected, selected]
    size = max(8.0, min(18.0, 0.48 * len(selected)))
    figure, axis = plt.subplots(figsize=(size, size))
    image = axis.imshow(subset.to_numpy(), vmin=-1.0, vmax=1.0, cmap="coolwarm")
    axis.set_xticks(np.arange(len(selected)), labels=selected, rotation=90, fontsize=7)
    axis.set_yticks(np.arange(len(selected)), labels=selected, fontsize=7)
    axis.set_title("Сильные корреляции признаков (validation, Pearson)")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="correlation")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return selected


def save_importance_plot(
    table: pd.DataFrame,
    output_path: Path,
    *,
    label_column: str,
    title: str,
    limit: int = 20,
) -> None:
    """Save a report-ready horizontal importance chart."""

    visible = table.head(limit).iloc[::-1]
    height = max(4.0, 0.38 * len(visible))
    figure, axis = plt.subplots(figsize=(11, height))
    axis.barh(
        visible[label_column],
        visible["importance_mean"],
        xerr=visible["importance_std"],
        color="#4472C4",
        alpha=0.9,
        error_kw={"elinewidth": 0.8, "capsize": 2},
    )
    axis.axvline(0.0, color="black", linewidth=0.8)
    axis.set_xlabel("Падение validation-метрики после перемешивания")
    axis.set_title(title)
    axis.grid(axis="x", alpha=0.25)
    axis.tick_params(axis="y", labelsize=8)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _markdown_table(table: pd.DataFrame, columns: list[str], limit: int = 20) -> str:
    visible = table.loc[:, columns].head(limit)
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    rows = [header, separator]
    for row in visible.itertuples(index=False, name=None):
        values = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                values.append(f"{value:.6g}")
            else:
                values.append(str(value).replace("|", "\\|"))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def save_markdown_report(
    output_path: Path,
    profile: str,
    scoring: str,
    baseline: float,
    train_shape: tuple[int, int],
    validation_shape: tuple[int, int],
    individual: pd.DataFrame,
    grouped: pd.DataFrame,
    pairs: pd.DataFrame,
) -> None:
    text = f"""# Анализ признаков: `{profile}`

Отчёт построен по сохранённым артефактам модели и validation-выборки.
Permutation importance — уменьшение `{scoring}` после перемешивания одного
признака или целой группы. Это характеристика предсказательной модели, а не
оценка причинного физического влияния.

- Матрица train: `{train_shape[0]} × {train_shape[1]}`
- Матрица validation: `{validation_shape[0]} × {validation_shape[1]}`
- Исходная validation-метрика `{scoring}`: `{baseline:.6f}`

## Важность отдельных признаков

{_markdown_table(individual, ['feature', 'importance_mean', 'importance_std'])}

## Важность групп признаков

{_markdown_table(grouped, ['group', 'feature_count', 'importance_mean', 'importance_std'])}

## Сильные корреляции признаков

{_markdown_table(pairs, ['feature_left', 'feature_right', 'correlation', 'pair_samples'])}

Полные таблицы находятся в сопровождающих CSV-файлах. Коррелированные и
взаимозаменяемые признаки могут делить importance между собой. Индикаторы
отсутствующих данных способны кодировать экспериментальную серию, поэтому
ранжирование необходимо дополнительно проверять на независимом split.
"""
    output_path.write_text(text, encoding="utf-8")


def _load_artifacts(model_path: Path, features_path: Path):
    payload = joblib.load(model_path)
    if not isinstance(payload, dict) or "model" not in payload:
        raise ValueError("Model artifact must be a payload containing 'model'")
    with np.load(features_path, allow_pickle=False) as dataset:
        required = {
            "X_train",
            "y_train",
            "X_validation",
            "y_validation",
            "feature_names",
            "feature_profile",
        }
        missing = required.difference(dataset.files)
        if missing:
            raise ValueError(f"Feature dataset is missing keys: {sorted(missing)}")
        arrays = {name: np.array(dataset[name]) for name in required}

    names = arrays["feature_names"].astype(str)
    saved_schema = payload.get("feature_schema", {})
    model_names = np.asarray(saved_schema.get("feature_names", ()), dtype=str)
    if len(model_names) and not np.array_equal(names, model_names):
        raise ValueError("Model and feature dataset use different feature schemas")
    if arrays["X_train"].shape[1] != len(names) or arrays["X_validation"].shape[1] != len(names):
        raise ValueError("Feature matrix width does not match feature_names")
    profile = str(arrays["feature_profile"].item())
    if payload.get("feature_map_profile") != profile:
        raise ValueError("Model and feature dataset use different feature profiles")
    return payload, arrays, names, profile


def analyze_feature_model(
    model_path: str | Path,
    features_path: str | Path,
    output_dir: str | Path,
    *,
    scoring: str = "average_precision",
    n_repeats: int = 5,
    random_state: int = 42,
    n_jobs: int = -1,
    correlation_threshold: float = 0.90,
    min_pair_samples: int = 50,
    heatmap_max_features: int = 30,
) -> dict[str, Any]:
    """Run all three analyses and save their artifacts to ``output_dir``."""

    if scoring not in SUPPORTED_SCORING:
        raise ValueError(f"scoring must be one of {SUPPORTED_SCORING}")
    if n_repeats < 1:
        raise ValueError("n_repeats must be at least 1")
    if not 0 <= correlation_threshold <= 1:
        raise ValueError("correlation_threshold must be between 0 and 1")
    if min_pair_samples < 2:
        raise ValueError("min_pair_samples must be at least 2")
    if heatmap_max_features < 2:
        raise ValueError("heatmap_max_features must be at least 2")

    model_path = Path(model_path)
    features_path = Path(features_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload, arrays, names, profile = _load_artifacts(model_path, features_path)
    model = payload["model"]
    X_train = np.asarray(arrays["X_train"], dtype=float)
    X_validation = np.asarray(arrays["X_validation"], dtype=float)
    y_validation = np.asarray(arrays["y_validation"], dtype=int)
    probabilities = np.asarray(model.predict_proba(X_validation), dtype=float)[:, 1]

    metadata = feature_metadata(names, payload.get("diagnostic_channels", ()))
    summary = build_feature_summary(
        X_train,
        X_validation,
        y_validation,
        probabilities,
        metadata,
    )
    individual = individual_permutation_importance(
        model,
        X_validation,
        y_validation,
        names,
        scoring,
        n_repeats,
        random_state,
        n_jobs,
    )
    baseline, grouped = grouped_permutation_importance(
        model,
        X_validation,
        y_validation,
        metadata,
        scoring,
        n_repeats,
        random_state,
    )
    summary = summary.merge(individual, on="feature", how="left")

    validation_frame = pd.DataFrame(X_validation, columns=names)
    correlation_matrix = validation_frame.corr(
        method="pearson", min_periods=min_pair_samples
    )
    pairs = strong_correlations(
        correlation_matrix,
        correlation_threshold,
        min_pair_samples,
        validation_frame,
    )

    paths = {
        "feature_summary": output_dir / "feature_summary.csv",
        "individual_importance": output_dir / "permutation_importance.csv",
        "grouped_importance": output_dir / "grouped_permutation_importance.csv",
        "correlation_matrix": output_dir / "correlation_matrix.csv",
        "strong_correlations": output_dir / "strong_correlations.csv",
        "correlation_heatmap": output_dir / "correlation_heatmap.png",
        "individual_importance_plot": output_dir / "permutation_importance.png",
        "grouped_importance_plot": output_dir / "grouped_permutation_importance.png",
        "markdown_report": output_dir / "feature_analysis.md",
        "metadata": output_dir / "analysis_metadata.json",
    }
    summary.to_csv(paths["feature_summary"], index=False)
    individual.to_csv(paths["individual_importance"], index=False)
    grouped.to_csv(paths["grouped_importance"], index=False)
    correlation_matrix.to_csv(paths["correlation_matrix"])
    pairs.to_csv(paths["strong_correlations"], index=False)
    heatmap_features = save_correlation_heatmap(
        correlation_matrix,
        pairs,
        individual,
        paths["correlation_heatmap"],
        heatmap_max_features,
    )
    save_importance_plot(
        individual,
        paths["individual_importance_plot"],
        label_column="feature",
        title="Permutation importance отдельных признаков",
    )
    save_importance_plot(
        grouped,
        paths["grouped_importance_plot"],
        label_column="group",
        title="Permutation importance групп признаков",
        limit=len(grouped),
    )
    save_markdown_report(
        paths["markdown_report"],
        profile,
        scoring,
        baseline,
        X_train.shape,
        X_validation.shape,
        individual,
        grouped,
        pairs,
    )

    report = {
        "model_path": model_path.as_posix(),
        "features_path": features_path.as_posix(),
        "profile": profile,
        "scoring": scoring,
        "baseline_score": baseline,
        "n_repeats": n_repeats,
        "random_state": random_state,
        "train_shape": list(X_train.shape),
        "validation_shape": list(X_validation.shape),
        "correlation_threshold": correlation_threshold,
        "min_pair_samples": min_pair_samples,
        "heatmap_features": heatmap_features,
        "outputs": {name: path.as_posix() for name, path in paths.items()},
    }
    paths["metadata"].write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze a saved feature-ML model and feature matrix"
    )
    parser.add_argument("--proposal-source", choices=("posr", "cpd", "hybrid"), default="posr")
    parser.add_argument("--backend", default="sklearn_hgb")
    parser.add_argument(
        "--feature-profile",
        choices=FEATURE_ML_PROFILES,
        default="full",
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--features", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--scoring", choices=SUPPORTED_SCORING, default="average_precision")
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--correlation-threshold", type=float, default=0.90)
    parser.add_argument("--min-pair-samples", type=int, default=50)
    parser.add_argument("--heatmap-max-features", type=int, default=30)
    args = parser.parse_args()

    artifacts = feature_ml_artifact_paths(
        args.proposal_source, args.backend, args.feature_profile
    )
    output_dir = args.output_dir or (
        f"data/process/feature_analysis/{args.proposal_source}_"
        f"{args.backend}_{args.feature_profile}"
    )
    report = analyze_feature_model(
        args.model or artifacts["model"],
        args.features or artifacts["features"],
        output_dir,
        scoring=args.scoring,
        n_repeats=args.n_repeats,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
        correlation_threshold=args.correlation_threshold,
        min_pair_samples=args.min_pair_samples,
        heatmap_max_features=args.heatmap_max_features,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
