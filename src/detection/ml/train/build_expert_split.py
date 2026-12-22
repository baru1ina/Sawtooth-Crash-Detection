import argparse
import csv
import json
from pathlib import Path
from typing import Any

from src.detection.ml.train.expert_labels import parse_expert_labels
from src.detection.ml.train.manifest import build_shot_manifest


DEFAULT_LOCAL_SOURCE_DIR = Path("data/raw")
DEFAULT_EXTERNAL_HOLDOUT_DIR = Path("data/holdout")
VALIDATION_SERIES = ("378", "388", "467")


def _role(shot_id: str) -> str:
    normalized = str(shot_id).strip().casefold()
    number = normalized[3:] if normalized.startswith("sht") else normalized
    return (
        "validation"
        if any(number.startswith(series) for series in VALIDATION_SERIES)
        else "train"
    )


def _event_counts(shot: dict[str, Any]) -> dict[str, int]:
    return {
        label: sum(event["label"] == label for event in shot["events"])
        for label in ("sawtooth", "false_positive", "uncertain")
    }


def build_split(
    *,
    source_expert_path: str | Path,
    source_pseudo_path: str | Path,
    pseudo_output_path: str | Path,
    manifest_output_path: str | Path,
    table_output_path: str | Path,
    local_source_dir: str | Path = DEFAULT_LOCAL_SOURCE_DIR,
    external_holdout_dir: str | Path = DEFAULT_EXTERNAL_HOLDOUT_DIR,
) -> dict[str, Any]:
    source_expert_path = Path(source_expert_path)
    source_pseudo_path = Path(source_pseudo_path)
    pseudo_output_path = Path(pseudo_output_path)
    manifest_output_path = Path(manifest_output_path)
    table_output_path = Path(table_output_path)
    local_source_dir = Path(local_source_dir)
    external_holdout_dir = Path(external_holdout_dir)

    expert_payload = json.loads(source_expert_path.read_text(encoding="utf-8"))
    parse_expert_labels(expert_payload)
    expert_shots = {
        shot["shot_id"].casefold(): shot for shot in expert_payload["shots"]
    }
    local_records = {record.shot_id: record for record in build_shot_manifest(local_source_dir)}
    missing_local = sorted(set(expert_shots) - set(local_records))
    if missing_local:
        raise ValueError(f"Expert shots missing from local training data: {missing_local}")

    holdout_paths = (
        sorted(external_holdout_dir.glob("*.SHT"), key=lambda path: path.name.casefold())
        if external_holdout_dir.is_dir()
        else []
    )
    holdout_ids = {path.stem.casefold() for path in holdout_paths}
    holdout_overlap = sorted(holdout_ids & set(local_records))
    if holdout_overlap:
        raise ValueError(f"External holdout leaked into local training data: {holdout_overlap}")

    pseudo_payload = json.loads(source_pseudo_path.read_text(encoding="utf-8"))
    pseudo_shots = {
        shot["shot_id"].casefold(): shot
        for split in ("train", "validation")
        for shot in pseudo_payload[split]
    }
    missing_pseudo = sorted(set(expert_shots) - set(pseudo_shots))
    extra_pseudo = sorted(set(pseudo_shots) - set(local_records))
    if missing_pseudo or extra_pseudo:
        raise ValueError(
            "Pseudo-label coverage is inconsistent: "
            f"missing_expert={missing_pseudo}, outside_local_train={extra_pseudo}"
        )

    train_ids = sorted(shot_id for shot_id in pseudo_shots if _role(shot_id) == "train")
    validation_ids = sorted(
        shot_id for shot_id in pseudo_shots if _role(shot_id) == "validation"
    )

    generated_pseudo = dict(pseudo_payload)
    generated_pseudo["train"] = [pseudo_shots[shot_id] for shot_id in train_ids]
    generated_pseudo["validation"] = [
        pseudo_shots[shot_id] for shot_id in validation_ids
    ]

    def describe(shot_id: str) -> dict[str, Any]:
        record = local_records[shot_id]
        shot = expert_shots.get(shot_id)
        counts = _event_counts(shot) if shot is not None else {
            "sawtooth": 0,
            "false_positive": 0,
            "uncertain": 0,
        }
        return {
            "shot_id": shot_id,
            "role": _role(shot_id),
            "supervision": "expert" if shot is not None else "unlabeled",
            "relative_path": record.relative_path,
            "category": record.category,
            "review_status": shot["review_status"] if shot is not None else "unreviewed",
            "shot_label": shot["shot_label"] if shot is not None else "unknown",
            "positive_events": counts["sawtooth"],
            "false_positive_events": counts["false_positive"],
            "uncertain_events": counts["uncertain"],
        }

    train_rows = [
        describe(shot_id)
        for shot_id in sorted(local_records)
        if _role(shot_id) == "train"
    ]
    validation_rows = [
        describe(shot_id)
        for shot_id in sorted(local_records)
        if _role(shot_id) == "validation"
    ]
    holdout_rows = [
        {
            "shot_id": path.stem.casefold(),
            "role": "test",
            "source_path": path.as_posix(),
        }
        for path in holdout_paths
    ]
    invalid_dir = local_source_dir / "invalid"
    excluded_rows = [
        {
            "shot_id": path.stem.casefold(),
            "role": "excluded",
            "relative_path": path.relative_to(local_source_dir).as_posix(),
            "reason": "shtRipper returned no readable channels",
        }
        for path in sorted(invalid_dir.glob("*.SHT"), key=lambda path: path.name.casefold())
    ]
    manifest = {
        "schema_version": 1,
        "strategy": "series_group_validation_external_test",
        "source_expert_labels": source_expert_path.as_posix(),
        "source_pseudo_labels": source_pseudo_path.as_posix(),
        "local_source_dir": local_source_dir.as_posix(),
        "external_holdout_dir": external_holdout_dir.as_posix(),
        "notes": [
            "No shot series is shared between train and validation.",
            "Shots without expert events remain explicitly unlabeled.",
            "Unreadable files under data/raw/invalid are excluded from the dataset.",
            "External test shots are excluded from fitting and threshold selection.",
            "Annotation events are copied unchanged from the source expert file.",
        ],
        "train": train_rows,
        "validation": validation_rows,
        "test": holdout_rows,
        "excluded": excluded_rows,
    }

    for path in (
        pseudo_output_path,
        manifest_output_path,
        table_output_path,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
    pseudo_output_path.write_text(
        json.dumps(generated_pseudo, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest_output_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    fieldnames = [
        "shot_id",
        "role",
        "supervision",
        "relative_path",
        "category",
        "review_status",
        "shot_label",
        "positive_events",
        "false_positive_events",
        "uncertain_events",
    ]
    with table_output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(train_rows + validation_rows)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-expert", default="data/annotations/expert_events_.json"
    )
    parser.add_argument(
        "--source-pseudo", default="data/dataset/wavelet_pseudo_labels.json"
    )
    parser.add_argument(
        "--pseudo-output",
        default="data/dataset/wavelet_pseudo_labels_grouped_v2.json",
    )
    parser.add_argument(
        "--manifest-output", default="data/annotations/expert_split_v2.json"
    )
    parser.add_argument(
        "--table-output", default="data/annotations/expert_split_v2.tsv"
    )
    parser.add_argument("--local-source-dir", default=str(DEFAULT_LOCAL_SOURCE_DIR))
    parser.add_argument(
        "--external-holdout-dir", default=str(DEFAULT_EXTERNAL_HOLDOUT_DIR)
    )
    args = parser.parse_args()
    manifest = build_split(
        source_expert_path=args.source_expert,
        source_pseudo_path=args.source_pseudo,
        pseudo_output_path=args.pseudo_output,
        manifest_output_path=args.manifest_output,
        table_output_path=args.table_output,
        local_source_dir=args.local_source_dir,
        external_holdout_dir=args.external_holdout_dir,
    )
    print(
        "Built expert split: "
        f"train={len(manifest['train'])}, "
        f"validation={len(manifest['validation'])}, "
        f"test={len(manifest['test'])}, "
        f"excluded={len(manifest['excluded'])}"
    )


if __name__ == "__main__":
    main()
