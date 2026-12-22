import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from src.visualization.scientific.data import (
    DEFAULT_BASE_MODEL, DEFAULT_EXPERT, DEFAULT_PSEUDO, DEFAULT_SEQUENCE_MODEL,
    candidate_pr_data, event_curves, load_or_build_dataset, timing_results,
)
from src.visualization.scientific.plotting import (
    export_figure, plot_challenging_signal, plot_feature_stages,
    plot_pr_curves, plot_timing_ecdf, write_csv, write_metadata,
)


def _paths(output_dir: Path, number: int):
    base = output_dir / f"figure_{number}"
    return base, base.with_name(base.name + "_data.csv"), base.with_name(base.name + "_metadata.json")


def generate(args) -> dict:
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    dataset = load_or_build_dataset(
        args.cache, runtime_model_path=args.base_model, sequence_model_path=args.sequence_model,
        pseudo_labels_path=args.pseudo_labels, expert_labels_path=args.expert_labels,
    )
    requested = {1, 2, 3, 4} if args.figure == "all" else {int(args.figure)}
    results = {}
    time_range = tuple(args.time_range) if args.time_range else None
    if 1 in requested:
        fig, metadata, rows = plot_feature_stages(
            dataset, shot_id=args.shot, channel=args.channel,
            time_range_s=time_range, layout=args.layout,
        )
        stem, data_path, meta_path = _paths(output, 1)
        results["figure_1"] = [str(x) for x in export_figure(fig, stem, dpi=args.dpi)]
        write_csv(rows, data_path); write_metadata(metadata, meta_path); plt.close(fig)
    if 2 in requested:
        profiles = []
        for profile in ("core_diagnostics", "core_mhd_precursors"):
            profiles.append(candidate_pr_data(
                profile, f"data/dataset/feature_candidates_posr_{profile}.npz",
                f"data/model_data/feature_ml_posr_sklearn_hgb_{profile}.joblib",
            ))
        curves = event_curves(dataset)
        working = {"feature_ml": dataset.metadata["base_working_threshold"],
                   "feature_ml_sequence": dataset.metadata["sequence_working_threshold"]}
        fig = plot_pr_curves(profiles, curves, working, layout=args.layout)
        stem, data_path, meta_path = _paths(output, 2)
        results["figure_2"] = [str(x) for x in export_figure(fig, stem, dpi=args.dpi)]
        rows = [{"algorithm": name, **row} for name, values in curves.items() for row in values]
        write_csv(rows, data_path)
        write_metadata({**dataset.metadata, "figure": 2,
                        "candidate_curves": [{k: v for k, v in item.items()
                                              if k not in {"precision", "recall", "thresholds"}}
                                             for item in profiles]}, meta_path)
        plt.close(fig)
    if 3 in requested:
        errors, summary = timing_results(dataset)
        fig = plot_timing_ecdf(errors, layout=args.layout)
        stem, data_path, meta_path = _paths(output, 3)
        results["figure_3"] = [str(x) for x in export_figure(fig, stem, dpi=args.dpi)]
        write_csv([{"algorithm": name, "absolute_error_us": error * 1e6}
                   for name, values in errors.items() for error in values], data_path)
        write_metadata({**dataset.metadata, "figure": 3, "summary": summary,
                        "interpretation_limit": "Conditional on matched events; does not measure recall."}, meta_path)
        results["timing_summary"] = summary; plt.close(fig)
    if 4 in requested:
        fig, metadata = plot_challenging_signal(
            dataset, shot_id=args.shot, channel=args.channel,
            time_range_s=time_range, layout=args.layout, example_type=args.example_type,
        )
        stem, data_path, meta_path = _paths(output, 4)
        results["figure_4"] = [str(x) for x in export_figure(fig, stem, dpi=args.dpi)]
        write_metadata(metadata, meta_path); plt.close(fig)
        write_csv([{"algorithm": name, **counts}
                   for name, counts in metadata["metrics"].items()], data_path)
    return results


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=("1", "2", "3", "4", "all"), default="all")
    parser.add_argument("--output-dir", default="data/plots/publication")
    parser.add_argument("--cache", default="data/process/publication/validation_expert_only.joblib")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--sequence-model", default=DEFAULT_SEQUENCE_MODEL)
    parser.add_argument("--pseudo-labels", default=DEFAULT_PSEUDO)
    parser.add_argument("--expert-labels", default=DEFAULT_EXPERT)
    parser.add_argument("--shot", default=None, help="Validation shot id, e.g. sht38811")
    parser.add_argument("--channel", default=None)
    parser.add_argument("--time-range", type=float, nargs=2, metavar=("START_S", "END_S"))
    parser.add_argument("--layout", choices=("single", "double"), default="double")
    parser.add_argument("--example-type", choices=("weak", "irregular"), default="weak",
                        help="Automatic selection criterion for figure 4")
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.dpi < 300: raise ValueError("Publication PNG export requires at least 300 dpi")
    if args.shot and not args.time_range:
        raise ValueError("--shot requires --time-range START_S END_S")
    print(json.dumps(generate(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
