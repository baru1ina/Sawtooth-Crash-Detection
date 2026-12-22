import csv
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from src.io.loader import SHTLoader
from src.logger import setup_logger
from src.visualization.scientific.data import PublicationDataset, detections_at_working_points
from src.visualization.scientific.metrics import empirical_cdf, event_metrics


WIDTHS = {"single": 3.45, "double": 7.10}
COLORS = {"signal": "#333333", "reference": "#009E73", "tp": "#0072B2",
          "fp": "#D55E00", "fn": "#CC79A7", "rejected": "#777777"}
LINESTYLES = {"wavelet": "-", "feature_ml": "--", "feature_ml_sequence": "-."}
LABELS = {"wavelet": "Wavelet", "feature_ml": "Feature-ML",
          "feature_ml_sequence": "Feature-ML + sequence"}


def publication_style():
    return mpl.rc_context({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.linewidth": 0.7, "lines.linewidth": 1.0,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    })


def _panel(ax, label: str) -> None:
    ax.text(0.01, 0.97, label, transform=ax.transAxes, ha="left", va="top",
            fontweight="bold")


def export_figure(fig, output_stem, formats=("pdf", "svg", "png"), dpi=600) -> list[Path]:
    stem = Path(output_stem); stem.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix in formats:
        path = stem.with_suffix(f".{suffix}")
        fig.savefig(path, dpi=dpi if suffix == "png" else None, bbox_inches="tight")
        paths.append(path)
    return paths


def write_csv(rows: Sequence[Mapping], path) -> Path:
    output = Path(path); output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    return output


def write_metadata(metadata: Mapping, path) -> Path:
    output = Path(path); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output


def _shot(dataset: PublicationDataset, shot_id: str):
    try: return next(item for item in dataset.shots if item.shot_id == shot_id)
    except StopIteration as exc: raise KeyError(f"Unknown validation shot: {shot_id}") from exc


def _load_signal(dataset: PublicationDataset, shot_id: str, channel: str | None = None):
    logger = setup_logger(log_to_file=False)
    channel = channel or dataset.channel_by_shot[shot_id]
    source_dir = Path(dataset.metadata["pseudo_labels_path"]).parent.parent / "raw"
    # Prefer the source_dir saved by the pseudo-label artifact when available.
    pseudo = json.loads(Path(dataset.metadata["pseudo_labels_path"]).read_text(encoding="utf-8"))
    source_dir = Path(pseudo["source_dir"])
    shot = SHTLoader(str(source_dir), logger).load_shot(
        dataset.relative_path_by_shot[shot_id], channels=[channel]
    )
    return shot.time, shot.signals[:, 0], channel


def choose_stage_example(dataset: PublicationDataset, window_s=0.012) -> tuple[str, float, float, dict]:
    """Deterministically maximise changed decisions, then candidate density."""
    bt = float(dataset.metadata["base_working_threshold"])
    st = float(dataset.metadata["sequence_working_threshold"])
    best = None
    for shot in sorted(dataset.shots, key=lambda item: item.shot_id):
        times = np.asarray([c.time for c in shot.candidates])
        if not len(times): continue
        starts = np.unique(np.r_[times, [a for a, _ in dataset.intervals_by_shot[shot.shot_id]]])
        for start in starts:
            end = start + window_s
            mask = (times >= start) & (times <= end)
            candidates = np.asarray(shot.candidates, dtype=object)[mask]
            changes = sum((float(c.meta["base_ml_probability"]) >= bt) !=
                          (float(c.meta["ml_probability"]) >= st) for c in candidates)
            expert = sum(start <= t <= end for t in dataset.expert_by_shot[shot.shot_id])
            rank = (changes, len(candidates), expert, -float(start), shot.shot_id)
            if best is None or rank > best[0]: best = (rank, shot.shot_id, float(start), float(end))
    if best is None: raise RuntimeError("No validation candidates available")
    return best[1], best[2], best[3], {"criterion": "max changed decisions, candidate density, expert events",
                                      "changed_decisions": best[0][0], "candidate_count": best[0][1]}


def plot_feature_stages(dataset: PublicationDataset, *, shot_id=None, channel=None,
                        time_range_s=None, layout="double"):
    if shot_id is None:
        shot_id, start, end, selection = choose_stage_example(dataset)
    else:
        selection = {"criterion": "manual"}
        shot = _shot(dataset, shot_id)
        start, end = time_range_s or (min(c.time for c in shot.candidates),
                                      max(c.time for c in shot.candidates))
    shot = _shot(dataset, shot_id)
    time, signal, channel = _load_signal(dataset, shot_id, channel)
    bt = float(dataset.metadata["base_working_threshold"]); st = float(dataset.metadata["sequence_working_threshold"])
    candidates = [c for c in shot.candidates if start <= c.time <= end]
    experts = [t for t in dataset.expert_by_shot[shot_id] if start <= t <= end]
    final = [t for t in detections_at_working_points(dataset)["feature_ml_sequence"][shot_id]
             if start <= t <= end]
    rejected_second = [c.time for c in candidates if float(c.meta["base_ml_probability"]) >= bt
                       and float(c.meta["ml_probability"]) < st]
    mask = (time >= start) & (time <= end)
    with publication_style():
        fig, axes = plt.subplots(4, 1, sharex=True, figsize=(WIDTHS[layout], 6.7),
                                 constrained_layout=True)
        for ax, letter in zip(axes, ("(a)", "(b)", "(c)", "(d)")):
            ax.plot(time[mask] * 1e3, signal[mask], color=COLORS["signal"],
                    lw=0.8, zorder=1)
            _panel(ax, letter)
        for t in experts: axes[0].axvline(t * 1e3, color=COLORS["reference"], ls="--", lw=0.9)
        axes[0].set_ylabel("SXR (a.u.)")
        ctimes = np.asarray([c.time for c in candidates])
        for t in ctimes: axes[1].axvline(t * 1e3, color="#0072B2", lw=0.7, alpha=0.7)
        response = np.asarray([max(c.meta.get("source_scores", [c.score])) for c in candidates])
        if len(response):
            scale = response / max(np.max(response), 1e-12)
            ymin, ymax = axes[1].get_ylim()
            axes[1].scatter(ctimes * 1e3, ymin + 0.12 * (ymax-ymin) + scale * 0.22 * (ymax-ymin),
                            marker="|", s=35, color="#0072B2", label="POSR candidates")
        axes[1].set_ylabel("SXR / POSR")
        scores = np.asarray([float(c.meta["base_ml_probability"]) for c in candidates])
        scatter = axes[2].scatter(ctimes * 1e3, np.interp(ctimes, time[mask], signal[mask]),
                                  c=scores, cmap="turbo", norm=Normalize(0, 1),
                                  s=24, alpha=1.0, edgecolors="black",
                                  linewidths=0.45, zorder=5)
        fig.colorbar(scatter, ax=axes[2], label="Model score", pad=0.01)
        axes[2].set_ylabel("SXR (a.u.)")
        for t in final: axes[3].axvline(t * 1e3, color=COLORS["tp"], lw=1.3, label="Accepted")
        for t in rejected_second: axes[3].axvline(t * 1e3, color=COLORS["rejected"], ls=":", lw=1.0,
                                                  label="Rejected by sequence")
        for t in experts: axes[3].axvline(t * 1e3, color=COLORS["reference"], ls="--", lw=0.9,
                                          label="Expert")
        handles, labels = axes[3].get_legend_handles_labels()
        unique = dict(zip(labels, handles)); axes[3].legend(unique.values(), unique.keys(), ncol=3, loc="lower right")
        axes[3].set_ylabel("SXR (a.u.)"); axes[3].set_xlabel("Time (ms)")
        axes[3].set_xlim(start * 1e3, end * 1e3)
    metadata = {**dataset.metadata, "figure": 1, "shot_id": shot_id, "channel": channel,
                "time_range_s": [start, end], "selection": selection,
                "base_threshold": bt, "sequence_threshold": st}
    rows = [{"time_s": c.time, "base_score": c.meta["base_ml_probability"],
             "sequence_score": c.meta["ml_probability"],
             "base_accepted": int(float(c.meta["base_ml_probability"]) >= bt),
             "sequence_accepted": int(float(c.meta["ml_probability"]) >= st)} for c in candidates]
    return fig, metadata, rows


def plot_pr_curves(candidate_curves, event_curves, working_points, layout="double"):
    with publication_style():
        fig, axes = plt.subplots(1, 2, figsize=(WIDTHS[layout], 3.1), constrained_layout=True)
        styles = (("#0072B2", "-"), ("#D55E00", "--"))
        for curve, (color, ls) in zip(candidate_curves, styles):
            axes[0].plot(curve["recall"], curve["precision"], color=color, ls=ls,
                         label=f'{curve["profile"]} (AP={curve["average_precision"]:.3f})')
            axes[0].plot(curve["working_recall"], curve["working_precision"], "o", color=color,
                         markeredgecolor="black", ms=4)
        for (name, rows), (color, ls) in zip(event_curves.items(), styles):
            axes[1].plot([r["recall"] for r in rows], [r["precision"] for r in rows],
                         color=color, ls=ls, label=LABELS[name])
            wp = working_points[name]
            nearest = min(rows, key=lambda r: abs(r["threshold"] - wp))
            axes[1].plot(nearest["recall"], nearest["precision"], "o", color=color,
                         markeredgecolor="black", ms=4)
        for ax, letter in zip(axes, ("(a)", "(b)")):
            _panel(ax, letter); ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1.01), ylim=(0, 1.01))
            ax.grid(alpha=0.2); ax.legend(loc="lower left")
    return fig


def plot_timing_ecdf(errors, layout="single"):
    with publication_style():
        fig, ax = plt.subplots(figsize=(WIDTHS[layout], 2.8), constrained_layout=True)
        for i, (name, values) in enumerate(errors.items()):
            x, y = empirical_cdf(values)
            ax.step(x, y, where="post", ls=LINESTYLES[name], color=("#0072B2", "#D55E00", "#009E73")[i],
                    label=f"{LABELS[name]} ($N={len(values)}$)")
        ax.axvline(300, color="black", ls=":", lw=1, label="Matching tolerance")
        ax.set(xlabel="Absolute timing error (µs)", ylabel="Empirical cumulative fraction",
               xlim=(0, 315), ylim=(0, 1.01)); ax.grid(alpha=0.2); ax.legend(loc="lower right")
    return fig


def choose_challenging_example(dataset: PublicationDataset, window_s=0.012,
                               example_type="weak"):
    detections = detections_at_working_points(dataset)
    best = None
    for shot_id in sorted(dataset.expert_by_shot):
        refs = dataset.expert_by_shot[shot_id]
        for start, interval_end in dataset.intervals_by_shot[shot_id]:
            for anchor in refs or (start,):
                left = max(start, anchor - window_s / 2); right = min(interval_end, left + window_s)
                r = [x for x in refs if left <= x <= right]
                w = [x for x in detections["wavelet"][shot_id] if left <= x <= right]
                s = [x for x in detections["feature_ml_sequence"][shot_id] if left <= x <= right]
                wm = event_metrics(w, r); sm = event_metrics(s, r)
                gaps = np.diff(r)
                irregularity = (float(np.std(gaps) / np.mean(gaps))
                                if len(gaps) > 1 and np.mean(gaps) > 0 else 0.0)
                if example_type == "weak":
                    rank = (sm.tp - wm.tp, len(r), wm.fn, -sm.fp, -left, shot_id)
                elif example_type == "irregular":
                    rank = (irregularity, len(r), wm.fn + sm.fn, wm.fp + sm.fp,
                            -left, shot_id)
                else:
                    raise ValueError("example_type must be 'weak' or 'irregular'")
                if best is None or rank > best[0]: best = (rank, shot_id, left, right)
    if best is None: raise RuntimeError("No reviewed validation interval available")
    criterion = ("max sequence TP gain over wavelet" if example_type == "weak"
                 else "max coefficient of variation of expert-event gaps")
    return best[1], best[2], best[3], {"criterion": criterion,
                                      "criterion_value": best[0][0],
                                      "example_type": example_type}


def _classified(times, references):
    metrics = event_metrics(times, references)
    matched_d = {x.detection_index for x in metrics.matches}; matched_r = {x.reference_index for x in metrics.matches}
    return ([t for i, t in enumerate(times) if i in matched_d],
            [t for i, t in enumerate(times) if i not in matched_d],
            [t for i, t in enumerate(references) if i not in matched_r], metrics)


def plot_challenging_signal(dataset: PublicationDataset, *, shot_id=None, channel=None,
                            time_range_s=None, layout="double", example_type="weak"):
    if shot_id is None:
        shot_id, start, end, selection = choose_challenging_example(
            dataset, example_type=example_type
        )
    else:
        start, end = time_range_s or dataset.intervals_by_shot[shot_id][0]; selection = {"criterion": "manual"}
    time, signal, channel = _load_signal(dataset, shot_id, channel); mask = (time >= start) & (time <= end)
    refs = [x for x in dataset.expert_by_shot[shot_id] if start <= x <= end]
    detected = detections_at_working_points(dataset)
    algorithms = ("wavelet", "feature_ml_sequence")
    classes = {}
    with publication_style():
        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(WIDTHS[layout], 4.8), constrained_layout=True)
        for ax, letter in zip(axes, ("(a)", "(b)", "(c)")):
            ax.plot(time[mask] * 1e3, signal[mask], color=COLORS["signal"], lw=0.8); _panel(ax, letter)
        for t in refs: axes[0].axvline(t * 1e3, color=COLORS["reference"], ls="--", lw=0.9)
        for ax, name in zip(axes[1:], algorithms):
            times = [x for x in detected[name][shot_id] if start <= x <= end]
            tp, fp, fn, metrics = _classified(times, refs); classes[name] = metrics
            for values, color, marker, label in ((tp, COLORS["tp"], "o", "TP"),
                                                  (fp, COLORS["fp"], "x", "FP"),
                                                  (fn, COLORS["fn"], "v", "FN")):
                if values:
                    y = np.interp(values, time[mask], signal[mask])
                    ax.scatter(np.asarray(values) * 1e3, y, color=color, marker=marker, s=22, label=label, zorder=3)
            ax.legend(ncol=3, loc="lower right")
        for ax in axes: ax.set_ylabel("SXR (a.u.)")
        axes[-1].set_xlabel("Time (ms)"); axes[-1].set_xlim(start * 1e3, end * 1e3)
    metadata = {**dataset.metadata, "figure": 4, "shot_id": shot_id, "channel": channel,
                "time_range_s": [start, end], "selection": selection,
                "metrics": {name: {"TP": x.tp, "FP": x.fp, "FN": x.fn} for name, x in classes.items()}}
    return fig, metadata
