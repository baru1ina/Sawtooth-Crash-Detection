import argparse
from typing import  List, Optional, Tuple

from config.path import (
    DEFAULT_EXPERT_LABELS_PATH,
    DEFAULT_FEATURE_ML_PROFILE,
    DEFAULT_MODEL_PATH,
    DEFAULT_PSEUDO_LABELS_PATH,
    FEATURE_ML_PROFILES,
    RESULTS_DIR,
    SXR_CHANNELS,
)

def parse_cli_args(DETECTION_METHODS):
    parser = argparse.ArgumentParser(
        description="Sawtooth crash detection runner"
    )
    parser.add_argument("--mode", choices=["train", "detect"], required=True)
    parser.add_argument(
        "--method",
        choices=sorted(DETECTION_METHODS),
        default="wavelet",
        help="Detection method, or feature_ml for mode=train",
    )

    parser.add_argument("--file", nargs="+", help="SHT filenames for detection")
    parser.add_argument(
        "--source_dir",
        default=None,
        help=(
            "Root directory containing SHT files; detect defaults to config.path, "
            "feature_ml train defaults to the source stored in pseudo-labels"
        ),
    )
    parser.add_argument("--ch", nargs="+", help="Reference channel names, one per file")
    parser.add_argument("--wt_threshold", type=float, nargs="+", help="Wavelet energy profile threshold")

    parser.add_argument(
        "--multichannel",
        action="store_true",
        help="SXR voting for non-ML methods; minimum source-channel support for feature_ml",
    )
    parser.add_argument("--channels", nargs="+", default=None, help="SXR channels for multichannel mode")
    parser.add_argument("--min_channels", type=int, default=2)
    parser.add_argument("--coincidence_window", type=float, default=0.3e-3, help="Voting window in seconds")
    parser.add_argument("--downsample", type=int, default=10)
    parser.add_argument(
        "--ml_proposal_window_us", type=float, default=0.0,
        help="Feature-ML detection only: Hann window in microseconds for SXR "
             "proposal generation (0 disables additional smoothing)",
    )
    parser.add_argument(
        "--ml_downsample",
        type=int,
        default=5,
        help="Training-only feature-ML proposal downsample",
    )
    parser.add_argument("--results_dir", default=RESULTS_DIR, help="Save per-shot detection results and a run log (ignored in debug mode)")
    parser.add_argument("--no_plot", action="store_true")
    parser.add_argument("--debug", action="store_true")

    parser.add_argument("--penalty", type=float, default=3.0, help="CPD penalty")
    parser.add_argument("--cpd_model", default="rbf", help="CPD model/kernel: rbf, linear, cosine, l2, ...")
    parser.add_argument("--cpd_score_threshold", type=float, default=3.0)

    parser.add_argument("--posr_sigma", type=float, default=None, help="wavelet posr sigma in seconds")
    parser.add_argument("--posr_threshold", type=float, default=6.0, help="POSR threshold")
    parser.add_argument("--posr_score_threshold", type=float, default=2.5)


    parser.add_argument(
        "--model_path",
        default=None,
        help=f"Feature-ML model path; detection defaults to {DEFAULT_MODEL_PATH}",
    )
    parser.add_argument(
        "--sequence_model_path",
        default=None,
        help=(
            "Optional calibrated sequence-reranker artifact applied after the "
            "base feature-ML classifier"
        ),
    )
    parser.add_argument(
        "--fallback_model_path",
        default=None,
        help=(
            "Optional SXR-only reference_sxr model used to reconsider very-low-"
            "probability candidates rejected by the primary classifier"
        ),
    )
    parser.add_argument(
        "--fallback_probability_threshold",
        type=float,
        default=None,
        help="Fallback threshold; by default use the value saved in its model",
    )
    parser.add_argument(
        "--fallback_trigger_probability",
        type=float,
        default=0.10,
        help="Only primary probabilities at or below this value reach fallback",
    )
    parser.add_argument(
        "--probability_threshold",
        type=float,
        default=None,
        help="ML threshold; by default use the value saved with the model",
    )
    parser.add_argument(
        "--ml_proposal_threshold",
        type=float,
        default=1.0,
        help="Training-only raw POSR proposal threshold",
    )
    parser.add_argument(
        "--ml_event_merge_window",
        type=float,
        default=0.5e-3,
        help=(
            "Fallback fixed merge gap in seconds when no trusted local period exists"
        ),
    )
    parser.add_argument(
        "--ml_event_merge_strategy",
        choices=("adaptive_period", "fixed", "statistical"),
        default="adaptive_period",
        help="Post-ML candidate consolidation strategy",
    )
    parser.add_argument(
        "--ml_event_merge_period_fraction",
        type=float,
        default=0.50,
        help="Adaptive NMS radius as a fraction of the trusted local period",
    )
    parser.add_argument(
        "--ml_event_merge_min_radius",
        type=float,
        default=0.12e-3,
        help="Minimum adaptive NMS radius in seconds",
    )
    parser.add_argument(
        "--ml_event_merge_max_radius",
        type=float,
        default=0.80e-3,
        help="Maximum adaptive NMS radius in seconds",
    )
    parser.add_argument(
        "--ml_event_merge_confidence_threshold",
        type=float,
        default=0.20,
        help="Minimum local-period confidence used by adaptive NMS",
    )
    parser.add_argument(
        "--ml_proposal_coincidence_window",
        type=float,
        default=0.15e-3,
        help="Training-only window for merging SXR ML proposals in seconds",
    )
    parser.add_argument(
        "--ml_proposal_source",
        choices=("posr", "cpd", "hybrid"),
        default="posr",
        help="Training-only raw proposal generator used by feature_ml",
    )
    parser.add_argument("--ml_cpd_penalty", type=float, default=3.0, help="Training-only")
    parser.add_argument("--ml_cpd_model", default="rbf", help="Training-only")

    parser.add_argument(
        "--pseudo_labels_path",
        default=DEFAULT_PSEUDO_LABELS_PATH,
        help="Wavelet pseudo-label JSON used by feature_ml training",
    )
    parser.add_argument(
        "--expert_labels_path",
        default=DEFAULT_EXPERT_LABELS_PATH,
        help=(
            "Expert event JSON. Explicit expert edits refine wavelet labels in "
            "reviewed intervals"
        ),
    )
    parser.add_argument(
        "--candidates_output",
        default=None,
        help="Training output; default name includes the proposal source",
    )
    parser.add_argument(
        "--features_output",
        default=None,
        help="Training output; default name includes the proposal source",
    )
    parser.add_argument(
        "--metrics_output",
        default=None,
        help="Training output; default name includes the proposal source",
    )
    parser.add_argument("--ml_backend", default="sklearn_hgb")
    parser.add_argument(
        "--ml_feature_profile",
        choices=FEATURE_ML_PROFILES,
        default=DEFAULT_FEATURE_ML_PROFILE,
        help="Training-only feature map; detection reads it from the model",
    )
    parser.add_argument(
        "--ml_plateau_level_fraction",
        type=float,
        default=0.8,
        help="Training-only current fraction that opens the startup gate",
    )
    parser.add_argument(
        "--ml_plateau_hold",
        type=float,
        default=0.5e-3,
        help="Training-only time the current must remain above the plateau threshold",
    )
    parser.add_argument("--random_state", type=int, default=42)

    args = parser.parse_args()

    files_channels: List[Tuple[str, Optional[str]]] = []
    if args.mode == "detect":
        if args.file:
            ch_list = args.ch or []
            for i, filename in enumerate(args.file):
                channel_name = ch_list[i] if i < len(ch_list) else None
                files_channels.append((filename, channel_name))

    wt_thresholds = args.wt_threshold or []
    channels = args.channels or SXR_CHANNELS

    return args, files_channels, wt_thresholds, channels
