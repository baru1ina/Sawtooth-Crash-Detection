import argparse
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from config.path import (
    DEFAULT_EXPERT_LABELS_PATH,
    DEFAULT_FEATURE_ML_PROFILE,
    DEFAULT_MODEL_PATH,
    DEFAULT_PSEUDO_LABELS_PATH,
    FEATURE_ML_PROFILES,
    RESULTS_DIR,
    SXR_CHANNELS,
    source_dir as DEFAULT_SOURCE_DIR,
)
from src.detection.cpd_pipeline import detect_on_shot as cpd_detection
from src.detection.posr_pipeline import detect_on_shot as posr_detection
from src.detection.wavelet_pipeline import detect_on_shot as wavelet_detection
from src.io.detection_results import ShotReport, shot_number
from src.io.loader import SHTLoader
from src.logger import setup_logger
from src.io.parse_cli import parse_cli_args

DetectionFn = Callable[..., object]

def ml_detection(*args, **kwargs):
    from src.detection.ml_pipeline import detect_on_shot

    return detect_on_shot(*args, **kwargs)


DETECTION_METHODS: Dict[str, DetectionFn] = {
    "wavelet": wavelet_detection,
    "cpd_features": cpd_detection,
    "cpd": cpd_detection,
    "wavelet_posr": posr_detection,
    "feature_ml": ml_detection,
}

def main(
    mode: str,
    source_dir: Optional[str] = None,
    method: str = "wavelet",
    files_channels: Optional[List[Tuple[str, Optional[str]]]] = None,
    log_to_file: bool = True,
    log_file_path: Optional[str] = None,
    wt_thresholds: Optional[List[float]] = None,
    multichannel: bool = False,
    channels: Optional[List[str]] = None,
    min_channels: int = 2,
    coincidence_window: float = 0.3e-3,
    downsample: int = 10,
    ml_downsample: int = 5,
    plot: bool = True,
    debug: bool = False,
    penalty: float = 3.0,
    cpd_model: str = "rbf",
    wavelet_name: str = "mexh",
    cpd_score_threshold: float = 3.0,
    posr_sigma: Optional[float] = None,
    posr_threshold: float = 6.0,
    posr_score_threshold: float = 2.5,
    model_path: Optional[str] = None,
    sequence_model_path: Optional[str] = None,
    fallback_model_path: Optional[str] = None,
    fallback_probability_threshold: Optional[float] = None,
    fallback_trigger_probability: Optional[float] = 0.10,
    probability_threshold: Optional[float] = None,
    ml_proposal_threshold: float = 1.0,
    ml_event_merge_window: float = 0.5e-3,
    ml_event_merge_strategy: str = "adaptive_period",
    ml_event_merge_period_fraction: float = 0.50,
    ml_event_merge_min_radius: float = 0.12e-3,
    ml_event_merge_max_radius: float = 0.80e-3,
    ml_event_merge_confidence_threshold: float = 0.20,
    ml_proposal_coincidence_window: float = 0.10e-3,
    ml_proposal_source: str = "posr",
    ml_cpd_penalty: float = 3.0,
    ml_cpd_model: str = "rbf",
    pseudo_labels_path: str = DEFAULT_PSEUDO_LABELS_PATH,
    expert_labels_path: Optional[str] = DEFAULT_EXPERT_LABELS_PATH,
    candidates_output: Optional[str] = None,
    features_output: Optional[str] = None,
    metrics_output: Optional[str] = None,
    ml_backend: str = "sklearn_hgb",
    ml_feature_profile: str = DEFAULT_FEATURE_ML_PROFILE,
    ml_plateau_level_fraction: float = 0.8,
    ml_plateau_hold: float = 0.5e-3,
    random_state: int = 42,
    wavelet_use_local_period_nms=True,
    ml_proposal_window_us: float = 0.0,
    results_dir: Optional[str] = RESULTS_DIR,
):
    if log_file_path is None:
        log_file_path = f"log_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log"

    logger = setup_logger(log_to_file=log_to_file, log_file_path=log_file_path)
    logger.info(f"Starting program in {mode} mode")

    method = method.lower()

    if mode == "train":
        if method == "feature_ml":
            from src.detection.ml.train.feature_ml_pipeline import (
                train_feature_ml_from_pseudo_labels,
            )

            train_feature_ml_from_pseudo_labels(
                logger=logger,
                pseudo_labels_path=pseudo_labels_path,
                expert_labels_path=expert_labels_path,
                source_dir=source_dir,
                candidates_output=candidates_output,
                features_output=features_output,
                model_output=model_path,
                metrics_output=metrics_output,
                backend=ml_backend,
                random_state=random_state,
                downsample=ml_downsample,
                posr_threshold=ml_proposal_threshold,
                event_merge_window_s=ml_event_merge_window,
                proposal_source=ml_proposal_source,
                cpd_penalty=ml_cpd_penalty,
                cpd_model=ml_cpd_model,
                proposal_coincidence_window_s=ml_proposal_coincidence_window,
                feature_profile=ml_feature_profile,
                plateau_level_fraction=ml_plateau_level_fraction,
                plateau_hold_s=ml_plateau_hold,
                debug=debug,
            )
            return
        raise ValueError(
            "mode=train supports only method=feature_ml; "
            f"got method={method}"
        )

    if mode != "detect":
        raise ValueError(f"Unsupported mode: {mode}")

    if method not in DETECTION_METHODS:
        raise ValueError(
            f"Unknown detection method: {method}. "
            f"Available: {sorted(DETECTION_METHODS)}"
        )

    if method == "feature_ml":
        model_path = model_path or DEFAULT_MODEL_PATH

    if not files_channels:
        logger.error("No files for detection")
        logger.newline()
        raise ValueError("No files for detection")

    resolved_source_dir = source_dir or DEFAULT_SOURCE_DIR
    loader = SHTLoader(resolved_source_dir, logger=logger)
    root = Path(results_dir).expanduser() if results_dir and not debug else None
    if root is not None:
        root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        protocol = root / f"run_{stamp}.log"
        protocol.write_text(
            f"method={method}  source={resolved_source_dir}  multichannel={multichannel}\n"
            "Номер разряда\tКанал\tСтатус\tЧисло срывов или причина\n",
            encoding="utf-8",
        )
    detector_fn = DETECTION_METHODS[method]
    wt_thresholds = wt_thresholds or [1.0] * len(files_channels)
    if len(wt_thresholds) < len(files_channels):
        wt_thresholds = wt_thresholds + [1.0] * (len(files_channels) - len(wt_thresholds))

    logger.info(f"Detection method: {method}")
    logger.info(f"Multichannel: {multichannel}")

    for i, (filename, channel_name) in enumerate(files_channels):
        selected_channel = channel_name or "SXR 50 mkm"

        report = None
        events = None
        error = None
        try:
            common_kwargs = dict(
                source_dir=resolved_source_dir,
                filename=filename,
                logger=logger,
                channel_name=selected_channel,
            )

            if root is not None:
                report = ShotReport(root, filename, selected_channel, method)
                common_kwargs["report"] = report

            if method == "wavelet":
                events = detector_fn(
                    **common_kwargs,
                    wt_threshold=wt_thresholds[i],
                    downsample=downsample,
                    multichannel=multichannel,
                    channels=channels,
                    min_channels=min_channels,
                    coincidence_window=coincidence_window,
                    plot=plot,
                    debug=debug,
                    wavelet_use_local_period_nms=wavelet_use_local_period_nms,
                    wavelet_name=wavelet_name,
                )

            elif method in {"cpd", "cpd_features"}:
                events = detector_fn(
                    **common_kwargs,
                    penalty=penalty,
                    model=cpd_model,
                    score_threshold=cpd_score_threshold,
                    downsample=downsample,
                    multichannel=multichannel,
                    channels=channels,
                    min_channels=min_channels,
                    coincidence_window=coincidence_window,
                    plot=plot,
                    debug=debug,
                    use_features=True if method=="cpd_features" else False,
                )

            elif method in {"wavelet_posr"}:
                events = detector_fn(
                    **common_kwargs,
                    sigma=posr_sigma,
                    threshold=posr_threshold,
                    score_threshold=posr_score_threshold,
                    downsample=downsample,
                    multichannel=multichannel,
                    channels=channels,
                    min_channels=min_channels,
                    coincidence_window=coincidence_window,
                    plot=plot,
                    debug=debug,
                )

            elif method == "feature_ml":
                events = detector_fn(
                    **common_kwargs,
                    proposal_window_us=ml_proposal_window_us,
                    model_path=model_path,
                    sequence_model_path=sequence_model_path,
                    fallback_model_path=fallback_model_path,
                    fallback_probability_threshold=fallback_probability_threshold,
                    fallback_trigger_probability=fallback_trigger_probability,
                    expert_labels_path=expert_labels_path,
                    probability_threshold=probability_threshold,
                    event_merge_window_s=ml_event_merge_window,
                    event_merge_strategy=ml_event_merge_strategy,
                    event_merge_period_fraction=ml_event_merge_period_fraction,
                    event_merge_min_radius_s=ml_event_merge_min_radius,
                    event_merge_max_radius_s=ml_event_merge_max_radius,
                    event_merge_confidence_threshold=(
                        ml_event_merge_confidence_threshold
                    ),
                    multichannel=multichannel,
                    min_channels=min_channels,
                    plot=plot,
                    debug=debug,
                )

            status = "skipped" if events is None else "ok"
        except Exception as e:
            status = "error"
            error = str(e)
            logger.error(f"Error processing {filename}: {e}")
        if root is not None:
            if report is not None:
                try:
                    report.write(events, status, error)
                except OSError as exc:
                    status, error = "error", str(exc)
                    logger.error(f"Error saving {filename}: {exc}")
            with protocol.open("a", encoding="utf-8") as stream:
                if error is not None:
                    detail = error
                elif events is None:
                    detail = report.stats.get("reason", "detection skipped")
                else:
                    detail = len(events)
                print(shot_number(filename), selected_channel, status, detail, sep="\t", file=stream)
        logger.newline()

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        args, files_channels, wt_thresholds, channels = parse_cli_args(DETECTION_METHODS)
        main(
            mode=args.mode,
            source_dir=args.source_dir,
            results_dir=args.results_dir,
            method=args.method,
            files_channels=files_channels,
            wt_thresholds=wt_thresholds,
            multichannel=args.multichannel,
            channels=channels,
            min_channels=args.min_channels,
            coincidence_window=args.coincidence_window,
            downsample=args.downsample,
            plot=not args.no_plot,
            debug=args.debug,
            penalty=args.penalty,
            cpd_model=args.cpd_model,
            cpd_score_threshold=args.cpd_score_threshold,
            posr_sigma=args.posr_sigma,
            posr_threshold=args.posr_threshold,
            posr_score_threshold=args.posr_score_threshold,
            model_path=args.model_path,
            sequence_model_path=args.sequence_model_path,
            fallback_model_path=args.fallback_model_path,
            fallback_probability_threshold=args.fallback_probability_threshold,
            fallback_trigger_probability=args.fallback_trigger_probability,
            probability_threshold=args.probability_threshold,
            ml_proposal_threshold=args.ml_proposal_threshold,
            ml_proposal_window_us=args.ml_proposal_window_us,
            ml_proposal_coincidence_window=args.ml_proposal_coincidence_window,
            ml_proposal_source=args.ml_proposal_source,
            ml_cpd_penalty=args.ml_cpd_penalty,
            ml_cpd_model=args.ml_cpd_model,
            pseudo_labels_path=args.pseudo_labels_path,
            expert_labels_path=args.expert_labels_path,
            candidates_output=args.candidates_output,
            features_output=args.features_output,
            metrics_output=args.metrics_output,
            ml_backend=args.ml_backend,
            ml_feature_profile=args.ml_feature_profile,
            ml_plateau_level_fraction=args.ml_plateau_level_fraction,
            ml_plateau_hold=args.ml_plateau_hold,
            random_state=args.random_state,
        )
    else:
        main(
            mode="detect",
            method="wavelet",
            source_dir=DEFAULT_SOURCE_DIR,
            files_channels=[("sht38811.SHT", "SXR 50 mkm")],
            results_dir="results",
        )

        main(
            mode="detect",
            source_dir=DEFAULT_SOURCE_DIR,
            method="feature_ml",
            model_path="data/model_data/feature_ml_posr_sklearn_hgb_core_mhd_precursors.joblib",
            sequence_model_path="data/model_data/sequence_reranker_event_calibrated.joblib",
            fallback_model_path="data/model_data/feature_ml_posr_sklearn_hgb_reference_sxr.joblib",
            files_channels=[("sht38811.SHT", "SXR 50 mkm")],
            results_dir="results",
        )
