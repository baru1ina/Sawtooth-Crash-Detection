from pathlib import Path
from typing import Optional

import numpy as np

from config.channels import get_feature_map_profile
from config.path import DEFAULT_MODEL_PATH
from src.detection.ml.models.feature_ml_detector import (
    FeatureMLCrashDetector,
    load_feature_ml_payload,
)
from src.detection.utils.pipeline_utils import prepare_shot_for_detection
from src.visualization.plots import plot_with_crashes


ML_MINIMUM_SNR = 2.0


def _select_display_channel(prepared, requested_channel_name: str, logger) -> str:
    """Use the requested trace only when it passes the same SNR gate as ML."""

    available_channels = set(prepared.shot.channel_names)
    channel_snr = prepared.channel_snr or {}
    requested_snr = channel_snr.get(requested_channel_name)
    reference_snr = channel_snr.get(prepared.channel_name)
    requested_is_usable = (
        requested_channel_name in available_channels
        and requested_snr is not None
        and np.isfinite(requested_snr)
        and float(requested_snr) >= ML_MINIMUM_SNR
    )
    if requested_is_usable:
        return requested_channel_name

    if requested_channel_name not in available_channels:
        reason = "channel is absent from the SHT file"
    elif requested_snr is None or not np.isfinite(requested_snr):
        reason = "its SNR could not be estimated"
    else:
        reason = (
            f"SNR={float(requested_snr):.2f} is below the required "
            f"SNR={ML_MINIMUM_SNR:.2f}"
        )
    reference_snr_text = (
        "unknown"
        if reference_snr is None or not np.isfinite(reference_snr)
        else f"{float(reference_snr):.2f}"
    )
    logger.warning(
        f"Requested display SXR {requested_channel_name!r} was rejected: {reason}. "
        f"Detected events will be plotted on the most reliable available channel "
        f"{prepared.channel_name!r} (SNR={reference_snr_text}). This avoids "
        "overlaying events found in other SXR channels on a noise-only trace."
    )
    return prepared.channel_name


def _make_ml_detector(
    dt: float,
    model_path: str,
    payload: dict,
    probability_threshold: Optional[float] = None,
    event_merge_window_s: Optional[float] = None,
    event_merge_strategy: str = "adaptive_period",
    event_merge_period_fraction: float = 0.50,
    event_merge_min_radius_s: float = 0.12e-3,
    event_merge_max_radius_s: float = 0.80e-3,
    event_merge_confidence_threshold: float = 0.20,
    sequence_model_path: Optional[str] = None,
    fallback_model_path: Optional[str] = None,
    fallback_probability_threshold: Optional[float] = None,
    fallback_trigger_probability: Optional[float] = 0.10,
):
    """Build a detector from the model, with an optional runtime merge window."""
    return FeatureMLCrashDetector(
        dt=dt,
        downsample=int(payload["downsample"]),
        model_path=model_path,
        payload=payload,
        probability_threshold=probability_threshold,
        event_merge_window_s=event_merge_window_s,
        event_merge_strategy=event_merge_strategy,
        event_merge_period_fraction=event_merge_period_fraction,
        event_merge_min_radius_s=event_merge_min_radius_s,
        event_merge_max_radius_s=event_merge_max_radius_s,
        event_merge_confidence_threshold=event_merge_confidence_threshold,
        sequence_model_path=sequence_model_path,
        fallback_model_path=fallback_model_path,
        fallback_probability_threshold=fallback_probability_threshold,
        fallback_trigger_probability=fallback_trigger_probability,
    )


def detect_on_shot(
    source_dir,
    filename,
    logger,
    channel_name="SXR 50 mkm",
    model_path: Optional[str] = None,
    probability_threshold: Optional[float] = None,
    event_merge_window_s: Optional[float] = None,
    event_merge_strategy: str = "adaptive_period",
    event_merge_period_fraction: float = 0.50,
    event_merge_min_radius_s: float = 0.12e-3,
    event_merge_max_radius_s: float = 0.80e-3,
    event_merge_confidence_threshold: float = 0.20,
    sequence_model_path: Optional[str] = None,
    fallback_model_path: Optional[str] = None,
    fallback_probability_threshold: Optional[float] = None,
    fallback_trigger_probability: Optional[float] = 0.10,
    expert_labels_path: Optional[str] = None,
    multichannel=False,
    min_channels=2,
    plot=True,
    debug=False,
    proposal_window_us: float = 0.0,
    report=None,
):
    """Run feature-ML using preprocessing and proposals saved with the model."""

    requested_channel_name = channel_name
    model_path = model_path or DEFAULT_MODEL_PATH
    payload = load_feature_ml_payload(model_path)
    proposal_config = payload["proposal_config"]
    proposal_channels = list(proposal_config["proposal_channels"])
    loaded_sxr_channels = list(
        dict.fromkeys([*proposal_channels, requested_channel_name])
    )
    downsample = int(payload["downsample"])
    feature_profile = get_feature_map_profile(payload["feature_map_profile"])
    prepared = prepare_shot_for_detection(
        report=report,
        source_dir=source_dir,
        filename=filename,
        logger=logger,
        channel_name=channel_name,
        channels=loaded_sxr_channels,
        require_sawtooth=False,
        auto_reference_sxr=True,
        minimum_snr=ML_MINIMUM_SNR,
        feature_channel_profile=feature_profile,
        enable_plasma_plateau_gate=True,
        plateau_level_fraction=float(proposal_config["plateau_level_fraction"]),
        plateau_hold_s=float(proposal_config["plateau_hold_s"]),
        period_min_s=0.5e-3,
    )
    if prepared is None:
        return None

    detector = _make_ml_detector(
        dt=prepared.dt * downsample,
        model_path=model_path,
        payload=payload,
        probability_threshold=probability_threshold,
        event_merge_window_s=event_merge_window_s,
        event_merge_strategy=event_merge_strategy,
        event_merge_period_fraction=event_merge_period_fraction,
        event_merge_min_radius_s=event_merge_min_radius_s,
        event_merge_max_radius_s=event_merge_max_radius_s,
        event_merge_confidence_threshold=event_merge_confidence_threshold,
        sequence_model_path=sequence_model_path,
        fallback_model_path=fallback_model_path,
        fallback_probability_threshold=fallback_probability_threshold,
        fallback_trigger_probability=fallback_trigger_probability,
    )

    if proposal_window_us:
        logger.info(f"SXR proposal smoothing: Hann window {proposal_window_us:g} us")
    indices = detector.detect(
        prepared,
        proposal_window_us=proposal_window_us,
        debug=debug,
        min_channels=min_channels if multichannel else 1,
    ) * downsample
    mode = (
        "feature_ml_fallback"
        if fallback_model_path
        else (
            "feature_ml_sequence"
            if sequence_model_path
            else ("feature_ml_multichannel" if multichannel else "feature_ml")
        )
    )

    indices = indices[(indices >= 0) & (indices < len(prepared.time_plasma))]
    crash_times = prepared.time_plasma[indices]
    logger.info(f"Feature-ML detections: {len(crash_times)}")
    logger.info(f"Detected reset times: {crash_times}")
    display_channel_name = _select_display_channel(
        prepared,
        requested_channel_name,
        logger,
    )
    logger.info(
        f"ML reference SXR: {prepared.channel_name}; "
        f"display SXR: {display_channel_name}"
    )
    if fallback_model_path:
        fallback_count = sum(
            record.get("route") == "reference_sxr_fallback"
            and record.get("decision") in {"selected", "suppressed_by_merge"}
            for record in detector.audit_records()
        )
        logger.info(
            f"SXR fallback accepted before final merge: {fallback_count}; "
            f"trigger p<={detector.fallback_trigger_probability:.3f}; "
            f"threshold={detector.fallback_probability_threshold:.6f}"
        )
    if debug and sequence_model_path and event_merge_strategy == "adaptive_period":
        if expert_labels_path is None:
            logger.warning(
                "Sequence debug plot skipped: expert_labels_path is not configured."
            )
        else:
            try:
                from src.detection.ml.train.expert_labels import load_expert_labels
                from src.visualization.ml_sequence_debug import (
                    plot_sequence_context_debug,
                )

                shot_id = Path(filename).stem.casefold()
                expert_shot = load_expert_labels(expert_labels_path).by_shot_id().get(
                    shot_id
                )
                if expert_shot is None:
                    logger.warning(
                        f"Sequence debug plot skipped: no expert labels for {shot_id}."
                    )
                else:
                    debug_plot_path = plot_sequence_context_debug(
                        prepared,
                        detector.audit_records(),
                        crash_times,
                        (event.time_s for event in expert_shot.positive_events),
                        probability_threshold=detector.probability_threshold,
                        shot_id=shot_id,
                        show=plot,
                    )
                    logger.info(
                        f"Sequence debug comparison saved to {debug_plot_path.resolve()}"
                    )
            except Exception as exc:
                logger.warning(f"Sequence debug plot failed: {exc}")
    logger.newline()
    if report is not None:
        report.stats["display_channel"] = display_channel_name
    if plot:
        plot_with_crashes(
            prepared.shot,
            crash_times,
            channel_name=display_channel_name,
            mode=mode,
            output_dir=report.directory if report else None,
            mask=prepared.mask if report else None,
        )
    return crash_times
