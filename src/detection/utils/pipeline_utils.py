from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import numpy as np

from config.channels import DiagnosticChannelProfile
from config.path import IP_CHANNEL, SXR_CHANNELS
from src.detection.utils.multichannel import MultiChannelVotingDetector
from src.io.detection_results import ShotReport
from src.io.loader import SHTLoader
from src.physics.sawtooth_filter import detect_sawtooth_hybrid
from src.preprocessing.alignment import (
    AlignedSignalSet,
    ChannelAlignmentSpec,
    align_multirate_shot,
)
from src.preprocessing.cleaning import remove_mean
from src.preprocessing.normalization import robust_scale
from src.preprocessing.plasma_detection import (
    detect_plasma_interval,
    detect_plasma_plateau_mask,
)


@dataclass
class PreparedShot:
    shot: object
    filename: str
    channel_name: str
    time_plasma: np.ndarray
    reference_signal: np.ndarray
    channel_signals: Dict[str, np.ndarray]
    dt: float
    estimated_period: float
    mask: np.ndarray
    period_map: Optional[np.ndarray] = None
    merge_period_map: Optional[np.ndarray] = None
    period_confidence_map: Optional[np.ndarray] = None
    saw_mask: Optional[np.ndarray] = None
    aligned_signals: Optional[AlignedSignalSet] = None
    feature_profile: Optional[str] = None
    channel_snr: Optional[Dict[str, float]] = None
    plasma_current_fraction: Optional[np.ndarray] = None
    plasma_plateau_mask: Optional[np.ndarray] = None
    plasma_plateau_start_s: Optional[float] = None
    report: Optional[ShotReport] = None


def preprocess_sxr_signal(signal: np.ndarray) -> np.ndarray:
    return robust_scale(remove_mean(np.asarray(signal, dtype=float)))


def safe_prehistory(time: np.ndarray, sxr_signal: np.ndarray, t_start: float) -> np.ndarray:
    pre_mask = np.asarray(time) < float(t_start)
    prehist = np.asarray(sxr_signal)[pre_mask]
    if len(prehist) >= 10:
        return prehist

    n = max(10, min(len(sxr_signal) // 20, 2000))
    return np.asarray(sxr_signal)[:n]


def prepare_shot_for_detection(
    source_dir: str,
    filename: str,
    logger,
    channel_name: str = "SXR 50 mkm",
    channels: Optional[Iterable[str]] = None,
    require_sawtooth: bool = True,
    feature_channel_profile: Optional[DiagnosticChannelProfile] = None,
    minimum_snr: Optional[float] = None,
    auto_reference_sxr: bool = False,
    enable_plasma_plateau_gate: bool = False,
    plateau_level_fraction: float = 0.8,
    plateau_hold_s: float = 0.5e-3,
    period_min_s: float = 1e-3,
    report: Optional[ShotReport] = None,
) -> Optional[PreparedShot]:
    requested_channels = list(channels or SXR_CHANNELS)
    load_channels = sorted(set(requested_channels + [channel_name, IP_CHANNEL]))

    loader = SHTLoader(source_dir, logger=logger)
    multirate_shot = None
    needs_aligned_diagnostics = bool(
        feature_channel_profile is not None and feature_channel_profile.channels
    )
    if not needs_aligned_diagnostics:
        shot = loader.load_shot(filename, channels=load_channels)
    else:
        feature_channels = feature_channel_profile.channel_names
        all_channels = list(dict.fromkeys(load_channels + feature_channels))
        multirate_shot = loader.load_multirate_shot(
            filename,
            channels=all_channels,
        )
        shot = loader.common_grid_view(multirate_shot, channels=load_channels)
    logger.info(f"Разряд: {filename}, канал: {channel_name}")
    logger.info(f"Загруженные каналы: {shot.channel_names}")

    if IP_CHANNEL not in shot.channel_names:
        logger.error(f"Ip channel '{IP_CHANNEL}' not found.")
        logger.newline()
        if report is not None:
            report.stats["reason"] = "missing plasma current channel"
        return None
    if not auto_reference_sxr and channel_name not in shot.channel_names:
        logger.error(f"Channel '{channel_name}' not found.")
        logger.newline()
        if report is not None:
            report.stats["reason"] = "missing requested SXR channel"
        return None

    ip_signal = shot.signals[:, shot.channel_names.index(IP_CHANNEL)]
    plasma_interval = detect_plasma_interval(ip_signal, shot.time)
    if plasma_interval is None:
        logger.warning("No plasma interval detected.")
        if report is not None:
            report.stats["reason"] = "no plasma interval"
        return None

    t_start, t_end = plasma_interval
    logger.info(f"Plasma interval: {t_start:.6f} – {t_end:.6f} s")

    mask = (shot.time >= t_start) & (shot.time <= t_end)
    time_plasma = shot.time[mask]
    dt = float(shot.dt)
    if report is not None:
        report.stats.update(plasma_start_s=time_plasma[0], plasma_end_s=time_plasma[-1],
                            dt_s=dt, plasma_samples=len(time_plasma))
    plasma_plateau_mask = None
    plasma_current_fraction = None
    plateau_start_index = None
    if enable_plasma_plateau_gate:
        (
            plasma_plateau_mask,
            plasma_current_fraction,
            plateau_start_index,
        ) = detect_plasma_plateau_mask(
            ip_signal[mask],
            dt,
            level_fraction=plateau_level_fraction,
            hold_s=plateau_hold_s,
        )
    plasma_plateau_start_s = (
        None
        if plateau_start_index is None
        else float(time_plasma[plateau_start_index])
    )
    if enable_plasma_plateau_gate:
        if plasma_plateau_start_s is None:
            logger.warning(
                "Plasma-current plateau was not found; ML proposal gate is closed."
            )
        else:
            logger.info(
                f"Plasma-current plateau starts at {plasma_plateau_start_s:.6f} s"
            )

    channel_snr: Dict[str, float] = {}
    for candidate_channel in requested_channels:
        if candidate_channel not in shot.channel_names:
            continue
        candidate_raw = shot.signals[:, shot.channel_names.index(candidate_channel)]
        candidate_prehistory = safe_prehistory(shot.time, candidate_raw, t_start)
        channel_snr[candidate_channel] = float(
            np.std(candidate_raw[mask]) / (np.std(candidate_prehistory) + 1e-8)
        )
    if report is not None:
        report.stats.update({f"snr_{ch}": snr for ch, snr in channel_snr.items()})
        report.stats["plateau_start_s"] = plasma_plateau_start_s
    if auto_reference_sxr:
        eligible_channels = [
            candidate_channel for candidate_channel in SXR_CHANNELS
            if candidate_channel in channel_snr and np.isfinite(channel_snr[candidate_channel])
        ]
        if not eligible_channels:
            logger.error("No usable SXR channel found for automatic reference selection.")
            logger.newline()
            if report is not None:
                report.stats["reason"] = "no usable SXR channel"
            return None
        channel_name = max(
            eligible_channels,
            key=lambda name: (channel_snr[name], name == channel_name),
        )
        logger.info(f"Selected ML reference SXR: {channel_name} (SNR={channel_snr[channel_name]:.2f})")

    ref_raw = shot.signals[:, shot.channel_names.index(channel_name)]
    reference_signal = preprocess_sxr_signal(ref_raw[mask])
    prehist = safe_prehistory(shot.time, ref_raw, t_start)

    if report is not None:
        report.stats["reference_channel"] = channel_name

    if minimum_snr is not None:
        if not np.isfinite(minimum_snr) or minimum_snr <= 0:
            raise ValueError("minimum_snr must be positive and finite")
        snr = channel_snr.get(channel_name)
        if snr is None:
            snr = float(np.std(ref_raw[mask]) / (np.std(prehist) + 1e-8))
        if not np.isfinite(snr) or snr < minimum_snr:
            logger.warning(
                f"Shot/channel rejected by the SNR-only training check: "
                f"SNR={snr:.2f} < {minimum_snr:.2f}."
            )
            logger.newline()
            if report is not None:
                report.stats["reason"] = "SNR below threshold"
            return None

    saw_result = detect_sawtooth_hybrid(
        reference_signal,
        prehist,
        dt=dt,
        logger=logger,
        ch=f"{channel_name}_{filename}",
        signal_for_snr=ref_raw[mask],
        min_period=period_min_s,
        stats=report.stats if report else None,
    )
    if len(saw_result) >= 7:
        (
            has_saw,
            _,
            estimated_period,
            period_map,
            saw_mask,
            merge_period_map,
            period_confidence_map,
        ) = saw_result[:7]
    elif len(saw_result) == 6:
        (
            has_saw,
            _,
            estimated_period,
            period_map,
            saw_mask,
            period_confidence_map,
        ) = saw_result
        merge_period_map = period_map
    elif len(saw_result) == 5:
        has_saw, _, estimated_period, period_map, saw_mask = saw_result
        merge_period_map = period_map
        period_confidence_map = None
    else:
        has_saw, _, estimated_period, period_map = saw_result
        saw_mask = None
        merge_period_map = period_map
        period_confidence_map = None
    if not has_saw:
        logger.warning(
            "Shot/channel rejected by the preliminary sawtooth check; "
            "no period map is available."
        )
        if require_sawtooth:
            logger.newline()
            if report is not None:
                report.stats["reason"] = "sawtooth pre-filter rejected signal"
            return None
        estimated_period = 3e-3
        period_map = None
        merge_period_map = None
        period_confidence_map = None
        saw_mask = None
        logger.info("Continuing without the sawtooth pre-filter for candidate generation.")

    # if has_saw:
    #     print(f"[TIME_PLASMA]: {time_plasma}")
    #     print(f"[SAW_MASK]: {saw_mask}")

    if estimated_period is None or not np.isfinite(estimated_period) or estimated_period <= 0:
        estimated_period = 3e-3
        logger.warning("No estimated sawtooth period: using 3 ms.")

    # estimated_period = 3e-3

    logger.info(f"Estimated sawtooth period: {estimated_period:.6e} s")

    channel_signals: Dict[str, np.ndarray] = {}
    for ch in requested_channels:
        if ch not in shot.channel_names:
            # logger.warning(f"Skipping missing SXR channel: {ch}")
            continue
        raw = shot.signals[:, shot.channel_names.index(ch)]
        channel_signals[ch] = preprocess_sxr_signal(raw[mask])

    if channel_name not in channel_signals:
        channel_signals[channel_name] = reference_signal

    aligned_signals = None
    if needs_aligned_diagnostics:
        alignment_specs = {}
        profile_by_name = feature_channel_profile.channels_by_name
        for name in feature_channel_profile.channel_names:
            diagnostic = profile_by_name[name]
            source_dt = None
            if multirate_shot.has_channel(name):
                source_dt = multirate_shot.get_channel(name).dt
            max_gap_s = (
                None
                if source_dt is None
                else diagnostic.max_gap_factor * source_dt
            )
            alignment_specs[name] = ChannelAlignmentSpec(
                method=diagnostic.alignment_method,
                max_gap_s=max_gap_s,
            )

        aligned_signals = align_multirate_shot(
            multirate_shot,
            target_time=time_plasma,
            channel_names=feature_channel_profile.channel_names,
            specs=alignment_specs,
        )
        direct_channels = [
            name
            for name in aligned_signals.available_channel_names
            if not aligned_signals.get_channel(name).resampled
        ]
        resampled_channels = [
            f"{name}={aligned_signals.get_channel(name).coverage:.1%}"
            for name in aligned_signals.available_channel_names
            if aligned_signals.get_channel(name).resampled
        ]
        logger.info(
            f"ML diagnostic profile: {feature_channel_profile.name}; "
            f"direct={direct_channels}; resampled={resampled_channels}; "
            f"missing={aligned_signals.missing_channel_names}"
        )

    if report is not None:
        report.stats["detector_period_s"] = estimated_period

    return PreparedShot(
        report=report,        shot=shot,
        filename=filename,
        channel_name=channel_name,
        time_plasma=time_plasma,
        reference_signal=reference_signal,
        channel_signals=channel_signals,
        dt=dt,
        estimated_period=float(estimated_period),
        mask=mask,
        period_map=period_map,
        merge_period_map=merge_period_map,
        period_confidence_map=period_confidence_map,
        saw_mask=saw_mask,
        aligned_signals=aligned_signals,
        feature_profile=(
            None if feature_channel_profile is None else feature_channel_profile.name
        ),
        channel_snr=channel_snr,
        plasma_current_fraction=plasma_current_fraction,
        plasma_plateau_mask=plasma_plateau_mask,
        plasma_plateau_start_s=plasma_plateau_start_s,
    )


def detect_single_channel_indices(
    prepared: PreparedShot,
    detector,
    downsample: int = 1,
    debug: bool = False,
) -> np.ndarray:
    """Run the canonical single-channel detector path and return full-grid indices."""

    ds = max(1, int(downsample))
    signal_ds = prepared.reference_signal[::ds]

    period_map_ds = None
    if prepared.period_map is not None:
        period_map_ds = prepared.period_map[::ds]

    active_mask_ds = None
    if prepared.saw_mask is not None:
        active_mask_ds = prepared.saw_mask[::ds]

    indices_ds = detector.detect(
        signal_ds,
        period=prepared.estimated_period,
        channel=prepared.channel_name,
        debug=debug,
        period_map=period_map_ds,
        active_mask=active_mask_ds,
    )
    indices = (np.asarray(indices_ds, dtype=int) * ds).astype(int)
    indices = indices[(indices >= 0) & (indices < len(prepared.time_plasma))]
    effective_saw_mask = prepared.saw_mask
    detector_period_map = getattr(detector, "last_period_map", None)
    if detector_period_map is not None and len(detector_period_map) == len(signal_ds):
        event_support = np.repeat(np.isfinite(detector_period_map), ds)[:len(prepared.time_plasma)]
        if effective_saw_mask is None:
            effective_saw_mask = event_support
        else:
            effective_saw_mask = np.asarray(effective_saw_mask, dtype=bool) | event_support
    if effective_saw_mask is not None and len(indices) > 0:
        indices = indices[effective_saw_mask[indices]]
    return indices


def run_single_channel_detector(
    prepared: PreparedShot,
    detector,
    logger,
    downsample: int = 1,
    plot: bool = True,
    mode: str = "detector",
    debug: bool = False,
) -> np.ndarray:
    ds = max(1, int(downsample))
    signal_ds = prepared.reference_signal[::ds]
    indices = detect_single_channel_indices(
        prepared,
        detector,
        downsample=ds,
        debug=debug,
    )
    effective_saw_mask = prepared.saw_mask
    detector_period_map = getattr(detector, "last_period_map", None)
    if detector_period_map is not None and len(detector_period_map) == len(signal_ds):
        event_support = np.repeat(np.isfinite(detector_period_map), ds)[:len(prepared.time_plasma)]
        if effective_saw_mask is None:
            effective_saw_mask = event_support
        else:
            effective_saw_mask = np.asarray(effective_saw_mask, dtype=bool) | event_support
    crash_times = prepared.time_plasma[indices]

    logger.info(f"Single-channel detections: {len(crash_times)}")
    logger.info(f"Detected reset times: {crash_times}")
    logger.newline()

    if plot:
        from src.visualization.plots import plot_with_crashes

        plot_with_crashes(
            prepared.shot, crash_times, channel_name=prepared.channel_name, mode=mode,
            output_dir=prepared.report.directory if prepared.report else None,
            mask=prepared.mask if prepared.report else None,
        )

    if debug and hasattr(detector, "last_energy") and detector.last_energy is not None:
        try:
            from src.visualization.plots import plot_signal_energy_period_map

            ds = max(1, int(downsample))
            time_ds = prepared.time_plasma[::ds]
            period_map_acf_ds = prepared.period_map[::ds] if prepared.period_map is not None else None
            period_map_ds = period_map_acf_ds
            detector_period_map = getattr(detector, "last_period_map", None)
            if detector_period_map is not None and len(detector_period_map) == len(signal_ds):
                period_map_ds = detector_period_map
            active_mask_ds = effective_saw_mask[::ds] if effective_saw_mask is not None else None
            plot_signal_energy_period_map(
                time=time_ds,
                signal=signal_ds,
                energy=detector.last_energy,
                period_map=period_map_ds,
                period_map_acf=period_map_acf_ds,
                crash_times=crash_times,
                active_mask=active_mask_ds,
                channel_name=prepared.channel_name,
                filename=prepared.filename,
                mode=f"{mode}_diagnostics",
            )
        except Exception as exc:
            logger.warning(f"Could not plot wavelet period-map diagnostics: {exc}")

    return crash_times


def run_multichannel_detector(
    prepared: PreparedShot,
    detector_factory,
    logger,
    downsample: int = 1,
    coincidence_window: float = 0.3e-3,
    min_channels: int = 2,
    plot: bool = True,
    mode: str = "detector_multichannel",
    debug: bool = False,
) -> np.ndarray:
    ds = max(1, int(downsample))
    dt_ds = prepared.dt * ds

    period_map_ds = None
    if prepared.period_map is not None:
        period_map_ds = prepared.period_map[::ds]

    active_mask_ds = None
    if prepared.saw_mask is not None:
        active_mask_ds = prepared.saw_mask[::ds]

    signals_ds = {ch: sig[::ds] for ch, sig in prepared.channel_signals.items()}
    voter = MultiChannelVotingDetector(
        detector_factory=detector_factory,
        dt=dt_ds,
        coincidence_window=coincidence_window,
        min_channels=min_channels,
    )
    indices_ds = voter.detect(
        signals_ds,
        period=prepared.estimated_period,
        debug=debug,
        period_map=period_map_ds,
        active_mask=active_mask_ds,
    )
    indices = (np.asarray(indices_ds, dtype=int) * ds).astype(int)
    indices = indices[(indices >= 0) & (indices < len(prepared.time_plasma))]
    # Each per-channel detector has already applied the ACF mask combined
    # with its own event-refined period support before channel voting.
    crash_times = prepared.time_plasma[indices]

    logger.info(f"Multichannel detections: {len(crash_times)}")
    logger.info(f"Per-channel candidates: { {ch: len(c) for ch, c in voter.channel_candidates.items()} }")
    logger.info(f"Detected reset times: {crash_times}")
    logger.newline()

    if plot:
        from src.visualization.plots import plot_with_crashes

        plot_with_crashes(
            prepared.shot, crash_times, channel_name=prepared.channel_name, mode=mode,
            output_dir=prepared.report.directory if prepared.report else None,
            mask=prepared.mask if prepared.report else None,
        )
    return crash_times
