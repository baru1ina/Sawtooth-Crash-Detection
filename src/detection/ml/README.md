# ML package structure

`models/` contains runtime code used while detecting crashes:

- `feature_ml_detector.py` — loads and applies the feature classifier;
- `hybrid_proposal_detector.py` — selects raw POSR, raw CPD, or their union.

`train/` contains code used only to prepare datasets or train models:

- `manifest.py` — discovers expert-classified shots and splits them by shot;
- `pseudo_labels.py` — generates wavelet teacher labels;
- `expert_labels.py` — validates versioned expert event annotations;
- `candidate_dataset.py` — builds labeled proposals for the selected source mode;
- `feature_classifier.py` — extracts features, trains and evaluates the classifier;
- `feature_ml_pipeline.py` — runs the complete feature-ML training sequence.

`annotation/` contains the browser-based expert labeling workflow:

- `app.py` — Streamlit UI for signals, reviewed intervals, and event labels;
- `backend.py` — shot catalog, multirate signal loading, and decimation;
- `store.py` — validated atomic writes with concurrent-edit detection.

`store.py` is shared unchanged by Windows and Linux and uses the
cross-platform `filelock` dependency from `requirements-ui.txt`.

`multichannel_features.py` defines the SXR-only `reference_sxr` (16),
`core_diagnostics` (160), `core_mhd_precursors` (184), and `full` (224) schemas
used in training and runtime. The precursor profile keeps the core map and adds
strictly pre-candidate MHD oscillation-growth features.

Offline feature analysis is kept out of the detector in `analysis/feature_analysis.py`.
It reads a saved model and feature matrix and exports feature coverage/missingness,
individual and physical-group permutation importance, a full Pearson correlation
matrix, strongly correlated pairs, a heatmap, and a short Markdown report.  For
the full POSR model run:

```bash
python -m src.detection.ml.analysis.feature_analysis --feature-profile full
```
`multisxr_proposals.py` unions nearby raw POSR/CPD proposals
from the configured SXR channels, retaining single-channel proposals and adding
source-evidence features. The selected source mode (`posr`, `cpd`, or `hybrid`)
runs independently on each available SXR. POSR uses its raw ML path: no physics
score filter, sawtooth mask, jump filter, or period NMS is applied before ML.
One merged event contributes one training row, with shape/noise features
for each SXR channel, including which method proposed that channel. The model
stores the schema, selected diagnostic channel profile, proposal settings,
downsample, and effective time step. Schema versions are stored inside
artifacts, not in their names.
Default output names are stable and each run overwrites its matching artifact;
CLI path arguments can be used to keep a specially named copy.
`--multichannel` now asks for at least `--min_channels` SXR sources after ML
classification; without it, all candidates remain eligible.
After each call, `FeatureMLCrashDetector.audit_records()` exposes every scored
proposal with its probability and final decision (`below_threshold`,
`insufficient_channels`, `selected`, or `suppressed_by_merge`), including the
winning proposal for a merge. Debug output also prints decision counts. This
separates proposal misses from classifier rejection and event consolidation.
Feature-ML uses adaptive local-period NMS after classification. Its radius is
`clip(0.50 * local_period, 0.12 ms, 0.80 ms)` when ACF confidence is at least
0.20; otherwise `--ml_event_merge_window` supplies the 0.50 ms fallback. The
smaller radius is used when comparing two candidates, and the largest ML
probability survives. Feature-ML estimates periods down to 0.5 ms without
changing the 1.0 ms lower limit used by the algorithmic detectors. A strict
period map remains available to features and proposals, while a permissive map
plus a confidence map is used only for event consolidation. `fixed` and
`statistical` strategies remain available for comparison.
The offline comparison runner and its methodology are isolated under
`experiments/postprocessing/`; normal training and detection do not import that
experimental package.
Feature-map comparison is similarly isolated under `experiments/feature_profiles/`.
It builds candidates once, trains every profile on the same shot split, and
writes an aggregate-only comparison without per-folder statistics.
The channel requested by `files_channels`/`--ch` is the display channel only if
its SNR is at least 2.0. Otherwise the plot falls back to the automatically
selected most reliable reference SXR and logs the requested/reference channels,
their SNR values, the threshold, and the reason for the fallback.

Wavelet pseudo-label generation runs the same `WaveletEnergyDetector` on every
available SXR with SNR at least 2. Events are clustered in time and enter the
sole `events` collection only when at least two distinct SXR channels support
them. No teacher channel is selected by the user. Single-channel detections are
dropped completely: automatic `uncertain_events` are not stored or shown.
This is still pseudo-labeling and requires expert review on hard shots. Manual
expert `uncertain` labels remain supported and exclude only their local
neighbourhood from training.
The teacher-label file defaults to `wavelet_pseudo_labels_grouped_v2.json`. Expert labels
default to `../../../data/annotations/expert_events_.json`. Expert events are
applied as explicit edits: unchanged wavelet events remain positive,
`false_positive` removes a matching wavelet event, `uncertain` excludes its
local neighbourhood, and `sawtooth` adds or confirms a positive event. A
complete `no_sawtooth` decision rejects wavelet events in its reviewed
interval. Missing expert-positive events are injected into the training candidates,
but proposal recall is measured before injection.
`build_expert_split.py` reproduces the leakage-resistant split: 100 training
shots and 31 validation shots from whole held-out series (`378xx`, `388xx`,
and `467xx`). Files in `data/holdout` remain an external test
set and are never used to fit the model or select its threshold. The generator
reads the current `expert_events_.json` and never overwrites expert annotations.
Feature-ML proposal generation defaults to downsample 5, independently of the
algorithmic detectors and the wavelet teacher grid. D-alpha channels use
positive-peak height, prominence, area, rise slope, and peak timing features
instead of the generic before/after jump descriptors. MHD and ФДУК channels use
signed local-extremum amplitude, prominence, slope, derivative reversal, and
timing features. Plasma-current channels are excluded from the classifier and
remain in preprocessing only for the plasma interval and startup gate.
Expert schema 1 also stores the shot-level `sawtooth`, `no_sawtooth`, or
`uncertain` decision. Incorrect automatic hints are stored as
`false_positive` events and become negatives only inside
explicit reviewed intervals.
ML proposals are gated until the smoothed plasma current has remained above 80%
of its robust plateau level for 0.5 ms. The wavelet teacher instead follows the
same preprocessing and masks as the ordinary single-channel wavelet detector.

Canonical commands from the repository root:

```bash
python -m pip install -r requirements-ui.txt
MPLCONFIGDIR=/tmp/mpl streamlit run src/detection/ml/annotation/app.py
python -m src.detection.ml.train.pseudo_labels --source-dir data/raw
python main.py --mode train --method feature_ml --ml_proposal_source posr --ml_feature_profile core_mhd_precursors
python -m src.detection.ml.experiments.feature_profiles.compare --proposal-source posr --backend sklearn_hgb --proposal-threshold 0.5
python main.py --mode detect --method feature_ml --file easy/sht46699.SHT --source_dir data/raw
```

Calibrate the probability threshold on final validation events after the same
`adaptive_period` consolidation used at runtime:

```bash
MPLCONFIGDIR=/tmp/mpl-sxr .venv/bin/python \
  -m src.detection.ml.experiments.event_threshold_calibration
```

The calibration preserves at least 90% validation event recall and, among the
eligible thresholds, minimizes final false events. It uses expert labels in
reviewed intervals, unchanged wavelet labels elsewhere, and excludes uncertain
regions from both positive and negative scoring. The command writes a separate
model under `data/model_data/experiments/event_threshold_v1` and does not
overwrite the runtime model.

Run the optional calibrated sequence reranker after the base classifier:

```bash
.venv/bin/python main.py \
  --mode detect \
  --method feature_ml \
  --source_dir data/holdout \
  --file sht44156.SHT \
  --model_path data/model_data/feature_ml_posr_sklearn_hgb_core_mhd_precursors.joblib \
  --sequence_model_path data/model_data/experiments/sequence_v2/sequence_reranker_event_calibrated.joblib
```

Without `--sequence_model_path`, `feature_ml` retains its original single-level
runtime behavior. With it, the detector scores all proposals with the base
model stored in the sequence artifact, constructs temporal context, applies the
sequence probability and its event-calibrated threshold, and finally runs the
same `adaptive_period` consolidation.

Train the diagnostic-independent SXR fallback using the existing
`reference_sxr` profile:

```bash
.venv/bin/python main.py \
  --mode train \
  --method feature_ml \
  --ml_feature_profile reference_sxr \
  --ml_proposal_source posr
```

The profile contains only the 16 local-shape features of the automatically
selected reference SXR; it does not load D-alpha, MHD, or FDUK channels. Enable
the saved fallback alongside the unchanged primary model with one command:

```bash
.venv/bin/python main.py \
  --mode detect \
  --method feature_ml \
  --source_dir data/holdout \
  --file 39/_60/sht39162.SHT \
  --model_path data/model_data/feature_ml_posr_sklearn_hgb_core_mhd_precursors.joblib \
  --fallback_model_path data/model_data/feature_ml_posr_sklearn_hgb_reference_sxr.joblib \
  --fallback_trigger_probability 0.10
```

Only candidates rejected by the primary pipeline with probability at or below
the trigger are reconsidered. The fallback uses its own threshold saved during
training; `--fallback_probability_threshold` can override it for an explicit
experiment. Without `--fallback_model_path`, runtime behavior is unchanged.

Add `--debug` and an expert-label file to create a per-shot comparison of the
reference SXR trace, base probabilities `bp(0)`, contextual probabilities
`bp(1)`, and events retained by `adaptive_period`:

```bash
.venv/bin/python main.py \
  --mode detect \
  --method feature_ml \
  --source_dir data/raw \
  --file hard/sht38810.SHT \
  --model_path data/model_data/feature_ml_posr_sklearn_hgb_core_mhd_precursors.joblib \
  --sequence_model_path data/model_data/experiments/sequence_v2/sequence_reranker_event_calibrated.joblib \
  --expert_labels_path data/annotations/expert_events_.json \
  --debug
```

The debug plot also marks base-positive false peaks removed by the contextual
pipeline and expert events that had a base-positive proposal but no final
accepted event. Files are saved under `../../../data/process/ml_sequence_debug`. With
`--no_plot`, the PNG is still saved but no interactive window is opened. The
diagnostic is not imported or executed without `--debug`.

Compare candidate coverage, score calibration, ranking, and feature drift on
the external 39/44 shot groups without changing either model:

```bash
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl-sxr .venv/bin/python \
  -m src.detection.ml.analysis.domain_shift
```

The wavelet detector is used by this command only as a common diagnostic
reference. Results and plots are written to
`data/process/domain_shift_39_44`; they are not used by runtime detection or
training.

Run the isolated within-shot percentile experiment (five HGB seeds, an
ensemble, and raw-plus-rank versus rank-only features):

```bash
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl-sxr .venv/bin/python \
  -m src.detection.ml.experiments.shot_rank_features
```

Its artifacts are marked `experimental_not_for_runtime` and are written under
`data/process/shot_rank_experiment`; the command does not replace the runtime
model.

On Windows PowerShell, run the annotation UI with the virtual environment's
Python directly:

```powershell
.\.venv\Scripts\python.exe -m streamlit run src/detection/ml/annotation/app.py
```

The annotation screen uses Plotly WebGL traces. Action buttons and all
marker/event interaction live in a right-hand workspace. The four action
buttons embed the PNG assets from `annotation/media` and retain full action
names as hover tooltips. Their order is add, mark false, select interval, and
inspect/edit. Free graph clicks
accumulate in a persistent queue only in add-event and interval modes. Inspect
responds only to existing teacher/manual markers, while reject responds only to
teacher markers. Source paths have their own collapsible section in the left
sidebar. A separate file-navigation section groups file search, category/status
filters, and the file selector together. The channel
section uses a case-insensitive name search and a fixed-height scrollable
alphabetically sorted `st.pills` list. Selection is shown by each pill's
highlight, without a second summary area. Filtering preserves hidden selected
channels, and clearing the query restores the complete list.
New shot views initially select only SXR 50, the plasma-current channel,
D-alpha on the column, and ФДУК on the column; unavailable defaults are skipped.
Display settings and a collapsible UI log also remain in the left sidebar;
file-level decisions live in the right workspace.
The graph-view section mirrors the live Plotly viewport into a two-column X/Y
bounds grid. X is shared, while Y ranges are retained separately per selected
channel. A small browser listener built with Streamlit Components v2 captures
`plotly_relayout` after
zoom or pan and writes the actual ranges back to session state; this requires
Streamlit 1.64 or newer. A DOM observer and periodic fallback reattach the
listener whenever Streamlit replaces or reinitializes the Plotly node.
Current-crop bounds are also applied as Plotly
`minallowed`/`maxallowed` constraints. Reset restores the permitted X interval
and every channel's natural Y range.
The shot-level `no_sawtooth` decision is selected only through the file-content
field; there is no second shortcut that mutates the status, intervals, or events.
The reviewed-interval list is not exposed as a separate editor control. Event
actions maintain local trusted intervals internally, and selecting a complete
review records the full signal range automatically.
A refresh button below the file decision reloads the annotation document and
catalog, allowing an unannotated-only workflow to advance to the next file
after saving.
Annotation-rail markers also draw source-colored vertical lines through every
signal panel so their intersections with the diagnostics remain visible.
The marker rail is a taller bottom row with three non-duplicating levels:
rejected, teacher, and manual events. An
interval tool uses two graph clicks as boundaries and collects every manual and
saved teacher marker between them immediately. Its two editable boundary fields
recompute the selection automatically; there is no separate collect button.
Signal-row height is adjustable from the sidebar. The figure also reserves a
48-pixel vertical gap per subplot boundary so channel titles do not overlap,
without taking that space out of the requested signal-row height.
The right workspace is a wider bordered panel occupying roughly one third of
the main area; no width control is placed in the left sidebar. Native Streamlit
provides only its single left `st.sidebar` and no draggable `st.columns` divider.
Signal panels use a single axis border without an additional outer rectangle or
translucent fill. A `Grid` checkbox in the graph-view controls toggles grid lines
for all signal panels while leaving the annotation rail clear. The larger marker
legend is separated from the upper signal panel by extra spacing. The marker
rail has visible bottom and left axes, no mirrored frame, and a horizontal guide
for each of its three event levels. These guides are independent of the signal
panel grid toggle.
Manual events with `label=uncertain` share one
visual rule in every workflow: a yellow open circle and a yellow dashed line.
The UI is annotation-only: it does not run raw POSR, raw CPD, feature-ML, model
training, or candidate regeneration. It displays the already persisted wavelet
teacher as context. Ordinary clicks on a signal stage times for one batch
confirmation only in add-event and interval modes. The left sidebar contains files, search,
filters, channels, display settings, and a collapsible UI log; shot decisions
and saving are in the right workspace.
The pending queue is edited through the removal dropdown in the right workspace,
without a duplicated gray text list, and highlighted in Plotly: existing markers
get a cyan outline, while selected times get a dashed line
through all signal panels and a translucent tolerance band. The annotation chart uses a stable
`uirevision` and a single selection callback, while normal Streamlit widget
identity ensures updated markers are actually rendered.
Single-event editing hides the wavelet source/score and exposes only event time.
Uniform buttons mark an item as a sawtooth, possible sawtooth, or false
sawtooth. Tolerance is fixed at 0.3 ms; channel evidence is determined by the
training pipeline and is not stored in the expert event.
Channel selection, source directory, per-signal height, and current X/Y bounds
are included in a separate view revision, ensuring those controls rebuild the
chart when changed. The graph-view section stores the viewport per shot.
An optional current crop reuses `detect_plasma_interval` with the
`Ip > 20% * max(Ip)` rule and initializes those bounds to the detected plasma
interval. Explicit bounds are reapplied after every rerun, providing a stable
view while annotations change; this display-only crop does not alter labels or
training data.
Inspect mode is strictly single-event: every marker click replaces the current
selection, and even an accumulated Plotly Shift selection is collapsed to one
new marker. Teacher events expose sawtooth, possible-sawtooth, and false-
sawtooth actions. Saved manual events expose sawtooth, possible-sawtooth, and
manual deletion; inapplicable actions remain visible but disabled.
The default artifact paths are defined in `config/path.py`:
`data/dataset/wavelet_pseudo_labels_grouped_v2.json`,
`../../../data/annotations/expert_events_.json`,
`data/dataset/feature_ml_candidates_<source>.json`,
`data/dataset/feature_candidates_<source>_<profile>.npz`,
`data/model_data/feature_ml_<source>_<model>_<profile>.joblib`, and
`data/model_data/metrics/feature_ml_metrics_<source>_<model>_<profile>.json`. Here `<source>` is
`posr`, `cpd`, or `hybrid`, while `<model>` is the actual backend such as
`sklearn_hgb`, `catboost`, or `xgboost`; `<profile>` is `reference_sxr`,
`core_diagnostics`, `core_mhd_precursors`, or `full`. To save a model under another name,
pass `--model_path` to training and detection; other output paths have matching
CLI parameters.
Detection gets the proposal source, thresholds, CPD settings, SXR list,
coincidence window, and downsample from the selected model rather than CLI.
