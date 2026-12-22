source_dir = "data/raw/test"

SXR_CHANNELS = [
    "SXR 15 мкм",
    "SXR 27 мкм",
    "SXR 50 mkm",
    "SXR 80 mkm",
    "SXR 127 мкм"
]

IP_CHANNEL = "Ip внутр.(Пр2ВК) (инт.18)"

ALL_CHANNELS = SXR_CHANNELS + [IP_CHANNEL]

RESULTS_DIR = None

PATH_TO_RES_AUTOCORR = 'data/process/autocorr'
PATH_TO_RES_TEMP = 'data/process/temp_res'

DEFAULT_PSEUDO_LABELS_PATH = "data/dataset/wavelet_pseudo_labels_grouped_v2.json"
DEFAULT_EXPERT_LABELS_PATH = "data/annotations/expert_events_.json"
DEFAULT_ANNOTATION_UI_LOG_PATH = "logs/annotation_ui.log"
DEFAULT_POSTPROCESSING_EVAL_PATH = (
    "data/process/feature_ml_postprocessing_comparison.json"
)
FEATURE_ML_PROPOSAL_SOURCES = ("posr", "cpd", "hybrid")
DEFAULT_FEATURE_ML_PROPOSAL_SOURCE = "posr"
DEFAULT_FEATURE_ML_BACKEND = "sklearn_hgb"
DEFAULT_FEATURE_ML_PROFILE = "core_mhd_precursors"
FEATURE_ML_PROFILES = (
    "reference_sxr",
    "core_diagnostics",
    "core_mhd_precursors",
    "full",
)


def feature_ml_artifact_paths(
    proposal_source=DEFAULT_FEATURE_ML_PROPOSAL_SOURCE,
    model_name=DEFAULT_FEATURE_ML_BACKEND,
    feature_profile=DEFAULT_FEATURE_ML_PROFILE,
):
    proposal_source = str(proposal_source).lower()
    if proposal_source not in FEATURE_ML_PROPOSAL_SOURCES:
        raise ValueError(
            f"Unsupported feature-ML proposal source {proposal_source!r}; "
            f"expected one of {FEATURE_ML_PROPOSAL_SOURCES}"
        )
    model_name = str(model_name).lower().strip()
    if not model_name or not all(char.isalnum() or char == "_" for char in model_name):
        raise ValueError(
            "Feature-ML model name must contain only letters, digits, and underscores"
        )
    feature_profile = str(feature_profile).lower().strip()
    if feature_profile not in FEATURE_ML_PROFILES:
        raise ValueError(
            f"Feature-ML profile must be one of: {', '.join(FEATURE_ML_PROFILES)}"
        )
    return {
        "candidates": f"data/dataset/feature_ml_candidates_{proposal_source}.json",
        "features": (
            f"data/dataset/feature_candidates_{proposal_source}_{feature_profile}.npz"
        ),
        "model": (
            f"data/model_data/feature_ml_{proposal_source}_{model_name}_"
            f"{feature_profile}.joblib"
        ),
        "metrics": (
            f"data/model_data/metrics/feature_ml_metrics_{proposal_source}_{model_name}_"
            f"{feature_profile}.json"
        ),
    }


DEFAULT_MODEL_PATH = feature_ml_artifact_paths()["model"]


def feature_profile_comparison_path(
    proposal_source=DEFAULT_FEATURE_ML_PROPOSAL_SOURCE,
    model_name=DEFAULT_FEATURE_ML_BACKEND,
):
    proposal_source = str(proposal_source).lower().strip()
    model_name = str(model_name).lower().strip()
    return (
        "data/process/feature_profile_comparison_"
        f"{proposal_source}_{model_name}.json"
    )
