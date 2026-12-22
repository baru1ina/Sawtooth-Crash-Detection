# Sawtooth Crash Detection

[Русский](README.md)

Detect sawtooth crashes in soft X-ray (SXR) signals from the Globus-M2 tokamak. The repository includes discharge **38811** from the paper (`data/raw/test/sht38811.SHT`). Use it to compare four detectors and review their signals in the annotation interface.

## Installation

The example was tested on Linux with CPython 3.14. Run the following commands to clone the repository and set up a virtual environment. Run all subsequent commands from the repository root.

```bash
git clone https://github.com/baru1ina/Sawtooth-Crash-Detection.git
cd Sawtooth-Crash-Detection
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For the annotation interface, run `python -m pip install -r requirements-ui.txt`. This also installs the base dependencies. On Windows, use `py -3.14 -m venv .venv` to create the environment and `.\.venv\Scripts\Activate.ps1` to activate it in PowerShell.

## Run from the terminal

```bash
python main.py
```

With no arguments, the program runs the `wavelet` detector on the `SXR 50 mkm` channel of discharge 38811. The equivalent command with explicit arguments is

```bash
python main.py --mode detect --method wavelet --source_dir data/raw/test --file sht38811.SHT --ch "SXR 50 mkm" --wt_threshold 1 --results_dir results
```

The example produces **14 detections** in the tested environment. Open the PNG in `results/sht38811/` to see the crash times overlaid on the SXR trace. The same directory contains `events.csv` with event times in seconds, along with `summary.csv` and `results.txt`. The run log at `results/run_*.log` records the status of each file (`ok`, `skipped`, or `error`). Subsequent runs on the same discharge write to `analysis_2`, `analysis_3`, and so on.

| `--method` | Detection method | Detections on the example |
| --- | --- | ---: |
| `wavelet` | Wavelet detector | 14 |
| `wavelet_posr` | POSR detector | 19 |
| `cpd` | Change-point detection on the signal | 14 |
| `cpd_features` | Change-point detection on signal features | 16 |
| `feature_ml` | Candidate classification with a trained model | Requires a model file |

Use these counts to check your installation. Assess detection accuracy by comparing the detected events with expert annotations.

**Multichannel detection.** Add `--multichannel` to look for events that coincide across SXR channels. By default, the detector uses the configured SXR channels and requires agreement between at least two channels within 0.0003 s. To select a subset, pass the channel names exactly as stored in the SHT file.

```bash
python main.py --mode detect --file sht38811.SHT --multichannel --channels "SXR 15 мкм" "SXR 50 mkm" --min_channels 2 --coincidence_window 0.0003 --results_dir results
```

**Batch processing.** Set `--source_dir` to the directory containing your shots and list one or more filenames after `--file`. The values of `--ch` and `--wt_threshold` apply to files in the same order. Missing entries default to `SXR 50 mkm` and `1.0`, respectively. For example, to process two of your own files, run

```bash
python main.py --mode detect --source_dir /path/to/shots --file first.SHT second.SHT --ch "SXR 50 mkm" "SXR 15 мкм" --wt_threshold 1 2 --results_dir results
```

Use `--no_plot` to skip the final plot. Use `--results_dir results` to write the CSV files and run log when supplying command-line arguments. In `--debug` mode, output goes to the debug directories and the program skips the `--results_dir` reports. Run `python main.py --help` for method-specific options.

## Run from a code editor

In PyCharm or VS Code, open the repository root, select the Python interpreter in `.venv`, and set the working directory to the repository root. Open `main.py` and select **Run** to process discharge 38811. To use another method, enter the arguments that follow `main.py` in the terminal command in your run configuration, for example `--mode detect --method cpd --file sht38811.SHT --results_dir results`.

You can also call the detector from the editor’s Python console or from a script in the repository root.

```python
from main import main

main(
    mode="detect",
    method="wavelet",
    source_dir="data/raw/test",
    files_channels=[("sht38811.SHT", "SXR 50 mkm")],
    results_dir="results",
    plot=True,
    log_to_file=False,
)
```

## Expert annotation interface

```bash
python -m pip install -r requirements-ui.txt
python -m streamlit run src/detection/ml/annotation/app.py
```

Open the **Local URL** printed in the terminal (usually `http://localhost:8501`). To launch the interface from an editor, configure it to run the Python module `streamlit` with the arguments `run src/detection/ml/annotation/app.py`. Use **Stop** in the editor or `Ctrl+C` in the terminal to stop the server.

Select `sht38811.SHT` under **Файл** (File). The supplied wavelet annotations in `data/demo/38811.json` contain **25 automatically generated labels** derived from multiple channels. You can select signals, zoom in, mark reviewed intervals, add events, and correct labels. Select **Сохранить** (Save) to write expert edits to `data/annotations/expert_events_.json`. To use your own files, open **Источники данных** (Data sources) and set the paths to the wavelet annotation JSON, the expert annotation file, and the SHT directory.

To regenerate the automatic labels for the example, run

```bash
python -m src.detection.ml.train.pseudo_labels --source-dir data/raw --categories test --output data/demo/38811.json
```

## Train and apply an ML model

The public example contains one discharge. Training a model, evaluating it on an independent validation set, and reproducing the metrics in the paper require the corresponding datasets and annotations. The repository does not include trained models. Install the dependencies for ML detection, training, and feature analysis with `python -m pip install -r requirements-ml.txt`.

The following commands generate labels for your training data, train a model, and apply it to discharge 38811. By default, the label generator scans the `easy`, `medium`, `hard`, and `notSaw` subdirectories of the SHT directory. Use `--categories` to specify different subdirectories.

```bash
python -m src.detection.ml.train.pseudo_labels --source-dir /path/to/training-shots --output data/dataset/training_labels.json
python main.py --mode train --method feature_ml --source_dir /path/to/training-shots --pseudo_labels_path data/dataset/training_labels.json --model_path data/model_data/model.joblib
python main.py --mode detect --method feature_ml --file sht38811.SHT --model_path data/model_data/model.joblib --results_dir results
```

If you have expert corrections for the training set, supply them with `--expert_labels_path`. The default classifier backend is `sklearn_hgb`. To use `--ml_backend catboost` or `--ml_backend xgboost`, install the corresponding package. Run `python main.py --help` for candidate generation, feature, threshold, and additional model options. The [ML documentation](src/detection/ml/README.md) describes the experimental modules.

For publication figures, run `python -m src.visualization.scientific.parse_cli --help` to see the options. Figure generation requires models, validation records, and annotations, or a prepared cache. To plot detections for a single SHT file, use `detect` mode.

## Tests

```bash
python -m pip install -r requirements-ml.txt -r requirements-ui.txt
python -m unittest discover -s tests -t .
python -m unittest discover -s tests/visualization
```

The test for overlap between the expert-annotated set and the holdout set runs when local expert annotations and the `data/holdout` directory are available.
