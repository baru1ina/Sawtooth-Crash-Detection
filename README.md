# Sawtooth Crash Detection

[English](README.en.md)

Детектирование срывов пилообразных колебаний по сигналам мягкого рентгеновского излучения (SXR) токамака «Глобус-М2». В комплекте есть пример из статьи — разряд **38811**, файл `data/raw/test/sht38811.SHT`. На нём можно сравнить четыре детектора и открыть графический интерфейс экспертной разметки.

## Установка

Проверенная конфигурация — Linux и CPython 3.14. Все команды ниже выполняются из корня репозитория.

```bash
git clone https://github.com/baru1ina/Sawtooth-Crash-Detection.git
cd Sawtooth-Crash-Detection
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Для интерфейса разметки установите `python -m pip install -r requirements-ui.txt`. Этот файл включает основные зависимости. В Windows PowerShell команды создания и активации окружения — `py -3.14 -m venv .venv` и `.\.venv\Scripts\Activate.ps1`.

## Запуск из терминала

```bash
python main.py
```

Без аргументов программа анализирует разряд 38811 методом `wavelet` по каналу `SXR 50 mkm`. Равнозначная команда с явными параметрами:

```bash
python main.py --mode detect --method wavelet --source_dir data/raw/test --file sht38811.SHT --ch "SXR 50 mkm" --wt_threshold 1 --results_dir results
```

В проверенном окружении этот пример даёт **14 отметок**. Откройте PNG в `results/sht38811/`, чтобы увидеть их на сигнале. Рядом сохраняются `events.csv` с временами в секундах, `summary.csv` и `results.txt`. Протокол `results/run_*.log` содержит статус каждого файла (`ok`, `skipped` или `error`). Повторный запуск создаёт каталог `analysis_2`, затем `analysis_3` и т. д.

| Значение `--method` | Режим | Отметки на примере выше |
| --- | --- | ---: |
| `wavelet` | Вейвлет-детектор | 14 |
| `wavelet_posr` | Детектор POSR | 19 |
| `cpd` | Поиск точек изменения сигнала | 14 |
| `cpd_features` | Поиск точек изменения по признакам | 16 |
| `feature_ml` | Классификация кандидатов обученной моделью | Требуется файл модели |

Числа в таблице служат для проверки запуска. Качество детектирования оценивают по экспертной разметке.

**Несколько каналов.** Чтобы учитывать совпадения между каналами, добавьте `--multichannel`. По умолчанию используются каналы SXR из конфигурации, требуется поддержка двух каналов, окно совпадения — 0,0003 с. Подмножество каналов можно передать явно:

```bash
python main.py --mode detect --file sht38811.SHT --multichannel --channels "SXR 15 мкм" "SXR 50 mkm" --min_channels 2 --coincidence_window 0.0003 --results_dir results
```

**Свои разряды и пакетный запуск.** Укажите каталог в `--source_dir` и одно или несколько имён после `--file`. Значения `--ch` и `--wt_threshold` сопоставляются с файлами по порядку. Для пропущенных значений используются `SXR 50 mkm` и `1.0`. Например, для двух собственных файлов:

```bash
python main.py --mode detect --source_dir /path/to/shots --file first.SHT second.SHT --ch "SXR 50 mkm" "SXR 15 мкм" --wt_threshold 1 2 --results_dir results
```

`--no_plot` отключает итоговый график. `--debug` переключает вывод в отладочные каталоги и отключает отчёты `--results_dir`. В командной строке передайте `--results_dir results`, если нужны CSV и протокол. Параметры каждого метода перечислены в `python main.py --help`.

## Запуск из редактора кода

В PyCharm или VS Code откройте корень проекта, выберите интерпретатор из `.venv` и укажите корень проекта рабочим каталогом. Запустите файл `main.py` кнопкой **Run** для примера 38811. Для другой конфигурации укажите в аргументах запуска всё, что в команде терминала следует после `main.py`, например `--mode detect --method cpd --file sht38811.SHT --results_dir results`.

Можно также создать свой скрипт в корне проекта или вызвать функцию из Python-консоли редактора:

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

## Графический интерфейс экспертной разметки

```bash
python -m pip install -r requirements-ui.txt
python -m streamlit run src/detection/ml/annotation/app.py
```

Откройте адрес **Local URL** из терминала (обычно `http://localhost:8501`). В редакторе создайте конфигурацию запуска **модуля Python** с именем `streamlit` и аргументами `run src/detection/ml/annotation/app.py`. Остановить сервер можно через **Stop** или `Ctrl+C`.

В списке «Файл» выберите `sht38811.SHT`. Поставляемая wavelet-разметка `data/demo/38811.json` содержит **25 автоматических меток**, полученных с учётом нескольких каналов. В интерфейсе можно выбирать сигналы, менять масштаб, отмечать просмотренные интервалы, добавлять события и исправлять метки. Кнопка «Сохранить» записывает экспертные правки в `data/annotations/expert_events_.json`. В панели «Источники данных» можно выбрать свои wavelet JSON, файл экспертных правок и каталог SHT.

Чтобы заново получить исходные метки для примера:

```bash
python -m src.detection.ml.train.pseudo_labels --source-dir data/raw --categories test --output data/demo/38811.json
```

## Обучение и применение ML-модели

Публичный пример содержит один разряд. Для обучения, независимой валидации и воспроизведения метрик статьи потребуются соответствующие выборки и разметка. Обученные модели в комплект не входят. Для ML-детектора, обучения и анализа признаков установите зависимости командой `python -m pip install -r requirements-ml.txt`. Ниже приведены команды для собственной выборки. Генератор ожидает подкаталоги `easy`, `medium`, `hard`, `notSaw` в каталоге SHT либо список подкаталогов в `--categories`.

```bash
python -m src.detection.ml.train.pseudo_labels --source-dir /path/to/training-shots --output data/dataset/training_labels.json
python main.py --mode train --method feature_ml --source_dir /path/to/training-shots --pseudo_labels_path data/dataset/training_labels.json --model_path data/model_data/model.joblib
python main.py --mode detect --method feature_ml --file sht38811.SHT --model_path data/model_data/model.joblib --results_dir results
```

При наличии экспертных правок для обучающей выборки передайте их через `--expert_labels_path`. Базовый backend — `sklearn_hgb`. Для `--ml_backend catboost` или `xgboost` дополнительно установите одноимённый пакет. Настройки генерации кандидатов, признаков, порогов и дополнительных моделей доступны через `python main.py --help`. Вспомогательные модули для ML-экспериментов описаны в [документации ML](src/detection/ml/README.md).

Для построения научных рисунков предусмотрен отдельный модуль: `python -m src.visualization.scientific.parse_cli --help`. Для расчёта ему нужны модели, записи валидации и разметка либо подготовленный кеш. Итоговый график для одного SHT доступен через обычный режим `detect`.

## Тесты

```bash
python -m pip install -r requirements-ml.txt -r requirements-ui.txt
python -m unittest discover -s tests -t .
python -m unittest discover -s tests/visualization
```

Проверка пересечения экспертной выборки с отложенной выполняется при наличии локальных экспертных данных и каталога `data/holdout`.
