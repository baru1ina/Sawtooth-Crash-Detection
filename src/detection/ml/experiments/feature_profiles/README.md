# Сравнение профилей признаков

Эксперимент строит candidate dataset один раз, а затем обучает все выбранные
профили на одних и тех же кандидатах, train/validation-разрядах и random seed.
Так различия в метриках относятся к карте признаков, а не к новому split.

По умолчанию сравниваются:

- `reference_sxr`;
- `core_diagnostics`;
- `core_mhd_precursors`;
- `full`.

Запуск из корня репозитория:

```bash
.venv/bin/python -m src.detection.ml.experiments.feature_profiles.compare \
  --proposal-source posr \
  --backend sklearn_hgb \
  --proposal-threshold 0.5
```

Для каждого профиля сохраняются его обычные NPZ, модель и полный metrics JSON.
Сводный JSON и Markdown записываются в `data/process/`. Сводная таблица содержит
только общие train/validation-метрики. Разбивки по каталогам `easy`, `medium`,
`hard` и `notSaw` в сравнительный отчёт не включаются, поскольку текущее
распределение файлов по этим каталогам не используется как аналитическая
группировка.

Первый прогон 06.11.2026 с POSR threshold 0.5 и `sklearn_hgb` показал общий
validation F1: `reference_sxr` — 0.8274, `core_diagnostics` — 0.8530,
`core_mhd_precursors` — 0.8500, `full` — 0.8497. Прекурсорный профиль повысил
precision с 0.8579 до 0.8651 и specificity с 0.9603 до 0.9632 относительно
core, но снизил candidate recall с 0.8482 до 0.8355. Это результат одного split,
а не основание менять профиль по умолчанию.

Значение `reference_sxr` в этом историческом прогоне относится к старой схеме
с пятью D-alpha каналами. Текущая схема профиля содержит только 16 признаков
локальной формы опорного SXR и предназначена для fallback-модели.
