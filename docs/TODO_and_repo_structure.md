# Дипломная работа: что сделано, что осталось, структура репозитория

---

## ✅ Что сделано и вошло в ноутбук

### Данные
- [x] Загрузка и валидация pickle-файлов (shape, dtype, ranges)
- [x] `build_flat_dataset()` — (3, 1597, 5/20) → плоский (31940, 6) / (31940, 3)
- [x] Проверка incompressibility на FEM-данных (mean=1.18e-04 ✓)
- [x] Проверка σ_rr(r=1) на FEM-данных

### Общая инфраструктура
- [x] `split_by_cases()` — split по кейсам (не по точкам), KFold CV
- [x] `ZScoreScaler` — нормализация выходов (per-component z-score)
- [x] `compute_metrics()` — единые метрики для всех моделей (RMSE, R², MaxError, VM)
- [x] `von_mises_stress()` / `von_mises_strain()` — валидационные инварианты

### Модели
- [x] **Gradient Boosting** (sklearn) — отдельный GBR на каждую компоненту
- [x] **MLP + Optuna** (PyTorch) — чистый MLP без физики, 35 Optuna trials
- [x] **PINN — Stress** с 3 физическими ограничениями:
  - Радиальное равновесие dσ_rr/dr + (σ_rr−σ_θθ)/r = 0 (autograd)
  - Граничное условие σ_rr(r=1) = 0 (алгебраическое)
  - Самоуравновешенность ∫σ_zz·r dr = 0 (трапеция)
- [x] **PINN — Strain** с 2 физическими ограничениями:
  - Incompressibility ε_rr + ε_θθ + ε_zz = 0 (алгебраическое)
  - Кинематика Сен-Венана ε_r − ε_θ = r·dε_θ/dr (autograd)

### Визуализация
- [x] Профили σ(r)/ε(r) — overlay FEM + GBR + MLP + PINN (6 случайных кейсов)
- [x] Scatter — predicted vs FEM (все точки тест-выборки)
- [x] Кривые обучения PINN (data loss, physics loss, generalisation gap)
- [x] Физическая валидация (BC check, incompressibility check, Von Mises)

### Сравнительная таблица
- [x] Единый формат: GBR vs MLP vs PINN × (stress + strain)

---

## ❌ Что осталось доделать

### Критическое (без этого нельзя защищаться)

1. **Запустить ноутбук на Colab с GPU**
   - PyTorch не влезает в контейнер Claude (нужно ~2GB)
   - Ноутбук полностью готов к запуску на Colab T4
   - Ожидаемое время: 2–4 часа (основное — Optuna trials)

2. **Зафиксировать числовые результаты**
   - Записать финальную таблицу метрик
   - Сохранить best_params от Optuna для воспроизводимости
   - Сохранить чекпоинты моделей (.pt файлы)

3. **SMAPE с учётом нуля** — метрика от научника, не реализована
   - Формула: SMAPE = 2·|y−ŷ| / (|y|+|ŷ|+ε), ε для стабильности около нуля
   - Добавить в `compute_metrics()`

4. **γ_rz (сдвиговая деформация)** — 4-я компонента тензора деформаций
   - НЕ в текущих pickle-данных (только 3 компоненты)
   - Уточнить у научника: есть ли данные, или γ_rz исключена из задачи

5. **τ_rz (касательное напряжение)** — аналогично, 4-я компонента для напряжений
   - Тоже отсутствует в pickle
   - Уточнить

### Важное (повышает оценку)

6. **Эксперимент с λ_physics**
   - Запустить PINN с λ=0 (де-факто MLP) vs λ из Optuna vs λ=10·λ_opt
   - Показать, как меняются метрики и физические проверки
   - Это ключевой эксперимент для ответа на вопрос «что даёт физика?»

7. **Анализ выбросов**
   - Гистограмма ошибок MLP vs PINN
   - Подсчёт: сколько кейсов с ошибкой > 2σ
   - Научник ожидает, что PINN даст меньше выбросов

8. **Статистический анализ**
   - Запуск с несколькими random seeds (3–5)
   - Mean ± std по метрикам → доверительные интервалы
   - Без этого одно число R²=0.99 ничего не значит

9. **Рефакторинг в модульный репозиторий**
   - Сейчас всё в одном ноутбуке (удобно для запуска)
   - Для диплома нужна структура репозитория (см. ниже)

### Желательное (направления дальнейших исследований)

10. **Обратная задача** — восстановление параметров процесса по профилю
11. **Transfer learning** — обучение на одном диапазоне параметров, fine-tune на другом
12. **Полные уравнения Сен-Венана** — если будут данные с зависимостью от z
13. **Сравнение с XGBoost/CatBoost** — код уже есть в репозитории

---

## 📁 Структура Git-репозитория

```
wire_drawing_pinn/
│
├── README.md                          # Описание проекта, как запустить
├── requirements.txt                   # torch, optuna, sklearn, matplotlib, numpy
├── .gitignore                         # *.pkl, *.pt, __pycache__, .ipynb_checkpoints
│
├── data/
│   ├── README.md                      # Описание формата данных
│   ├── raw/                           # Pickle-файлы из ABAQUS (в .gitignore, большие)
│   │   ├── X_stress_components_components_pinn.pkl
│   │   ├── X_strain_components_components_pinn.pkl
│   │   ├── y_stress_components_components_pinn.pkl
│   │   └── y_strain_components_components_pinn.pkl
│   └── processed/                     # Кэшированные flat-датасеты (опционально)
│
├── src/                               # Основной код — модульная структура
│   ├── __init__.py
│   ├── data.py                        # build_flat_dataset, split_by_cases, clean_arrays
│   ├── scalers.py                     # ZScoreScaler
│   ├── metrics.py                     # compute_metrics, von_mises_*, SMAPE
│   ├── models/
│   │   ├── __init__.py
│   │   ├── mlp_baseline.py            # MLPBaseline (PyTorch, без физики)
│   │   ├── gbr_baseline.py            # GradientBoosting обёртка
│   │   └── pinn.py                    # PINNNetwork + все physics losses
│   ├── training/
│   │   ├── __init__.py
│   │   ├── optuna_search.py           # Единый Optuna pipeline (MLP и PINN)
│   │   └── train_final.py             # Финальное обучение с логированием
│   └── visualization/
│       ├── __init__.py
│       ├── profiles.py                # Графики σ(r)/ε(r)
│       ├── scatter.py                 # Scatter pred vs FEM
│       └── training_curves.py         # Кривые обучения
│
├── notebooks/                         # Ноутбуки для демонстрации
│   ├── diploma_full_pipeline.ipynb    # ← ГЛАВНЫЙ ФАЙЛ (всё в одном, для Colab)
│   └── exploration.ipynb              # EDA, эксперименты
│
├── configs/                           # Гиперпараметры лучших моделей
│   ├── best_params_stress_mlp.json
│   ├── best_params_stress_pinn.json
│   ├── best_params_strain_mlp.json
│   └── best_params_strain_pinn.json
│
├── results/                           # Результаты экспериментов
│   ├── metrics/                       # Таблицы метрик (CSV/JSON)
│   │   ├── comparison_stress.csv
│   │   └── comparison_strain.csv
│   ├── predictions/                   # Предсказания на тесте (npz)
│   ├── figures/                       # Сохранённые графики (PNG/PDF)
│   └── checkpoints/                   # Веса моделей (.pt) — в .gitignore
│
├── docs/                              # Материалы диплома
│   ├── thesis/                        # Текст работы (LaTeX или Word)
│   ├── presentation/                  # Презентация для защиты
│   ├── notes/                         # Заметки со встреч с научником
│   │   ├── ответы_на_вопросы_от_научника.docx
│   │   ├── О_чем_были_последние_созвоны.docx
│   │   └── новости_от_научника_22_03_2026.md
│   └── literature/                    # Ключевые статьи (PDF) или BibTeX
│       └── references.bib
│
├── legacy/                            # Старый код (для справки)
│   ├── gpu_optuna.py                  # Исходный MLP baseline
│   ├── analysis_functions.py          # Утилиты + KAN + sklearn
│   ├── pinn_strain_model.py           # Первая версия strain PINN
│   └── PINNs_Strains.ipynb            # Colab-ноутбук (plane 0 only)
│
└── scripts/                           # Скрипты запуска
    ├── run_all.py                     # Полный pipeline одной командой
    └── run_comparison.py              # Только сравнительная таблица
```

### Заметки по структуре:

- `data/raw/` — в `.gitignore`, данные передаются отдельно (они большие)
- `results/checkpoints/` — тоже в `.gitignore` (веса моделей ~10–50MB)
- `legacy/` — старый код не удаляется, а архивируется для истории
- `notebooks/diploma_full_pipeline.ipynb` — self-contained, можно запустить без src/
- `src/` — модульная версия того же кода для воспроизводимости и тестирования
- `docs/notes/` — все заметки от научника в одном месте (для контекста)
