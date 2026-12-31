# TimeSeriesArticle

Пишем статью по временным рядам

## Идеи по датасетам

- акции и продажи европейских и китайских транспортных средств на территории РФ
- Nike и Puma, после подписи выгодных контрактов (посмотреть, насколько сильно поднялись акции)
- акции ии-шных компаний (OpenAI, Anthropik, ....) (лучше взять другие компании, которые их финансируют, типа NVDIA)
- Было бы классно взять датасеты с разной структурой (с сезонностью/без и например)

## Идеи по моделям

- ARIMA (SARIMA и другие вариации)
- MLP
- Рекурентные сети (LSTM, GRU)
- Градиентный бустинг
- Foundation Models

## Идеи по метрикам (как сравнивать будем)

- Базовые метрики прогнозирования
- Время обучения
- Время инференса
- Интерпретируемость

## Порядок файлов

data_exploration.ipynb -> data_preparation.ipynb -> model_train_eval.ipynb -> model_results_comparison.ipynb -> risk_return_analysis.ipynb -> final_report.ipynb

## Данные: контракт подготовки

- Источник: `yfinance`, дневные скорректированные цены закрытия (`auto_adjust=True`).
- Тикеры: `NKE`, `PUM.DE` (sneakers); `VOW3.DE`, `RNO.PA`, `LI`, `NIO` (car).
- Зафиксированный снимок: `2011-01-01` — `2026-12-16` (`end` в `yfinance` исключающий: `2026-12-17`). Скорректированные исторические цены могут пересматриваться источником, поэтому для точного воспроизведения нужен замороженный снимок `Data/*.csv`.
- Календарь: объединение торговых дней; пропуски (биржевые праздники и период до IPO) сохраняются как `NaN`, без `ffill` и интерполяции.
- Целевая переменная: `*_target = log(close_t / close_{t-1})` по последовательным валидным наблюдениям каждого тикера. После пропуска доходность на следующем валидном торге охватывает весь промежуток между торгами.
- Признаки: лаги `1..10` и скользящие `mean/std(ddof=1)/min/max` для окон `5, 10, 20, 50` считаются по валидным доходностям каждого тикера отдельно; `shift(1)` исключает попадание текущей целевой доходности в признаки. Календарные признаки общие для торгового календаря.
- Группы не смешиваются: `Data/car_data_preprocessed.csv` (4 автомобильных тикера) и `Data/sneakers_data_preprocessed.csv` (2 тикера).
- `data_exploration.ipynb` сохраняет сырые `Data/car_data.csv` и `Data/sneakers_data.csv`; `data_preparation.ipynb` строит итоговые CSV и проверяет контракт.

## Модели: контракт обучения и оценки

- `model_train_eval.ipynb` обучает ARIMA, SARIMA (сезонности 5 и 21), MLP, LightGBM, LSTM и GRU, а также оценивает zero-shot Chronos-3 отдельно для каждого из 6 тикеров; признаки одного тикера не смешиваются с признаками других.
- Для каждого тикера строки с `NaN` удаляются только по его собственным лагам/rolling и target; хронологическое разбиение `70/15/15` выполняется внутри тикера.
- ARIMA/SARIMA: гиперпараметры выбираются по validation RMSE среди сошедшихся моделей; для стационарных моделей (`d=0`) явно включается константа, для продифференцированных — нет. Лучший кандидат переобучается на `train + val`.
- MLP: `StandardScaler` для early stopping обучается только на `train`, финальный scaler — на `train + val`; test не участвует в обучении scaler'ов. Веса не видят test, `SEED = 42`.
- LightGBM: сетка из 8 конфигураций (`n_estimators ∈ {200, 400}`, `num_leaves ∈ {15, 31}`, `learning_rate ∈ {0.03, 0.05}`) обучается на `train` и сравнивается по RMSE рекурсивного прогноза на validation; лучшая конфигурация переобучается на `train + val`. Признаки строятся тем же `build_feature_row`, что и для MLP (40 признаков: 10 лагов, 16 rolling-статистик с `ddof=1`, 14 календарных).
- LSTM/GRU: унивариантная последовательность из последних 50 лог-доходностей, `hidden_size=64`, `num_layers=2`, `dropout=0.2`, до 100 эпох, `patience=12`, `batch_size=32`, `lr=1e-3`, `SEED=42`. Scaler для early stopping по recursive validation RMSE обучается только на `train`; затем scaler и модель переобучаются на `train + val` на `best_epoch` эпох. Генераторы `DataLoader` детерминированы.
- Chronos-3 (`amazon/chronos-3-tiny`) не обучается на данных статьи: контекст — только фактические лог-доходности `train + val`, выполняется один zero-shot прогноз на длину test; сохраняются медиана и квантили `q10`/`q90`. test не участвует в построении контекста.
- Сохраняются два протокола прогноза: `recursive` (рекурсивный прогноз на весь test) и `walk_forward` (одношаговый прогноз с фактически доступной историей). Для MLP и LightGBM признаки на каждом шаге пересчитываются из истории, календарные признаки берутся на прогнозируемую дату, `rolling std` считается с `ddof=1`. Для LSTM/GRU `recursive` добавляет в окно собственный прогноз, `walk_forward` — фактическую доходность. У Chronos-3 протокол `zero_shot`.
- Результаты: `results/arima_results_all.csv`, `results/mlp_results_all.csv`, `results/lightgbm_results_all.csv` (и `_car`/`_sneakers`), `results/recurrent_results_all.csv` (алиас `recurrent_results.csv`, а также `_car`/`_sneakers`), `results/chronos3_results_all.csv` (и `_car`/`_sneakers`); прогнозы: `results/*_predictions_all.csv` и per-ticker файлы. Файлы ARIMA/MLP без суффикса `_all` сохранены как алиасы. Модели, scaler'ы и важности признаков — в `models/` и `results/`.
- При изменении данных, разбиения или протокола обучения результаты всех моделей и сравнительных таблиц нужно пересчитывать согласованно.

## Сравнение результатов: контракт этапа 4

- `model_results_comparison.ipynb` использует канонические результаты этапов 2–3: `results/arima_results_all.csv`, `results/lightgbm_results_all.csv`, `results/mlp_results_all.csv`, `results/recurrent_results_all.csv`, `results/chronos3_results_all.csv` и соответствующие `*_predictions_all.csv`; старые файлы `results/comparison/*` входными данными не являются.
- Основной рейтинг строится отдельно по датасету (`car`, `sneakers`) и протоколу (`recursive`, `walk_forward`, `zero_shot`); дубликаты по ключу `dataset + ticker + model + protocol` запрещены. Если присутствует `gradient_boosting_results.csv`, он выносится в дополнительный блок и не смешивается с основным рейтингом.
- Для сравнения компаний с разной волатильностью используется отношение `RMSE(model) / RMSE(zero baseline)` и улучшение RMSE относительно нулевого прогноза; сырые RMSE разных тикеров не усредняются без нормировки.
- Метрики пересчитываются непосредственно по сохранённым прогнозам и сверяются со сводными файлами; покрытие тестовой выборки проверяется по `Data/*_preprocessed.csv` с тем же правилом `dropna` и split `70/15/15`, что и в `model_train_eval.ipynb`.
- Парное сравнение моделей выполняется по общим датам с помощью блочного bootstrap (500 ресемплов, блок 10 наблюдений, базовый `seed=42` с детерминированным сдвигом на номер пары); интервалы являются исследовательскими и не скорректированы на множественные сравнения.
- Результаты этапа сохраняются в `results/comparison/`: `normalized_model_results.csv`, `model_leaderboard.csv`, `best_model_by_ticker.csv`, `recursive_vs_walk_forward.csv`, `metrics_recomputed_from_predictions.csv`, `summary_vs_predictions_check.csv`, `prediction_test_coverage.csv`, `block_bootstrap_comparisons.csv`, `supplementary_experiments.csv`, `test_split_information.csv`, `conclusions_draft.txt` и графики `figures/*.png`. Файлы `Data/` и результаты обучения этапов 2–3 не изменяются.

## Финансовые метрики: контракт этапа 5

- `risk_return_analysis.ipynb` читает канонические `results/*_predictions_all.csv` и `results/*_results_all.csv` этапов 2–3; `recursive`, `walk_forward` и `zero_shot` рассчитываются и агрегируются раздельно.
- Прогноз на дату `t` сформирован по истории до `t-1`, поэтому позиция равна `sign(predicted_t)`, а доход стратегии за `t` — `position_t * actual_t`; дополнительный сдвиг позиции не используется, чтобы не терять первый тестовый шаг. Начальная позиция перед тестом равна нулю.
- Стратегия направленная long/short (`+1`/`-1`/`0`), не market-neutral. Издержки — `0.1%` от модуля изменения позиции `|position_t - position_{t-1}|`; `buy & hold` служит базой сравнения.
- Метрики считаются по чистой лог-доходности: накопленная и годовая доходность, относительная доходность к `buy & hold`, годовая волатильность, бета к активу, Sharpe, Sortino, Calmar, hit rate, исторические/параметрические VaR95, VaR99, CVaR95, прогнозный VaR по остаткам, `EC_capital_99`, `RAROI`, `RAROC`, а также доли long/short/flat и оборот.
- Sortino использует downside deviation по всему ряду относительно дневной безрисковой ставки; Calmar считает максимальную просадку от начального капитала `1`. `rho_risk = CVaR95_hist / daily_volatility` — диагностическая кратность хвоста к дневной волатильности. `RAROI = ann_return / (CVaR95_hist * sqrt(252))` — явно зафиксированная доходность на единицу годового CVaR95. `EC_capital_99 = z(0.99) * daily_volatility * sqrt(n)`; `RAROC = cumulative_net_pnl / EC_capital_99`, при этом `EL_period` не вычитается из уже чистого P&L повторно.
- Результаты сохраняются в `results/risk_adjusted_metrics_all.csv` (90 строк), `results/risk_model_summary.csv` (30 строк), `results/risk_rank_comparison.csv` (90 строк) и восемь графиков в `results/charts/`: `relative_return_by_model.png`, `equity_curves_recursive.png`, `equity_curves_walk_forward.png`, `equity_curves_zero_shot.png`, `risk_coefficients_vol_beta.png`, `var_comparison.png`, `var_distribution_vw_lgbm.png`, `raroi_vs_raroc_scatter.png`. Устаревшие графики прежнего пайплайна заменены.
- Ограничения интерпретации: направленная стратегия может получать значительную относительную доходность просто за счёт короткой или длинной экспозиции к активу; займ бумаг, проскальзывание сверх фиксированной ставки и налоги не моделируются.

## Итоговый отчёт: контракт этапа 6

- `final_report.ipynb` — воспроизводимый синтез этапов 4–5: читает только канонические таблицы `results/comparison/*` и `results/risk_*.csv`, не обучает модели заново, не пересчитывает прогнозы и не изменяет `Data/`.
- Протоколы `recursive`, `walk_forward` и `zero_shot` остаются раздельными; сырые RMSE разных тикеров не усредняются. Лучшая прогнозная модель выбирается по среднему нормированному RMSE, лучшая финансовая — по среднему RAROI с фиксированным порядком моделей как tie-breaker; топ-связка по максимальному RAROI сохраняется явно.
- В `results/final/` сохраняются: `final_model_scorecard.csv` (30 строк `dataset + protocol + model`), `final_group_leaders.csv` (6 строк `dataset + protocol`), `final_ticker_model_comparison.csv` (18 строк `dataset + ticker + protocol`), `protocol_summary.csv` (6 строк), `recursive_vs_walk_forward_summary.csv` (14 строк `dataset + model` для 7 обученных моделей) и `quality_financial_rank_correlation.csv` (6 строк; для `zero_shot` с одной моделью корреляция не определена и равна `NaN`).
- Итоговые графики сохраняются в `results/final/figures/`: `predictive_vs_financial_scatter.png`, `final_scorecard_heatmap.png`, `best_predictive_vs_financial_matrix.png`, `protocol_effect_rmse_vs_raroi.png`, `exposure_diagnostics.png`, `robustness_dashboard.png`.
- `final_report.md` и `final_conclusions.txt` формируются в ноутбуке из уже проверенных таблиц. В выводах явно разделяются прогнозное качество и финансовый результат направленной long/short-стратегии; отмечаются постоянная экспозиция, издержки оборота, отсутствие корректировки bootstrap на множественные сравнения и малое число тикеров.
- Ограничение интерпретации: высокий RAROI или относительная доходность не доказывают прогнозное преимущество, поскольку стратегия не market-neutral и может зарабатывать на направленной экспозиции к активу.

## Главные вопросы

1. Будем использовать экзагенные факторы (подписан кантракт / не подписан)
2. Что конкретно предсказывать будем (сырые цены, разности, приросты) — для текущего пайплайна выбраны лог-доходности
3. Справедлива ли оценка?
4. Какой промежуток в данных будем использовать — текущий снимок начинается с 2011-01-03 и заканчивается 2026-12-16
