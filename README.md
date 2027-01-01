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
- Основной рейтинг строится отдельно по датасету (`car`, `sneakers`) и протоколу (`recursive`, `walk_forward`, `zero_shot`); дубликаты по ключу `dataset + ticker + model + protocol` запрещены. Дополнительный `gradient_boosting_results.csv` при наличии выносится в supplementary-блок и не смешивается с основным рейтингом.
- Для сравнения компаний с разной волатильностью используется `RMSE(model) / RMSE(zero baseline)`; сырые RMSE разных тикеров не усредняются без нормировки. Из прогнозов также восстанавливаются `bias_pred_minus_actual = mean(predicted - actual)` и `bias_abs`; в лидерборд добавляются `mean_bias` и `mean_abs_bias`.
- Метрики пересчитываются непосредственно по сохранённым прогнозам и сверяются со сводными файлами; покрытие теста проверяется по `Data/*_preprocessed.csv` с тем же правилом `dropna` и split `70/15/15`, что и в `model_train_eval.ipynb`.
- Парное сравнение выполняется по общим датам. Используется детерминированный блочный bootstrap: **2000 ресемплов**, длина блока 10, базовый `seed=42` с детерминированным сдвигом на номер пары. Сохраняются 95% CI, bootstrap probability, двусторонний bootstrap p-value, а также Holm- и Benjamini–Hochberg-скорректированные p-value для единого семейства из **342 пар**.
- В качестве вторичной чувствительной проверки добавлен Diebold–Mariano test по squared-error loss с HAC/Newey–West дисперсией, автоматическим числом лагов и поправкой Harvey–Leybourne–Newbold. DM p-value также корректируются Holm/BH. Для recursive-прогнозов возможны перекрывающиеся ошибки, поэтому DM не заменяет блочный bootstrap.
- Результаты сохраняются в `results/comparison/`: `normalized_model_results.csv`, `model_leaderboard.csv`, `best_model_by_ticker.csv`, `recursive_vs_walk_forward.csv`, `metrics_recomputed_from_predictions.csv`, `summary_vs_predictions_check.csv`, `prediction_test_coverage.csv`, `block_bootstrap_comparisons.csv`, `bootstrap_block_sensitivity.csv` (приложение: блоки 5/10/20 при 500 ресемплах), `supplementary_experiments.csv`, `test_split_information.csv`, `conclusions_draft.txt` и 14 PNG в `figures/`. Файлы `Data/` и результаты обучения этапов 2–3 не изменяются.

## Финансовые метрики: контракт этапа 5 (v2: простые доходности и rolling VaR)

- `risk_return_analysis.ipynb` читает канонические `results/*_predictions_all.csv` и `results/*_results_all.csv`; `recursive`, `walk_forward` и `zero_shot` рассчитываются и агрегируются раздельно.
- Прогноз на дату `t` сформирован по истории до `t-1`, поэтому позиция равна `sign(predicted_t)`, а доход стратегии за `t` — `position_t * R_t`; дополнительный сдвиг позиции не используется.
- Финансовый контракт `simple_returns_rolling_var_v2`: фактическая лог-доходность переводится в простую `R_t = exp(r_t) - 1`. Стратегия: `gross_t = position_t * R_t`; `turnover_t = |position_t - position_{t-1}|`, начальная позиция равна нулю; `cost_t = (commission_rate + slippage_rate) * turnover_t + short_borrow_rate_annual / 252 * max(-position_t, 0)`; `net_t = gross_t - cost_t`.
- Базовый сценарий: комиссия `0.1%` на единицу оборота, `slippage=0`, ставка займа short `0%` годовых. При `Long → Short` и `Short → Long` оборот равен 2; открытие/закрытие из flat даёт оборот 1.
- Капитал и доходности компаундируются в пространстве простых доходностей: `Equity_t = prod_{s<=t}(1 + net_s)`, `total_return = Equity_end - 1`, `annual_return = Equity_end^(252/n) - 1`. Buy & hold использует те же простые доходности.
- Сохраняются `max_drawdown` как положительная глубина просадки по `cumprod(1 + net)`, а также волатильность, бета, Sharpe, Sortino, Calmar, hit rate, доли позиций, оборот, комиссионные, slippage, стоимость займа и общие издержки.
- Исторические VaR95/VaR99, параметрический VaR и CVaR95/CVaR99 по полному тесту являются **ex-post описательными** метриками. `VaR95_forecast` и `VaR99_forecast` — **rolling one-step-ahead** параметрические оценки: для даты `t` среднее и SD используют только `net_s`, `s < t`, окно 60 и минимум 20 наблюдений; первые 20 дат получают `NaN` и не входят в coverage.
- `results/var_backtest_diagnostics.csv` содержит для каждой из 90 стратегий число оценок, число и частоту превышений VaR95/VaR99, Kupiec POF, Christoffersen independence и объединённый conditional coverage test. `results/var_forecast_paths.csv` содержит поденные rolling VaR и флаги превышений.
- `results/risk_cost_sensitivity.csv` содержит 6 сценариев для 90 стратегий: базовая комиссия 0.1%, комиссии 0.05% и 0.20%, комиссия 0.1% + slippage 0.05%, short-borrow 1% и 5% годовых. Базовый сценарий обязан совпадать с основной таблицей.
- `rho_risk = CVaR95_hist / daily_volatility` — диагностическая кратность хвоста. `RAROI = ann_return / (CVaR95_hist * sqrt(252))` — авторская доходность на годовой CVaR95. `EC_capital_99 = z(0.99) * daily_volatility * sqrt(n)`; `RAROC = cumulative_net_return / EC_capital_99`; `EL_period = max(0, -mean(net) * n)` не вычитается повторно из чистого P&L. Единицы RAROI/RAROC — доли за соответствующий горизонт/капитал; это не стандартные банковские коэффициенты.
- Основные выходы: `results/risk_adjusted_metrics_all.csv` (90 строк, расширенная схема), `results/risk_model_summary.csv` (30 строк), `results/risk_rank_comparison.csv` (90 строк), `results/var_backtest_diagnostics.csv` (90 строк), `results/var_forecast_paths.csv`, `results/risk_cost_sensitivity.csv` (540 строк), `results/var_window_sensitivity.csv` (540 строк: окна VaR 20/60/120 × уровни 95/99) и 8 графиков в `results/charts/`.
- Предыдущая лог-пространственная версия производных результатов сохранена в `results/legacy_log_return_v1/` для сравнения версий; каноническими являются новые файлы в `results/`.
- Ограничения: направленная long/short стратегия не market-neutral; высокая относительная доходность может быть экспозицией к активу; slippage/заём/налоги в базовом сценарии не моделируются; rolling VaR опирается на нормальную аппроксимацию, а Kupiec/Christoffersen имеют низкую мощность на коротких рядах.

## Итоговый отчёт: контракт этапа 6

- `final_report.ipynb` — воспроизводимый синтез этапов 4–5: читает канонические таблицы `results/comparison/*`, `results/risk_*.csv`, `results/var_backtest_diagnostics.csv` и `results/risk_cost_sensitivity.csv`, не обучает модели заново, не пересчитывает прогнозы и не изменяет `Data/`.
- Протоколы остаются раздельными. Лучшая прогнозная модель выбирается по среднему нормированному RMSE, лучшая финансовая — по среднему RAROI с фиксированным порядком моделей как tie-breaker; топ-связка по максимальному RAROI сохраняется явно.
- В `results/final/` сохраняются 7 таблиц: `final_model_scorecard.csv` (30 строк), `final_group_leaders.csv` (6), `final_ticker_model_comparison.csv` (18), `protocol_summary.csv` (6), `ticker_protocol_summary.csv` (18; 6 тикеров × 3 протокола), `recursive_vs_walk_forward_summary.csv` (14) и `quality_financial_rank_correlation.csv` (6; для `zero_shot` корреляция `NaN`, потому что модель одна).
- В scorecard и protocol summary включаются bias, max drawdown, rolling VaR и breach rates, скорректированные bootstrap/DM-значимости, издержки и экспозиция. В `ticker_protocol_summary.csv` видно, какие тикеры определяют средний результат.
- Итоговые графики сохраняются в `results/final/figures/`: `predictive_vs_financial_scatter.png`, `final_scorecard_heatmap.png`, `best_predictive_vs_financial_matrix.png`, `protocol_effect_rmse_vs_raroi.png`, `exposure_diagnostics.png`, `robustness_dashboard.png`.
- `final_report.md` и `final_conclusions.txt` формируются из проверенных таблиц. В выводах явно разделяются прогнозное качество и финансовый результат направленной long/short-стратегии; отмечаются постоянная экспозиция, издержки, rolling VaR, множественные сравнения, малое число тикеров и то, что результаты являются технической подготовкой исследования, а не подтверждением инвестиционной гипотезы.
- Ограничение интерпретации: высокий RAROI или относительная доходность не доказывают прогнозное преимущество, поскольку стратегия не market-neutral и может зарабатывать на направленной экспозиции.

## Главные вопросы

1. Будем использовать экзагенные факторы (подписан кантракт / не подписан)
2. Что конкретно предсказывать будем (сырые цены, разности, приросты) — для текущего пайплайна выбраны лог-доходности
3. Справедлива ли оценка?
4. Какой промежуток в данных будем использовать — текущий снимок начинается с 2011-01-03 и заканчивается 2026-12-16
