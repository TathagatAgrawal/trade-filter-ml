# Implementation Plan: Core Modules

Nov 9, 2026 · companion to `design/project-brief.md`

This plan describes the modules needed to make the repository experiment-ready: every stage of the brief's pipeline (data → strategies → events → labels → features → validation → models → calibration/decisions → backtest → evaluation → tracking) exists, is tested, and is driven by configuration, so experiments E1–E5 and the final holdout run become "write a config, run one command" rather than "write new code". Running the experiments themselves is out of scope here.

## 1. Goals and non-goals

**Goals**

- One installable package (`trade_filter_ml`) with a module per pipeline stage and narrow, typed interfaces between stages.
- New strategies, feature groups, models, splitters, calibrators and decision rules are added by writing one class and registering it; no edits to the pipeline code.
- Every third-party library (Binance data, fynance, purgedcv, vectorbt, MLflow, Optuna) sits behind a thin adapter so it can be swapped or cross-checked.
- The leakage guards listed in the brief's pitfalls table are enforced in code and covered by tests, not left to discipline.
- The holdout period and the held-out strategy are physically hard to touch by accident.
- An end-to-end smoke run on synthetic data passes in CI.

**Non-goals (for this phase)**

- Running E1–E5, tuning on real data, or looking at any holdout data.
- The report, model cards, Streamlit explorer and Docker image (scaffolded later, once there are results).
- Parked items from the brief (sequence models, R-multiple/three-class targets, conformal abstention, stacking). The interfaces below leave room for them, but they are not implemented.

## 2. Guiding design decisions

| Decision | Choice | Rationale |
| --- | --- | --- |
| DataFrame library | pandas throughout the pipeline; polars allowed inside ingestion only | vectorbt, scikit-learn, SHAP and purgedcv all expect pandas; converting at every boundary is a source of bugs |
| Configuration | YAML files validated by pydantic models | Typed, diffable, hashable; each run's full config is logged and its hash keys cached artifacts |
| Extensibility | Abstract base class (or `Protocol`) per extension point plus a name → class registry populated by a decorator | Configs refer to components by name; adding a component never touches the runner |
| Time convention | Bars indexed by UTC open time; a signal on bar `i` is known at bar `i`'s close; entry fills at bar `i+1`'s open | Matches the brief's "never fill at the close that generated the signal"; one convention used by every module |
| Artifact caching | Each stage writes Parquet keyed by `(data_version, stage_config_hash)` plus a JSON manifest | Reproducible, cheap reruns, and the manifest is what MLflow logs as the data version |
| Pipeline orchestration | `make` targets calling a Typer CLI; DVC optional later | Satisfies the brief's `make all`, no extra infrastructure up front |
| Compute | A `compute` config block with `device: auto \| mps \| cpu` (passed to models that can use it) and CPU parallelism settings | On Apple Silicon only PyTorch can use the GPU (MPS); LightGBM, XGBoost, CatBoost, scikit-learn and SHAP's GPU paths need CUDA. Trees and linear models therefore run on all CPU cores, and throughput comes from parallel trials and folds |
| Process isolation | PyTorch and LightGBM never share a process. Model fits run in per-model worker processes; torch-dependent modules (the MLP, the fynance labeler, since `import fynance` imports torch) are imported lazily inside the functions that need them | On macOS, once `torch` is imported, multi-threaded LightGBM segfaults while constructing its `Dataset` (verified with torch 2.15 and LightGBM 4.7 on the M5, with or without MPS use, and with a single shared OpenMP runtime forced). Single-threaded LightGBM works but wastes the cores |
| Trade accounting | An in-house, event-level trade ledger is the source of truth for trading metrics; vectorbt is a cross-check backend | Meta-labeled events overlap within a symbol, which vectorbt's one-position-per-column model handles awkwardly; the ledger also guarantees identical sizing across unfiltered, random, rule and ML filters |

## 3. Package layout

```text
trade-filter-ml/
├── configs/
│   ├── base.yaml                  # paths, periods, costs, symbols, seeds
│   ├── strategies/                # donchian.yaml, bb_rsi.yaml, ema_cross.yaml
│   ├── labeling.yaml              # barrier multipliers, vertical barrier, cost model
│   ├── features.yaml              # enabled groups + group params
│   ├── models/                    # one file per model: defaults + search space
│   └── experiments/               # e1_model_family.yaml ... e5_tuning_budget.yaml, final.yaml
├── data/                          # gitignored
│   ├── raw/binance/...            # immutable downloads (zip + checksum)
│   ├── clean/v{N}/                # versioned bars Parquet + manifest.json
│   └── derived/{stage}/{hash}/    # events, labels, features, datasets, predictions
├── design/
├── reports/                       # generated tables/figures (gitignored except curated outputs)
├── preregistration.md             # created later, committed before the holdout run
├── src/trade_filter_ml/
│   ├── config/                    # pydantic schemas, YAML loading, hashing
│   ├── registry.py                # generic Registry[T] + decorators
│   ├── timeutils.py               # bar/entry/exit time conventions, period masks
│   ├── data/                      # download, clean, validate, store, access guard
│   ├── indicators/                # shared indicator implementations (ATR, RSI, EMA, ...)
│   ├── strategies/                # base, registry, donchian, bb_rsi, ema_cross
│   ├── events/                    # signals → event table
│   ├── labeling/                  # triple barrier adapter, meta-label, costs, weights
│   ├── features/                  # base, registry, groups/, builder, selection
│   ├── dataset/                   # joins events + labels + features into model-ready table
│   ├── validation/                # purge/embargo, splitters, walk-forward schedule
│   ├── models/                    # ModelSpec, registry, zoo/, preprocessing pipeline
│   ├── calibration/               # none, platt, isotonic
│   ├── decision/                  # threshold, top-quantile coverage, linear sizing
│   ├── tuning/                    # Optuna objective, nested search, trial logging
│   ├── training/                  # walk-forward trainer producing OOS predictions
│   ├── backtest/                  # trade ledger, vectorbt adapter, equity curves
│   ├── evaluation/                # metrics, controls, bootstrap, DSR, PBO, explain
│   ├── tracking/                  # MLflow wrapper, run context, trial log
│   ├── experiments/               # experiment runner + per-experiment "plans"
│   ├── synthetic/                 # synthetic bars with planted signal (tests, smoke)
│   └── cli.py                     # Typer entry point
├── tests/                         # mirrors src/ layout; fixtures/ holds hand-checked series
├── Makefile
└── .github/workflows/ci.yml
```

## 4. Core data contracts

Stages communicate only through these tables. Each has a pydantic or pandera schema checked on write and on read, so a contract violation fails loudly at the boundary that caused it.

**Bars** (`data/clean/v{N}/bars_1h.parquet`), one row per `(symbol, open_time)`: Timestamps are microsecond precision, the pandas 3 default.

| Column | Type | Notes |
| --- | --- | --- |
| `symbol` | str | e.g. `BTCUSDT` (plain strings: categoricals complicate concatenation across stages) |
| `open_time` | datetime64[us, UTC] | bar index; close time is `open_time + bar_size` |
| `open`, `high`, `low`, `close` | float64 | |
| `volume`, `quote_volume` | float64 | |
| `taker_buy_base`, `taker_buy_quote` | float64 | needed for taker-buy ratio |
| `n_trades` | int64 | |
| `is_filled` | bool | true if the bar was synthesized to fill a gap (excluded from signals, as are real bars with zero volume, which mark the start of exchange halts) |

**Events** (`derived/events/...`), one row per primary signal:

| Column | Type | Notes |
| --- | --- | --- |
| `event_id` | str | deterministic hash of `(strategy, symbol, signal_time)` |
| `strategy` | str | registry name |
| `symbol` | str | |
| `signal_time` | datetime UTC | open time of the bar whose close generated the signal |
| `t0` | datetime UTC | entry time = open time of the next bar |
| `side` | int8 | +1 long, −1 short; comes from the strategy, never predicted |
| `entry_price` | float64 | open of bar `t0` |
| `atr_at_signal` | float64 | ATR(14) at signal bar close; sets barrier width |

**Labels** (`derived/labels/...`), keyed by `event_id`:

| Column | Type | Notes |
| --- | --- | --- |
| `t1` | datetime UTC | exit time (first barrier touched) |
| `exit_reason` | category | `tp`, `sl`, `vertical` |
| `exit_price` | float64 | |
| `gross_return`, `net_return` | float64 | signed by side; net subtracts round-trip cost |
| `r_multiple` | float64 | net return / initial risk (stored now, used by parked regression target) |
| `label` | int8 | `1[net_return > 0]` |
| `uniqueness` | float64 | average uniqueness over `[t0, t1]` across all events of the same strategy (and pooled scope for E3) |
| `weight` | float64 | final sample weight (uniqueness, optionally × \|return\|) |

**Features** (`derived/features/...`): `event_id` plus one column per feature, namespaced `group__name` (e.g. `volatility__parkinson_24`), so ablations select groups by prefix.

**Dataset**: events ⋈ labels ⋈ features, plus a `period` column (`dev` / `holdout`). Events whose `t1` falls in the holdout are excluded from `dev`, so no dev label peeks across the boundary.

**OOS predictions** (`derived/predictions/...`): `event_id`, `run_id`, `fold_id`, `train_end`, `proba_raw`, `proba_cal`, `take` (bool), `size` (float).

**Trade ledger**: one row per taken trade: `event_id`, `t0`, `t1`, `side`, `size`, `net_return`, `r_multiple`, `filter_name`. Equity curves and all trade/strategy metrics derive from it.

## 5. Module specifications

### 5.1 `config` and `registry`

- `config/schemas.py`: pydantic models `BaseConfig` (paths, symbols, bar size, `dev_period`, `holdout_period`, costs, seed), `ComputeConfig` (`device`, `n_jobs`, `parallel_trials`, `parallel_folds`), `StrategyConfig`, `LabelingConfig`, `FeatureConfig`, `ModelConfig`, `SplitterConfig`, `CalibrationConfig`, `DecisionConfig`, `TuningConfig`, `ExperimentConfig`. All frozen.
- `config/loader.py`: load YAML with `${...}` interpolation from `base.yaml`, validate, return typed objects. `config_hash(obj)` produces a stable hash used for caching and logging.
- `registry.py`: a generic `Registry[T]` with `register(name)` decorator, `get(name)`, `names()`. One registry per extension point (`STRATEGIES`, `FEATURE_GROUPS`, `MODELS`, `SPLITTERS`, `CALIBRATORS`, `DECISION_RULES`, `CONTROLS`). Unknown names in a config fail at load time, before any computation.

### 5.2 `data`

- `data/binance.py`: download monthly (and daily, for the current month) 1h spot kline archives from `data.binance.vision`, verify the published `.CHECKSUM`, store zips unchanged under `data/raw/`. Idempotent; skips files already present and verified.
- `data/clean.py`: parse archives, normalize timestamps to UTC (Binance spot archives switched from millisecond to microsecond timestamps from 2025 onward, so detect the unit per file), sort, de-duplicate, reindex to a complete hourly grid, mark missing bars (`is_filled`), and write `data/clean/v{N}/` with a manifest (source file hashes, row counts, date range, code commit).
- `data/validate.py`: a quality report per symbol: gaps (count and longest), duplicates, zero-volume bars, OHLC consistency (`low ≤ open, close ≤ high`), outlier returns. Hard failures for structural errors, warnings for the rest; the report is written to `reports/data_quality/`.
- `data/access.py`: **the only way downstream code reads bars or datasets.** `load_bars(period=...)` and `load_dataset(period=..., strategies=...)` enforce two guards:
  - `period="holdout"` raises unless `final_run=True` is passed **and** `preregistration.md` exists and is committed in git with a clean working tree.
  - Events of any strategy flagged `held_out: true` in its config (the EMA crossover) are only returned when `final_run=True`.
  
  Every guarded access is logged, so the run record shows whether the holdout was touched.

### 5.3 `indicators`

A small module with the indicator definitions used by both strategies and features (ATR with Wilder smoothing, EMA, SMA, RSI, Bollinger bands, Donchian channel, ADX, MACD, stochastic). Wrap TA-Lib where available, but expose one function per indicator so strategies, barriers and features can never disagree on what "ATR(14)" means. Each function is causal (output at bar `i` depends only on bars `≤ i`), which is tested generically (see §7).

### 5.4 `strategies`

```python
class Strategy(ABC):
    """Deterministic primary strategy that emits sided signals."""

    name: ClassVar[str]
    params: StrategyParams  # frozen pydantic model, fixed defaults from the brief
    held_out: bool = False

    @property
    @abstractmethod
    def warmup_bars(self) -> int: ...

    @abstractmethod
    def raw_signal(self, bars: pd.DataFrame) -> pd.Series:
        """Side in {-1, 0, +1} per bar, computed from data up to and including that bar's close."""

    def signal_features(self, bars: pd.DataFrame, signal_idx: pd.Index) -> pd.DataFrame:
        """Optional trigger-strength features (breakout distance, band penetration, ...)."""
```

- Implementations: `DonchianBreakout(n=55)`, `BollingerRsiFade(bb_n=20, bb_k=2, rsi_n=14, rsi_lo=30, rsi_hi=70)`, `EmaCrossover(fast=20, slow=50, held_out=True)`.
- `signal_features` lives on the strategy because "breakout distance in ATR" only makes sense for Donchian; the feature builder calls it and namespaces the output under `signal__`.
- Strategies operate on one symbol's bars at a time; the event module handles multi-symbol iteration, warm-up masking and the `is_filled` exclusion.
- **Adding a strategy** = one file in `strategies/`, `@STRATEGIES.register("name")`, a YAML config, and a unit test on a hand-built series. Nothing else changes.

### 5.5 `events`

- `events/build.py`: for each `(strategy, symbol)`, call `raw_signal`, convert it to events, attach `t0`, `entry_price`, `atr_at_signal`, and drop signals in the warm-up period, on filled bars, or whose next bar is missing.
- **Firing policy** (configurable per strategy, `fire_on: edge | level`): `edge` emits an event only when the signal turns on (or flips side); `level` emits on every bar where the condition holds. Default `edge`, because the Donchian condition can hold for many consecutive bars and `level` would flood the dataset with near-duplicate, heavily overlapping events. This is a recorded decision, not a tuning knob.
- `events/summary.py`: signal counts per strategy × symbol × year, long/short split, compared against the brief's sample-size targets.

### 5.6 `labeling`

- `labeling/costs.py`: `CostModel(fee_bps=5, slippage_bps=2, multiplier=1.0)` with `round_trip()`. The `multiplier` gives the 2× cost check with no code change.
- `labeling/barriers.py`: a `Labeler` protocol: `label(events, bars, cfg) -> labels`. Two backends:
  - `FynanceLabeler` (library cross-check): a thin adapter that builds fynance's inputs (close series, event indices, `vol` = ATR / price, `pt = sl = 1.5`, `max_holding = 48`), flips the outcome sign for short events, maps the output back to the labels contract, then applies costs. The brief named mlfinpy, but its last release (Oct 2024) pins `numpy<1.27` and `numba<0.61`, which cannot coexist with current vectorbt, shap or pandas 3 on any Python version; fynance is one of the alternatives the brief lists, is actively maintained, and ships tested `triple_barrier`, `meta_labels`, `label_concurrency` and `uniqueness_weights` functions.
  - `ReferenceLabeler` (authoritative, configured default; see open decision 3): a short in-house implementation that walks bar highs/lows from the entry open, with an explicit, configurable tie rule for bars that touch both barriers (default: stop first, the conservative assumption). Used to cross-check fynance and to report the mismatch rate the brief asks for.
- `labeling/weights.py`: concurrency count per bar and average uniqueness per event (via the chosen library, cross-checked against a direct computation), optional return attribution, and normalization. Uniqueness is computed within the training scope (per strategy by default; across strategies for E3's pooled model), which is why the scope is a parameter.
- `labeling/report.py`: raw event count, effective sample size (sum of uniqueness), class balance and exit-reason mix per strategy.

### 5.7 `features`

```python
class FeatureGroup(ABC):
    """A named set of features computed causally from bars (and, for some groups, resolved trades)."""

    name: ClassVar[str]
    requires_labels: ClassVar[bool] = False  # True only for strategy-state

    @abstractmethod
    def compute(self, ctx: FeatureContext) -> pd.DataFrame:
        """Return one row per event, indexed by event_id, using only data at or before signal_time."""
```

- `FeatureContext` carries the symbol's bars, the event table, optional context bars (BTC for cross-asset), and, for groups that set `requires_labels`, a **pre-filtered view** of labels: for each event, only trades of the same strategy with `t1 < signal_time`. The builder constructs that view, so a group cannot accidentally see open trades.
- Groups (in `features/groups/market.py` and `features/groups/event.py`): `price_return` (7), `volatility` (6), `trend_noise` (5), `classic` (6), `volume_flow` (5), `signal` (4-5: trigger strength from `Strategy.signal_features` plus bars since the previous signal), `strategy_state` (4), `calendar` (4), `side` (1) and `cross_asset` (3): 44 features per strategy. `fracdiff` is not implemented yet (optional in the brief). All features are scale-free (ATR units, z-scores, ratios) so instruments can be pooled; a test rescales prices by 100 and volumes by 7 and requires identical features.
- `ResolvedTrades` is the only path from labels to features. It orders past trades by exit time with ties broken by `event_id`: an unstable sort let later trades reorder trades exiting on the same bar, which the end-to-end causality test caught as a future-dependent `win_rate_20`.
- `features/build.py`: computes bar-level series once per symbol, samples them at each event's `signal_time`, runs event-level groups, namespaces columns, and writes the features table. Optional `shift_bars` argument implements the feature-time-shift control without a separate code path.
- `features/selection.py`: correlation clustering to drop near-duplicates, permutation importance within purged folds, and a cross-fold stability score; SHAP stability lives in `evaluation/explain.py`. Selection runs inside the training folds when used, never on the full dev set.
- Scalers and imputers are **not** in this module; they belong to the model pipeline (§5.9) so they are fit per fold.

### 5.8 `validation`

```python
class EventSplitter(Protocol):
    """Yield (train_idx, test_idx) pairs over events using each event's label interval."""

    def split(self, t0: pd.Series, t1: pd.Series) -> Iterator[tuple[np.ndarray, np.ndarray]]: ...
```

- `validation/purge.py`: in-house `purge(train_idx, test_idx, t0, t1)` and `embargo(...)` working on calendar time across all symbols (never per instrument). Small enough to own, and it is the reference that library splitters are tested against.
- `validation/splitters.py`: registered splitters `purged_kfold` and `cpcv` wrap purgedcv (which takes per-row prediction and evaluation times and purges on calendar time); `walk_forward` is in-house because the brief defines it by calendar retrain dates (train on events with `t1 < T − embargo`, test on events signaled in `[T, next T)`). On synthetic overlapping labels no splitter leaks, and purgedcv's training sets equal the reference purge's except for rows starting exactly at `test_end + embargo`, which purgedcv also drops (inclusive boundary; conservative).
- `validation/schedule.py`: generates retrain dates and the calibration slice (the most recent purged block of each training window).
- Every splitter is tested on a synthetic event set with known overlaps (§7) before it is trusted.

### 5.9 `models`

```python
@dataclass(frozen=True)
class ModelSpec:
    """Registry entry describing how to build, tune and fit one model family."""

    name: str
    build: Callable[[dict[str, Any], ComputeConfig], ClassifierMixin]  # sklearn-compatible
    search_space: Callable[[optuna.Trial], dict[str, Any]]
    default_params: dict[str, Any]
    needs_scaling: bool
    supports_early_stopping: bool
    uses_device: bool  # True only for models that can run on MPS (currently the MLP)
```

- `models/device.py`: `resolve_device(cfg) -> str` turns `auto` into `mps` when `torch.backends.mps.is_available()` and into `cpu` otherwise, so CI and non-Apple machines fall back cleanly. An explicit `mps` request on a machine without MPS fails loudly instead of silently falling back.
- `isolation.py` (package level): `require_absent(component, modules)` raises a clear error when a conflicting library is already loaded. The LightGBM spec calls it before fitting, so a torch-in-process mistake produces an explanation instead of a segfault. The experiment runner dispatches each variant's tuning and walk-forward to a worker process started with `spawn` (never `fork`, for the macOS Metal reason in §7), so the parent process never imports a model library.
- `models/pipeline.py`: wraps any estimator in a scikit-learn `Pipeline` with an imputer and (if `needs_scaling`) a scaler, so preprocessing is always fit inside the fold. Passes `sample_weight` through to the final estimator and handles early stopping on a purged validation slice for models that support it.
- `models/zoo/`: `constant` (base rate), `logreg_l1`, `logreg_l2`, `random_forest` (with `max_samples` tied to average uniqueness), `lightgbm`, and `mlp` (see below). XGBoost and CatBoost are added later as one file each. Tree and linear models run on the CPU with `n_jobs` from `ComputeConfig`; none of them has a GPU backend on macOS.

#### The MLP (tier 3 neural reference)

- **Architecture**: a small feed-forward network in PyTorch: 1–3 hidden layers, ReLU (or GELU), dropout after each hidden layer, a single logit output. Deliberately small, since the brief treats it as a reference point and a deep model that wins on one fold is evidence of overfitting.
- **Wrapper**: `TorchMLPClassifier` implements the sklearn estimator API (`fit(X, y, sample_weight)`, `predict_proba`, `get_params`/`set_params`), so it plugs into the same pipeline, tuning, calibration and SHAP code as every other model. A custom wrapper is used instead of `MLPClassifier` because uniqueness weights must enter the loss.
- **Weighted loss**: `BCEWithLogitsLoss(reduction="none")`, multiplied by the per-row sample weight and divided by the sum of weights in the batch, so the loss scale does not depend on how weights are normalized.
- **Tuning knobs** (from the brief): hidden width, number of layers, dropout, weight decay (AdamW), plus learning rate and batch size. Search spaces live in `configs/models/mlp.yaml`.
- **Early stopping**: on weighted log loss over the purged validation slice supplied by the trainer, with patience and restore-best-weights.
- **Device**: runs on `resolve_device(compute)`; defaults to MPS on the M5. Inputs are cast to `float32` at the wrapper boundary because MPS does not support `float64`. Predictions are moved back to CPU NumPy arrays before leaving the wrapper.
- **Determinism**: seeds Python, NumPy and torch per fit, and enables deterministic algorithms where supported. Some MPS kernels are not bit-for-bit reproducible, so the device is recorded with every run and the seed-stability analysis compares like with like. A CPU path stays available for strict reproducibility checks.
- **Benchmark result (phase 5)**: on dev-sized synthetic data (6k rows, 44 features) neither device dominates: hidden 64 / batch 256 ran at 26 ms/epoch on MPS vs 58 on CPU, hidden 128 / batch 64 at 65 ms/epoch on MPS vs 25 on CPU; whole fits take 0.5-2 s either way. `device: auto` (MPS) stays the default because the default batch size favors it; `device: cpu` is available for strict reproducibility.
- **Adding a model** = one file defining a `ModelSpec`, registering it, and a `configs/models/<name>.yaml` with defaults and search-space bounds. The shared contract test (§7) checks it automatically.

### 5.10 `calibration` and `decision`

- `calibration/`: `Calibrator` protocol (`fit(proba, y, sample_weight)`, `transform(proba)`), with `none`, `platt` and `isotonic`. Always fit on the calibration slice, never on the training rows the model saw.
- `decision/`: `DecisionRule` protocol mapping calibrated probabilities to `(take, size)`. Implementations: `fixed_threshold(p)`, `top_quantile(coverage)` (threshold estimated on the training/calibration window, not on the test block), `linear_size(p_min, p_max)`. E4 is a cross product of these registries and needs no new code.

### 5.11 `tuning`

- `tuning/objective.py`: builds an Optuna objective from `(ModelSpec, splitter, metric)`. Metrics: weighted log loss (default) and precision at fixed coverage (E5).
- `tuning/search.py`: nested search: inner purged K-fold on the training window only, with pruning, trial budget from config (25 / 100 / 300 for E5), seeded samplers. CPU-bound models run `parallel_trials` trials concurrently (each with `n_jobs` split so the total matches the core count); MPS-bound trials run one at a time, since concurrent processes would contend for the single GPU.
- `tuning/trial_log.py`: **every trial** is persisted (params, inner-CV score, timestamp, run id) to the Optuna storage and mirrored to MLflow, because deflated Sharpe needs the true number of trials.

### 5.12 `training`

- `training/walk_forward.py`: the routine from the brief. For each retrain date: select resolved training events, fit the tuned pipeline with weights, fit the calibrator on the calibration slice, predict the next block, apply the decision rule. Concatenates out-of-sample blocks into the predictions table and saves the fitted models per fold. Retrain dates are independent once hyperparameters are fixed, so they run `parallel_folds` at a time on CPU (sequentially for MPS models).
- Training scope is a config field (`per_strategy` or `pooled` with a strategy-ID feature), which is all E3 needs.
- Long/short separate models (a parked ablation) fit the same interface via a `split_by: side` option later.

### 5.13 `backtest`

- `backtest/ledger.py`: turns `(events, labels, decisions)` into a trade ledger with one sizing rule shared by all filters, and builds equity curves by exit time (per strategy, per symbol, and portfolio). Trading metrics are computed from this.
- `backtest/vectorbt_adapter.py`: replays a random sample of labeled trades through vectorbt (`Portfolio.from_signals` with high/low stops) as an independent cross-check, and reports the outcome mismatch rate the brief requires. vectorbt 1.2 never checks stops on the bar an order fills in and by default measures stops from that bar's close, so the adapter places the order on the signal bar at the event's entry price with `stop_entry_price=FillPrice`; with those conventions aligned it reproduces the reference labels exactly (0 of 1,000 trades differ per dev strategy).
- `backtest/baseline.py`: the unfiltered strategy report (trade count, win rate, expectancy, Sharpe, drawdown after costs) that the brief requires before any modeling.

### 5.14 `evaluation`

- `evaluation/metrics.py`: model metrics (AUC, PR-AUC, log loss, Brier, ECE, precision at coverage), trade metrics (win rate, avg win/loss in R, expectancy, profit factor, coverage) and strategy metrics (net P&L, Sharpe, Sortino, max drawdown, Calmar, turnover). Weighted variants where it matters.
- `evaluation/controls.py`: registered controls, each producing a predictions table comparable to the ML filter: `unfiltered`, `random_filter` (many seeds at equal coverage → distribution and percentile of the real filter), `rule_filter` (configurable rule, default ADX > 20), `label_permutation` (shuffle labels within each training fold and retrain), `feature_shift` (features shifted one bar).
- `evaluation/stats.py`: stationary block bootstrap CIs for Sharpe and expectancy differences (via `arch`), deflated Sharpe ratio (fed by the trial log), PBO via CSCV over CPCV paths (pypbo if maintained, otherwise a short in-house implementation tested against a known example).
- `evaluation/explain.py`: SHAP values and partial dependence per strategy and fold, plus cross-fold stability of importances.
- `evaluation/criteria.py`: evaluates the pre-registered success criteria from a config block, so the final verdict is computed, not eyeballed.
- `evaluation/report.py`: writes the "side by side" tables (unfiltered, random, rule, ML) and equity-curve figures to `reports/`.

### 5.15 `tracking`

- `tracking/context.py`: a `RunContext` capturing git commit, dirty flag (refuse to start a tracked run on a dirty tree unless `--allow-dirty`), data version manifest, config hash, seeds, package versions, resolved compute device and hardware (chip, core count), and whether guarded data was accessed.
- `tracking/mlflow_backend.py`: thin wrapper (`start_run`, `log_params`, `log_metrics`, `log_artifact`) behind a `Tracker` protocol, with a no-op tracker for tests. Local file store under `mlruns/` by default.

### 5.16 `experiments` and `cli`

- `experiments/runner.py`: takes an `ExperimentConfig`, expands it into a grid of **variants** (e.g. E1's model list, E2's cumulative feature groups, E4's calibrator × decision rule product), and for each variant runs: load dataset → tune → walk-forward → calibrate/decide → ledger → metrics → controls → log. Variants share cached upstream artifacts.
- `configs/experiments/e1..e5.yaml` and `final.yaml` are written in this phase so the experiments are fully specified before they are run; `final.yaml` is what `preregistration.md` will later reference.
- `cli.py` (Typer): `download`, `clean`, `validate-data`, `events`, `label`, `features`, `dataset`, `baseline`, `run <experiment.yaml>`, `report <run_id>`, `smoke`.
- `Makefile`: `make data`, `make dataset`, `make baseline`, `make e1` … `make e5`, `make final`, `make test`, `make lint`, `make smoke`, `make all`.

### 5.17 `synthetic`

Generates multi-symbol hourly bars (e.g. regime-switching GBM with correlated shocks), so the pipeline can be tested without downloading data. Two modes:

- **Null world**: no relationship between features and outcomes; the full pipeline must find AUC ≈ 0.5 and no lift. This is the negative control for the code itself.
- **Planted world**: breakouts follow through only in a known regime (e.g. when a volatility ratio is high); the pipeline must recover lift and rank that feature highly. This is a positive control that proves the machinery can find a real signal before it is pointed at real data.

## 6. Extension points summary

| To add | Write | Register in | Config | Automatic tests |
| --- | --- | --- | --- | --- |
| Strategy | `Strategy` subclass | `STRATEGIES` | `configs/strategies/<name>.yaml` | causality, determinism, event-contract |
| Feature group | `FeatureGroup` subclass | `FEATURE_GROUPS` | entry in `features.yaml` | causality (future-perturbation), scale-free check, namespacing |
| Model | `ModelSpec` | `MODELS` | `configs/models/<name>.yaml` | sklearn contract, sample-weight respect, determinism under seed, search space samples |
| Splitter | `EventSplitter` | `SPLITTERS` | experiment config | no train/test overlap after purge, embargo respected |
| Calibrator / decision rule | protocol impl | `CALIBRATORS` / `DECISION_RULES` | experiment config | monotonicity, output ranges |
| Control | control function | `CONTROLS` | experiment config | runs on synthetic data |
| Instrument / asset class | data source adapter | — | `base.yaml` symbols + source | data-quality report |

The "automatic tests" column is implemented as parametrized pytest suites that iterate over each registry, so a new component is tested the moment it is registered.

## 7. Testing strategy

- **Strategy rules**: hand-built series (CSV fixtures in `tests/fixtures/`) where the expected signal bars are worked out by hand, for each strategy and both sides.
- **Generic causality test** for every indicator, feature group and strategy: compute outputs, then randomly perturb all bars strictly after a chosen time `t` and recompute; outputs at or before `t` must be identical. This single test catches most look-ahead bugs.
- **Fill timing**: entry price equals the next bar's open, never the signal bar's close.
- **Labels**: two or three trades worked out by hand (TP hit, SL hit, vertical exit with positive and negative net return, cost flipping a tiny gross win to a loss); fynance and reference labelers agree on those and on a synthetic sample above a tolerance.
- **Strategy-state leakage**: an event whose predecessor trade is still open at signal time must not see that trade's outcome.
- **Splitters**: synthetic events with known `[t0, t1]` intervals; assert no training interval overlaps any test interval, embargo gaps hold, walk-forward never trains on events with `t1 ≥ retrain_date − embargo`, CPCV produces the expected number of paths.
- **In-fold preprocessing**: a pipeline fit on fold A must not change when fold B's data changes.
- **Device handling**: `auto` resolves to MPS when available and CPU otherwise; the MLP accepts `float64` input and returns CPU arrays; MPS-only tests are skipped (not failed) on CI runners without MPS.
- **Import hygiene**: importing every `trade_filter_ml` module in a fresh interpreter loads neither `torch`, `lightgbm` nor `fynance`; heavy libraries are imported only inside the functions that use them. Tests of torch-dependent code are marked `@pytest.mark.isolated`, which runs the test in a fresh Python interpreter (a small hook in `tests/conftest.py`). Not `fork`: pytest-forked does not work with pytest 9, and on macOS a forked child of a process that has loaded system frameworks aborts as soon as it touches Metal (`torch.backends.mps.is_available()`). An autouse fixture fails any test that leaves torch loaded in the main pytest process.
- **Holdout guard**: loading holdout or held-out-strategy data without the final-run conditions raises.
- **End-to-end smoke** (`make smoke`, also in CI): null world → no lift; planted world → lift, permutation control fails, feature-shift control degrades.
- Tooling: pytest with `hypothesis` for property tests where natural, `ruff` (lint + format), `mypy` or `pyright` on `src/`, GitHub Actions running lint, type check and tests on every push.

## 8. Build order and gates

Each phase ends with a gate that must pass before the next starts. Phases map onto the brief's milestones 1–3; nothing here touches real holdout data or runs E1–E5.

| Phase | Build | Gate |
| --- | --- | --- |
| 0. Scaffolding | dependencies, `config`, `registry`, `timeutils`, CLI skeleton, Makefile, ruff/mypy/pytest, CI, `.gitignore` for `data/`, `mlruns/`, `reports/` | CI green on an empty test suite; all core libraries import on the chosen Python version; `torch.backends.mps.is_available()` is true locally |
| 1. Data | `data` (download, clean, validate, access guard), `synthetic` | Data-quality report for all five symbols over the dev period; guard tests pass |
| 2. Strategies and events | `indicators`, `strategies`, `events`, `artifacts` | Hand-checked strategy tests pass; causality tests pass for every indicator, strategy and the event builder; dev signal counts per strategy compared against the brief's targets (the unfiltered baseline moved to phase 3, because it needs the barrier exits) |
| 3. Labels and weights | `labeling` (both backends, costs, weights, report), `backtest/ledger`, `backtest/vectorbt_adapter`, `backtest/baseline` | Hand-worked labels match; unfiltered dev baseline (trade count, win rate, expectancy, Sharpe, drawdown after costs) for the two dev strategies; fynance vs reference mismatch rate reported; effective sample size and class balance per strategy reported |
| 4. Features and dataset | `features` (all core groups, builder, selection), `dataset` | Causality test passes for every group; strategy-state leakage test passes; dataset contract validated |
| 5. Modeling machinery | `validation`, `models`, `calibration`, `decision`, `tuning`, `training` | Splitter overlap tests pass; model contract suite passes for the whole zoo; walk-forward produces a valid predictions table on synthetic data |
| 6. Evaluation and runner | `evaluation`, `tracking`, `experiments`, E1–E5 and final configs | `make smoke` passes both synthetic worlds; a tracked dry run logs commit, data version and every trial |

**Definition of experiment-ready**: phases 0–6 complete, CI green, `make dataset` builds the real dev dataset for the two dev strategies, and `make e1` would run end to end, but has not been run.

## 9. Dependencies (initial)

| Purpose | Packages |
| --- | --- |
| Core | `pandas`, `numpy`, `pyarrow`, `pydantic`, `pyyaml`, `typer`, `pandera` |
| Ingestion | `httpx` (or `requests`), optionally `polars` |
| Indicators | `TA-Lib` |
| Labeling / weights | `fynance` (replaces mlfinpy, see §5.6) |
| Validation / stats | `purgedcv`, `arch`, optionally `pypbo` |
| Models | `scikit-learn`, `lightgbm`, `torch` (standard macOS arm64 wheel, which includes MPS); later `xgboost`, `catboost` |
| Tuning / explain / tracking | `optuna`, `shap`, `mlflow` |
| Backtest | `vectorbt` |
| Dev | `pytest`, `hypothesis`, `ruff`, `mypy`, `pre-commit` |

Check each package's last release and Python support before pinning (the brief flags purgedcv as alpha and open-source vectorbt as in maintenance mode).

## 10. Open decisions

1. **Python version (resolved).** Python 3.13 stays: the full stack (pandas 3.1, numpy 2.5, numba 0.68, torch 2.15 with MPS, vectorbt 1.2, shap 0.54, fynance, purgedcv, mlflow) installs and imports on 3.13. The only incompatible package was mlfinpy, replaced by fynance (§5.6). The uv lockfile is restricted to macOS arm64 and Linux x86_64, because universal resolution across all platforms and future Pythons did not terminate. LightGBM on macOS needs the OpenMP runtime: `brew install libomp`.
2. **Event firing policy.** `edge` is the proposed default (§5.5). Confirm before phase 2, since it changes event counts and overlap materially.
3. **Authoritative label backend (resolved: `reference`).** On dev data the close-based fynance labels disagree with the path-aware reference labels on 13.5% (Donchian) and 13.9% (Bollinger+RSI) of trades, while vectorbt's independent high/low replay matches the reference exactly. Stop and target orders fill intrabar, so the reference backend describes the trades that would actually have happened. Decision: `reference` is the configured backend; fynance stays as the library cross-check reported in `reports/labels/dev.md`. Tie rule stays stop-first (conservative).
4. **Brief in git.** `design/project-brief.md` is currently gitignored; this plan references it. Decide whether the brief should be committed so the repository is self-explanatory to readers.

## 11. Implementation status (Nov 9, 2026)

All six phases are built and the repository meets the definition of experiment-ready: CI is green, `make dataset` builds the dev datasets, `trade-filter-ml run <config> --dry-run` builds every job of E1–E5 on real data, and `make smoke` passes. No experiment has been run on real data.

Phase 6 implementation notes, where they refine §5:

- **Runner** (`experiments/runner.py`): each (scope, variant) job runs in a fresh process (`spawn`, `max_tasks_per_child=1`), so torch and LightGBM never share one. `compute.parallel_jobs` sets how many run at once.
- **Tuning window**: by default tuning sees only events resolved before the first walk-forward test block (`tuning_window: before_first_test`), so tuned settings never see the outer test periods.
- **Cost robustness**: the 2x-cost check re-prices the same decisions (R falls by the extra round-trip cost divided by each trade's initial `risk`, now carried in labels and datasets) rather than retraining on 2x-cost labels.
- **Deflated Sharpe**: `n_trials` is every tuning trial in the experiment; the variance of trial Sharpe ratios uses the variants' out-of-sample Sharpe ratios, since tuning trials are scored on log loss, not Sharpe.
- **PBO**: CSCV across an experiment's variants per scope (columns = variants, rows = days).
- **CPCV paths**: each fold's model takes test events whose probability exceeds the fold's training base rate; the reported share is the fraction of paths whose expectancy beats unfiltered.
- **Dataset cache**: cached datasets are re-validated against the current schema and rebuilt on mismatch (a stale cache without `risk` was caught this way); artifact sidecars record the producing commit.
- **Smoke result**: in the planted world the filter lifts expectancy from +0.17 to +0.34–0.37 R (95% interval excludes zero), beats every random filter, and SHAP ranks the planted volatility features first; label permutation drops AUC to 0.48. In the null world AUC is 0.49–0.50 and the lift interval spans zero. The one-bar feature shift barely moves AUC on synthetic data because its regimes persist for about 200 bars; on real data it may behave differently.
