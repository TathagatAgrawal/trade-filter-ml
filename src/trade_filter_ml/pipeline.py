"""Data-preparation pipeline shared by the CLI stages and the experiment runner.

``build_strategy_dataset`` runs events -> labels -> features -> dataset for one strategy on any bars
(real or synthetic). ``load_or_build_dataset`` adds artifact caching and the guards for real data:
holdout bars and held-out strategies are only reachable in a final run.
"""

import logging
from dataclasses import dataclass
from typing import Literal

import pandas as pd
import pandera.errors

from trade_filter_ml.artifacts import read_artifact, write_artifact
from trade_filter_ml.config import (
    BaseConfig,
    CostConfig,
    FeatureConfig,
    LabelingConfig,
    StrategyConfig,
)
from trade_filter_ml.data.access import (
    DataPeriod,
    check_strategy_access,
    data_version,
    load_bars,
)
from trade_filter_ml.dataset.build import DATASET_SCHEMA, build_dataset
from trade_filter_ml.events.build import build_events
from trade_filter_ml.features.build import build_features
from trade_filter_ml.labeling.labels import label_events
from trade_filter_ml.stages import (
    dataset_path,
    dataset_payload,
    events_path,
    events_payload,
    labels_path,
    labels_payload,
)
from trade_filter_ml.strategies import build_strategy

log = logging.getLogger(__name__)

Scope = Literal["dev", "full"]


@dataclass(frozen=True)
class StrategyData:
    """Every table produced for one strategy."""

    events: pd.DataFrame
    labels: pd.DataFrame
    dataset: pd.DataFrame


def build_strategy_dataset(
    bars: pd.DataFrame,
    strategy: StrategyConfig,
    *,
    labeling: LabelingConfig,
    features: FeatureConfig,
    costs: CostConfig,
    bar: pd.Timedelta,
    start: pd.Timestamp,
    end: pd.Timestamp,
    holdout_start: pd.Timestamp | None = None,
) -> StrategyData:
    """Build events, labels and the model-ready dataset of one strategy on ``bars``.

    Rows signaled at or after ``holdout_start`` are marked ``period="holdout"``.
    """
    events = build_events(
        bars, strategy, atr_window=labeling.atr_window, bar=bar, start=start, end=end
    )
    labels = label_events(events, bars, labeling, costs, bar)
    table = build_features(
        events, bars, labels, {strategy.name: build_strategy(strategy)}, features, bar
    )
    dataset = build_dataset(events, labels, table, "dev")
    if holdout_start is not None:
        dataset.loc[dataset["signal_time"] >= holdout_start, "period"] = "holdout"
    return StrategyData(events, labels, dataset)


def load_or_build_dataset(
    base: BaseConfig,
    strategy: StrategyConfig,
    labeling: LabelingConfig,
    features: FeatureConfig,
    *,
    scope: Scope = "dev",
    final_run: bool = False,
    bars: pd.DataFrame | None = None,
    rebuild: bool = False,
) -> pd.DataFrame:
    """Return the real-data dataset of one strategy, from cache when its inputs are unchanged.

    ``scope="dev"`` covers the dev period; ``scope="full"`` covers dev and holdout and requires a
    final run (the access guards raise otherwise). ``rebuild`` ignores the cache, which is keyed
    by configs and data version but not code.
    """
    check_strategy_access(strategy, final_run)
    period: DataPeriod = "holdout" if scope == "full" else "dev"
    version = data_version(base)
    ev_payload = events_payload(base, strategy, labeling, version)
    if scope == "full":
        ev_payload |= {"scope": "full", "end": base.holdout_period.end}
    lab_payload = labels_payload(ev_payload, labeling, base.costs)
    payload = dataset_payload(lab_payload, features)
    path = dataset_path(base, strategy.name, payload)
    if path.exists() and not rebuild:
        cached = read_artifact(path)
        try:
            return DATASET_SCHEMA.validate(cached)
        except pandera.errors.SchemaError:
            log.warning("cached %s does not match the current schema; rebuilding", path.name)
    bars = bars if bars is not None else load_bars(base, period, final_run=final_run)
    end = base.holdout_period.end if scope == "full" else base.dev_period.end
    data = build_strategy_dataset(
        bars,
        strategy,
        labeling=labeling,
        features=features,
        costs=base.costs,
        bar=base.bar,
        start=base.dev_period.start,
        end=end,
        holdout_start=base.holdout_period.start if scope == "full" else None,
    )
    write_artifact(data.events, events_path(base, strategy.name, ev_payload), ev_payload)
    write_artifact(data.labels, labels_path(base, strategy.name, lab_payload), lab_payload)
    write_artifact(data.dataset, path, payload)
    return data.dataset
