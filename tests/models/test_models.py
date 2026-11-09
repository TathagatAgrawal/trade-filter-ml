"""Contract suite run for every registered model; new models are covered once registered."""

import numpy as np
import optuna
import pandas as pd
import pytest

from trade_filter_ml.config import ComputeConfig, load_model_configs
from trade_filter_ml.models import zoo  # noqa: F401
from trade_filter_ml.models.pipeline import fit_model, predict_proba
from trade_filter_ml.models.spec import MEAN_UNIQUENESS, MODELS, resolve_params, sample_params

CPU = ComputeConfig(device="cpu", n_jobs=2)
CONFIGS = load_model_configs()


def model_params() -> list:  # type: ignore[type-arg]
    """Return every registered model, isolated in a child process if it uses torch."""
    return [
        pytest.param(name, marks=pytest.mark.isolated)
        if "torch" in MODELS.get(name).libraries
        else name
        for name in MODELS.names()
    ]


def toy(n: int = 800, seed: int = 0) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return features (with missing values), labels driven by f0, and uniform weights."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=["f0", "f1", "f2", "f3"])
    y = pd.Series((X["f0"] + rng.normal(0, 1, n) > 0).astype(int))
    X.iloc[:20, 1] = np.nan
    return X, y, pd.Series(np.ones(n))


def fast_params(name: str) -> dict:  # type: ignore[type-arg]
    """Return the model's configured parameters, made quick for tests."""
    params = dict(CONFIGS[name].params)
    if name == "random_forest":
        params["n_estimators"] = 50
    if name == "lightgbm":
        params["n_estimators"] = 100
    if name == "mlp":
        params["max_epochs"] = 15
    return params


def test_every_model_has_a_config() -> None:
    """Each registered model ships a ``configs/models/<name>.yaml``."""
    assert set(MODELS.names()) == set(CONFIGS)


@pytest.mark.parametrize("name", model_params())
def test_fits_and_predicts_probabilities(name: str) -> None:
    """The model fits with missing values and returns one probability in [0, 1] per row."""
    X, y, w = toy()
    model = fit_model(MODELS.get(name), fast_params(name), CPU, X, y, w)
    proba = predict_proba(model, X)
    assert proba.shape == (len(X),)
    assert np.all((proba >= 0) & (proba <= 1))


@pytest.mark.parametrize("name", model_params())
def test_is_deterministic(name: str) -> None:
    """Two fits with the same configuration give identical predictions."""
    X, y, w = toy()
    a, b = (
        predict_proba(fit_model(MODELS.get(name), fast_params(name), CPU, X, y, w), X)
        for _ in range(2)
    )
    np.testing.assert_allclose(a, b)


@pytest.mark.parametrize("name", model_params())
def test_respects_sample_weights(name: str) -> None:
    """Up-weighting positive rows raises the average predicted probability."""
    X, y, w = toy()
    spec = MODELS.get(name)
    base = predict_proba(fit_model(spec, fast_params(name), CPU, X, y, w), X).mean()
    tilted = w.where(y == 0, 5.0)
    heavier = predict_proba(fit_model(spec, fast_params(name), CPU, X, y, tilted), X).mean()
    assert heavier > base + 0.02


@pytest.mark.parametrize("name", model_params())
def test_search_space_samples_fit(name: str) -> None:
    """A configuration sampled from the search space is valid and fits."""
    trial = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0)).ask()
    params = sample_params(trial, CONFIGS[name])
    for key, space in CONFIGS[name].search_space.items():
        if space["type"] in ("float", "int"):
            assert space["low"] <= params[key] <= space["high"]
    params.update(
        {k: v for k, v in fast_params(name).items() if k in ("n_estimators", "max_epochs")}
    )
    X, y, w = toy()
    fit_model(MODELS.get(name), params, CPU, X, y, w, uniqueness=pd.Series(np.full(len(X), 0.5)))


def test_preprocessing_is_learned_on_the_training_fold_only() -> None:
    """Imputer medians and scaler means come from the rows the pipeline was fitted on."""
    X, y, w = toy()
    train = X.iloc[:400]
    model = fit_model(
        MODELS.get("logreg_l2"), CONFIGS["logreg_l2"].params, CPU, train, y.iloc[:400], w.iloc[:400]
    )
    np.testing.assert_allclose(model.named_steps["impute"].statistics_, train.median().to_numpy())
    np.testing.assert_allclose(
        model.named_steps["scale"].mean_, train.fillna(train.median()).mean().to_numpy()
    )


def test_mean_uniqueness_placeholder_is_resolved() -> None:
    """``max_samples: mean_uniqueness`` becomes the training rows' mean uniqueness."""
    assert resolve_params({"max_samples": MEAN_UNIQUENESS, "x": 1}, 0.37) == {
        "max_samples": 0.37,
        "x": 1,
    }
    X, y, w = toy()
    model = fit_model(
        MODELS.get("random_forest"),
        fast_params("random_forest"),
        CPU,
        X,
        y,
        w,
        uniqueness=pd.Series(np.full(len(X), 0.3)),
    )
    assert model[-1].max_samples == pytest.approx(0.3)


def test_lightgbm_early_stops_on_the_validation_slice() -> None:
    """With a validation set, LightGBM stops before its iteration cap."""
    X, y, w = toy(2000)
    params = {**CONFIGS["lightgbm"].params, "learning_rate": 0.1}
    model = fit_model(
        MODELS.get("lightgbm"),
        params,
        CPU,
        X.iloc[:1500],
        y.iloc[:1500],
        w.iloc[:1500],
        valid=(X.iloc[1500:], y.iloc[1500:], w.iloc[1500:]),
        early_stopping_rounds=20,
    )
    assert 0 < model[-1].best_iteration_ < params["n_estimators"]


@pytest.mark.isolated
def test_lightgbm_refuses_to_run_next_to_torch() -> None:
    """With torch loaded, fitting LightGBM raises a clear error instead of segfaulting."""
    import torch  # noqa: F401

    from trade_filter_ml.isolation import ProcessConflictError

    X, y, w = toy()
    with pytest.raises(ProcessConflictError, match="lightgbm"):
        fit_model(MODELS.get("lightgbm"), fast_params("lightgbm"), CPU, X, y, w)


@pytest.mark.isolated
def test_mlp_device_resolution_and_float32_inputs() -> None:
    """``auto`` resolves to an available device and float64 inputs are accepted."""
    import torch

    from trade_filter_ml.models.device import resolve_device

    expected = "mps" if torch.backends.mps.is_available() else "cpu"
    assert resolve_device(ComputeConfig(device="auto")) == expected
    assert resolve_device(ComputeConfig(device="cpu")) == "cpu"
    X, y, w = toy()
    model = fit_model(
        MODELS.get("mlp"),
        fast_params("mlp"),
        ComputeConfig(device="auto"),
        X.astype("float64"),
        y,
        w,
    )
    assert predict_proba(model, X).dtype == np.float64
