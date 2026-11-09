"""Tier 3 neural reference: a small PyTorch MLP behind the scikit-learn estimator API.

The wrapper exists because uniqueness weights must enter the loss: the loss is
``BCEWithLogitsLoss(reduction="none")`` times each row's weight, divided by the batch's weight sum,
so its scale does not depend on how weights are normalized. Training runs on the configured device
(MPS on Apple Silicon when available), with inputs cast to float32 because MPS has no float64.
Early stopping restores the weights with the best weighted validation log loss. torch is imported
only inside methods; this model must never share a process with LightGBM.
"""

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from trade_filter_ml.config import ComputeConfig
from trade_filter_ml.models.spec import ModelSpec, register


class TorchMLPClassifier(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """Feed-forward binary classifier with weighted loss, dropout, AdamW and early stopping."""

    def __init__(
        self,
        hidden: int = 64,
        layers: int = 2,
        dropout: float = 0.2,
        weight_decay: float = 1e-3,
        lr: float = 1e-3,
        batch_size: int = 256,
        max_epochs: int = 200,
        device: str = "cpu",
        seed: int = 0,
    ) -> None:
        """Store hyperparameters (scikit-learn convention: no logic in ``__init__``)."""
        self.hidden = hidden
        self.layers = layers
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.lr = lr
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.device = device
        self.seed = seed

    def _network(self, n_features: int) -> Any:
        """Build the network: ``layers`` × (Linear, ReLU, Dropout), then one logit."""
        from torch import nn

        modules: list[Any] = []
        width = n_features
        for _ in range(self.layers):
            modules += [nn.Linear(width, self.hidden), nn.ReLU(), nn.Dropout(self.dropout)]
            width = self.hidden
        modules.append(nn.Linear(width, 1))
        return nn.Sequential(*modules)

    @staticmethod
    def _tensor(values: Any, device: str) -> Any:
        """Return a float32 tensor on ``device``."""
        import torch

        return torch.as_tensor(np.asarray(values, dtype=np.float32), device=device)

    def _weighted_loss(self, net: Any, X: Any, y: Any, w: Any) -> float:
        """Return the weighted mean log loss of ``net`` on a dataset, in eval mode."""
        import torch

        net.eval()
        with torch.no_grad():
            logits = net(X).squeeze(1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
            return float((loss * w).sum() / w.sum())

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: Any = None,
        eval_set: list[tuple[Any, Any]] | None = None,
        eval_sample_weight: list[Any] | None = None,
        early_stopping_rounds: int | None = None,
    ) -> "TorchMLPClassifier":
        """Train with minibatch AdamW; stop early on weighted validation log loss if given."""
        import torch

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        device = self.device
        X_t = self._tensor(X, device)
        y_t = self._tensor(y, device)
        n = len(y_t)
        w = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        w_t = self._tensor(w, device)
        net = self._network(X_t.shape[1]).to(device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        valid = None
        if eval_set:
            X_v, y_v = eval_set[0]
            w_v = np.ones(len(y_v)) if not eval_sample_weight else eval_sample_weight[0]
            valid = (
                self._tensor(X_v, device),
                self._tensor(y_v, device),
                self._tensor(w_v, device),
            )
        best_loss, best_state, stale = np.inf, None, 0
        self.n_epochs_ = 0
        for _ in range(self.max_epochs):
            net.train()
            for batch in np.array_split(rng.permutation(n), max(1, n // self.batch_size)):
                idx = torch.as_tensor(batch, device=device)
                logits = net(X_t[idx]).squeeze(1)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, y_t[idx], reduction="none"
                )
                loss = (loss * w_t[idx]).sum() / w_t[idx].sum()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            self.n_epochs_ += 1
            if valid is not None and early_stopping_rounds:
                current = self._weighted_loss(net, *valid)
                if current < best_loss - 1e-6:
                    best_loss, stale = current, 0
                    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                else:
                    stale += 1
                    if stale >= early_stopping_rounds:
                        break
        if best_state is not None:
            net.load_state_dict(best_state)
        self.net_ = net.cpu()
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X_t.shape[1]
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Return ``[P(0), P(1)]`` per row as CPU NumPy arrays."""
        import torch

        self.net_.eval()
        with torch.no_grad():
            logits = self.net_(self._tensor(X, "cpu")).squeeze(1)
            p1 = torch.sigmoid(logits).numpy().astype(float)
        return np.column_stack([1.0 - p1, p1])


def _build(params: dict[str, Any], compute: ComputeConfig) -> ClassifierMixin:
    """Build the MLP on the resolved device."""
    from trade_filter_ml.models.device import resolve_device

    return TorchMLPClassifier(device=resolve_device(compute), **params)


def _early_stopping(X_val: Any, y_val: Any, w_val: Any, rounds: int) -> dict[str, Any]:
    """Return MLP fit kwargs for early stopping on the validation slice."""
    return {
        "eval_set": [(X_val, y_val)],
        "eval_sample_weight": [w_val],
        "early_stopping_rounds": max(1, rounds // 5),  # epochs, not boosting rounds
    }


MLP = register(
    ModelSpec(
        "mlp",
        _build,
        needs_scaling=True,
        early_stopping=_early_stopping,
        uses_device=True,
        libraries=("torch",),
    )
)
