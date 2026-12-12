"""Bounded VQC rescue router (Week 3, Task 2).

Same objective as the classical routers: predict ``y_router`` (1 = PyMatching
wrong AND correlated matching correct) from leakage-safe features, and return
one rescue score in [0, 1] per row. Whether a score is large enough to use
correlated matching is decided later by a validation-chosen threshold.

Predeclared design (fixed before any validation score was seen):

* Features (7 qubits, one per feature): the compact features of
  ``configs/features.yaml`` without the 26-slot activity vector --
  detection_event_count, event_density, active_rounds, maximum_round_activity,
  distance, rounds, basis. No data-driven feature selection.
* Preprocessing, fitted on TRAIN only: basis X/Z -> 0/1, StandardScaler,
  clip to [-3, 3], rescale to [-pi, pi].
* Circuit: AngleEmbedding (RY) + StronglyEntanglingLayers (2 layers); the
  readout is <Z> on qubit 0. Score = sigmoid(scale * <Z0> + bias), with scale
  and bias trainable.
* Loss: class-weighted binary cross-entropy (weight = train negatives /
  positives of the circuit-training rows, like ``class_weight='balanced'``).
* Optimizer: Adam, learning rate 0.05, mini-batches of 128 rows, at most 400
  steps AND at most 30 minutes of wall-clock training, seed 42.
* Circuit training uses a seeded random subset of the train rows (10,000);
  the scaler is fitted on all supplied train rows.

PennyLane is imported inside functions so ``import router`` does not need the
optional ``qml`` dependency group (``pip install -e '.[qml]'``).
No data loading happens here, so the test split is never touched.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from router.models.classical import validate_features, validate_target

SELECTED_FEATURES = (
    "detection_event_count",
    "event_density",
    "active_rounds",
    "maximum_round_activity",
    "distance",
    "rounds",
    "basis",
)
BASIS_CODE = {"X": 0.0, "Z": 1.0}

DEFAULT_SETTINGS = {
    "n_layers": 2,
    "steps": 400,
    "batch_size": 128,
    "learning_rate": 0.05,
    "train_rows": 10_000,
    "max_train_seconds": 30 * 60,
    "seed": 42,
}


def _import_pennylane():
    try:
        import pennylane as qml
        from pennylane import numpy as pnp
    except ImportError as exc:  # pragma: no cover
        raise ImportError("pennylane is required: pip install -e '.[qml]'") from exc
    return qml, pnp


class VQCRouter:
    """Small variational quantum classifier that scores rescue probability."""

    def __init__(self, features: Sequence[str] = SELECTED_FEATURES, **settings):
        unknown = set(settings) - set(DEFAULT_SETTINGS)
        if unknown:
            raise ValueError(f"unknown settings: {sorted(unknown)}")
        self.features = list(features)
        self.settings = {**DEFAULT_SETTINGS, **settings}
        self.n_qubits = len(self.features)
        self.scaler_ = None
        self.theta_ = None
        self.history_: list[float] = []
        self.train_seconds_ = None
        self.stopped_reason_ = None
        self._qnode = None

    # ---- preprocessing ---------------------------------------------------
    def _numeric(self, X: pd.DataFrame) -> np.ndarray:
        Xv = validate_features(X, self.features)  # rejects forbidden columns
        cols = []
        for name in self.features:
            col = Xv[name]
            if name == "basis":
                if not col.isin(list(BASIS_CODE)).all():
                    raise ValueError("basis must be 'X' or 'Z'")
                cols.append(col.map(BASIS_CODE).to_numpy(dtype=float))
            else:
                cols.append(col.to_numpy(dtype=float))
        M = np.column_stack(cols)
        if not np.isfinite(M).all():
            raise ValueError("features must be finite")
        return M

    def _angles(self, X: pd.DataFrame) -> np.ndarray:
        z = self.scaler_.transform(self._numeric(X))
        return np.clip(z, -3.0, 3.0) / 3.0 * np.pi

    # ---- circuit ----------------------------------------------------------
    def _n_weights(self) -> int:
        return self.settings["n_layers"] * self.n_qubits * 3

    def _get_qnode(self):
        if self._qnode is None:
            qml, _ = _import_pennylane()
            n = self.n_qubits
            dev = qml.device("default.qubit", wires=n)

            @qml.qnode(dev, interface="autograd", diff_method="backprop")
            def circuit(x, w):
                qml.AngleEmbedding(x, wires=range(n), rotation="Y")
                qml.StronglyEntanglingLayers(w, wires=range(n))
                return qml.expval(qml.PauliZ(0))

            self._qnode = circuit
        return self._qnode

    def _forward(self, angles, theta, pnp):
        k = self._n_weights()
        w = theta[:k].reshape(self.settings["n_layers"], self.n_qubits, 3)
        z = self._get_qnode()(angles, w)
        return 1.0 / (1.0 + pnp.exp(-(theta[k] * z + theta[k + 1])))

    # ---- fit / score ------------------------------------------------------
    def fit(self, X_train: pd.DataFrame, y_train, *, verbose: bool = True) -> "VQCRouter":
        """Fit on TRAIN only. Stops at the step cap or the wall-clock cap."""
        qml, pnp = _import_pennylane()
        s = self.settings
        y = validate_target(y_train, len(X_train), feature_index=X_train.index)
        t0 = time.time()

        self.scaler_ = StandardScaler().fit(self._numeric(X_train))
        rng = np.random.default_rng(s["seed"])
        n_use = min(int(s["train_rows"]), len(X_train))
        idx = np.sort(rng.choice(len(X_train), size=n_use, replace=False))
        A = self._angles(X_train.iloc[idx])
        yy = y[idx].astype(float)
        if len(np.unique(yy)) < 2:
            raise ValueError("circuit-training rows must contain both classes")
        pos_w = float((yy == 0).sum() / (yy == 1).sum())

        init = rng.normal(0.0, 0.1, size=self._n_weights())
        theta = pnp.array(np.concatenate([init, [2.0, 0.0]]), requires_grad=True)
        opt = qml.AdamOptimizer(s["learning_rate"])

        self.history_ = []
        self.stopped_reason_ = "step_cap_reached"
        for step in range(int(s["steps"])):
            if time.time() - t0 > s["max_train_seconds"]:
                self.stopped_reason_ = "time_budget_reached"
                break
            b = rng.choice(n_use, size=min(int(s["batch_size"]), n_use), replace=False)
            xb = pnp.array(A[b], requires_grad=False)
            yb = pnp.array(yy[b], requires_grad=False)

            def cost(th, xb=xb, yb=yb):
                p = pnp.clip(self._forward(xb, th, pnp), 1e-6, 1 - 1e-6)
                return -pnp.mean(pos_w * yb * pnp.log(p) + (1 - yb) * pnp.log(1 - p))

            theta, loss = opt.step_and_cost(cost, theta)
            self.history_.append(float(loss))
            if verbose and step % 10 == 0:
                print(f"step {step:4d}  loss {float(loss):.4f}  elapsed {time.time() - t0:7.1f}s")
        self.theta_ = np.asarray(theta, dtype=float)
        self.train_seconds_ = time.time() - t0
        return self

    def predict_proba(self, X: pd.DataFrame, chunk: int = 2_000) -> np.ndarray:
        """One rescue score in [0, 1] per row. Not calibrated."""
        if self.theta_ is None:
            raise ValueError("router is not fitted")
        _, pnp = _import_pennylane()
        A = self._angles(X)
        out = [
            np.asarray(self._forward(pnp.array(A[i:i + chunk], requires_grad=False), self.theta_, pnp))
            for i in range(0, len(A), chunk)
        ]
        scores = np.concatenate(out).astype(float)
        if not np.isfinite(scores).all() or scores.min() < 0.0 or scores.max() > 1.0:
            raise ValueError("scores must be finite and in [0, 1]")
        return scores

    # ---- save / load (parameter + preprocessing bundle) ------------------
    def save(self, directory, name: str = "vqc_router") -> list[str]:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / f"{name}_params.npz", theta=self.theta_)
        joblib.dump(self.scaler_, d / f"{name}_scaler.joblib")
        meta = {
            "features": self.features,
            "settings": self.settings,
            "train_seconds": self.train_seconds_,
            "stopped_reason": self.stopped_reason_,
            "steps_run": len(self.history_),
        }
        (d / f"{name}_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return [f"{name}_params.npz", f"{name}_scaler.joblib", f"{name}_config.json"]

    @classmethod
    def load(cls, directory, name: str = "vqc_router") -> "VQCRouter":
        d = Path(directory)
        meta = json.loads((d / f"{name}_config.json").read_text(encoding="utf-8"))
        obj = cls(meta["features"], **meta["settings"])
        obj.theta_ = np.load(d / f"{name}_params.npz")["theta"]
        obj.scaler_ = joblib.load(d / f"{name}_scaler.joblib")
        obj.train_seconds_ = meta.get("train_seconds")
        obj.stopped_reason_ = meta.get("stopped_reason")
        return obj


def fit_vqc_router(X_train, y_train, verbose=True, **settings) -> VQCRouter:
    return VQCRouter(SELECTED_FEATURES, **settings).fit(X_train, y_train, verbose=verbose)


def predict_rescue_proba(router: VQCRouter, X: pd.DataFrame) -> np.ndarray:
    """Same name and contract as router.models.classical.predict_rescue_proba."""
    return router.predict_proba(X)
