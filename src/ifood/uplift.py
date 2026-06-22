"""
Doubly Robust (DR) Learner for multi-treatment conditional average treatment
effects (CATE) estimation.

References
----------
Künzel et al. (2019). Metalearners for estimating heterogeneous treatment
    effects using machine learning. PNAS.
Athey & Wager (2021). Policy learning with observational data. Econometrica.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder


@dataclass
class DRLearner:
    """
    Cross-fitted DR-Learner for discrete multi-arm treatment assignment.

    For each treatment arm k, estimates:
        tau_k(x) = E[Y(k) - Y(0) | X = x]
    using doubly robust pseudo-outcomes that remain consistent when either the
    propensity model or the outcome model is correctly specified.
    """

    n_splits: int = 5
    random_state: int = 42
    outcome_model: Any = field(default_factory=lambda: LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    ))
    propensity_model: Any = field(default_factory=lambda: LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    ))
    cate_model: Any = field(default_factory=lambda: LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        num_leaves=20,
        random_state=42,
        verbose=-1,
    ))

    treatment_encoder_: LabelEncoder | None = field(default=None, init=False)
    control_label_: str | None = field(default=None, init=False)
    cate_models_: dict[str, Any] = field(default_factory=dict, init=False)
    propensities_: np.ndarray | None = field(default=None, init=False)

    control_offer_ids_: set[str] = field(default_factory=set, init=False)

    def fit(
        self,
        X: np.ndarray,
        treatment: np.ndarray,
        y: np.ndarray,
        control_offer_ids: set[str] | None = None,
    ) -> DRLearner:
        self.treatment_encoder_ = LabelEncoder()
        t_encoded = self.treatment_encoder_.fit_transform(treatment)
        treatments = self.treatment_encoder_.classes_

        if control_offer_ids:
            self.control_offer_ids_ = set(control_offer_ids)
            control_candidates = [t for t in treatments if t in self.control_offer_ids_]
        else:
            self.control_offer_ids_ = set()
            control_candidates = []

        self.control_label_ = control_candidates[0] if control_candidates else treatments[0]
        control_idx = int(np.where(treatments == self.control_label_)[0][0])

        n = len(y)
        mu_hat = np.zeros((n, len(treatments)))
        e_hat = np.zeros((n, len(treatments)))
        skf = StratifiedKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state,
        )

        for train_idx, val_idx in skf.split(X, t_encoded):
            X_tr, X_val = X[train_idx], X[val_idx]
            t_tr, y_tr = t_encoded[train_idx], y[train_idx]

            prop_model = clone(self.propensity_model)
            prop_model.fit(X_tr, t_tr)
            e_hat[val_idx] = self._clip(prop_model.predict_proba(X_val))

            for k, _ in enumerate(treatments):
                mask = t_tr == k
                if mask.sum() < 10:
                    mu_hat[val_idx, k] = y_tr[mask].mean() if mask.sum() else y.mean()
                    continue
                reg = clone(self.outcome_model)
                reg.fit(X_tr[mask], y_tr[mask])
                mu_hat[val_idx, k] = reg.predict(X_val)

        self.propensities_ = e_hat
        self.cate_models_ = {}

        for k, label in enumerate(treatments):
            if label in self.control_offer_ids_ or label == self.control_label_:
                continue

            # DR pseudo-outcome for arm k vs control (Kennedy 2020).
            ind_k = (t_encoded == k).astype(float)
            ind_0 = (t_encoded == control_idx).astype(float)
            pi_k = e_hat[:, k]
            pi_0 = e_hat[:, control_idx]

            dr = (
                (ind_k / np.maximum(pi_k, 1e-3)) * (y - mu_hat[:, k])
                - (ind_0 / np.maximum(pi_0, 1e-3)) * (y - mu_hat[:, control_idx])
                + mu_hat[:, k]
                - mu_hat[:, control_idx]
            )

            cate = clone(self.cate_model)
            cate.fit(X, dr)
            self.cate_models_[label] = cate

        return self

    def predict_cate(self, X: np.ndarray, treatment_labels: list[str] | None = None) -> np.ndarray:
        if treatment_labels is None:
            treatment_labels = list(self.cate_models_.keys())
        preds = np.column_stack([
            self.cate_models_[label].predict(X) for label in treatment_labels
        ])
        return preds

    @staticmethod
    def _clip(proba: np.ndarray, eps: float = 1e-3) -> np.ndarray:
        proba = np.clip(proba, eps, 1 - eps)
        return proba / proba.sum(axis=1, keepdims=True)


@dataclass
class MultiTreatmentPolicy:
    """
    Welfare-maximizing policy: assign each customer the offer with highest
    predicted incremental net value.
    """

    offer_costs: dict[str, float]
    avg_ticket: float
    learner: DRLearner = field(default_factory=DRLearner)

    def fit(self, df: pd.DataFrame, feature_cols: list[str], outcome_col: str = "converted") -> MultiTreatmentPolicy:
        X = df[feature_cols].to_numpy(dtype=float)
        treatment = df["offer_id"].to_numpy()
        y = df[outcome_col].to_numpy(dtype=float)

        control_ids = set(df.loc[df["is_control"] == 1, "offer_id"].unique())
        self.learner.fit(X, treatment, y, control_offer_ids=control_ids or None)

        self._feature_cols = feature_cols
        self._offer_ids = sorted(df["offer_id"].unique())
        return self

    def predict_best_offer(
        self,
        customer_features: pd.DataFrame,
        offers: pd.DataFrame,
    ) -> pd.Series:
        """Return the offer_id maximizing predicted incremental net value per customer."""
        offer_map = offers.set_index("id")
        customers = customer_features.reset_index(drop=True)
        n_customers = len(customers)
        n_offers = len(self._offer_ids)
        score_matrix = np.zeros((n_customers, n_offers))

        cate_labels = [
            o for o in self._offer_ids
            if o not in self.learner.control_offer_ids_ and o != self.learner.control_label_
        ]

        for j, offer_id in enumerate(self._offer_ids):
            offer = offer_map.loc[offer_id]
            cf = customers.copy()
            cf["offer_id"] = offer_id
            cf["min_value"] = offer["min_value"]
            cf["duration"] = offer["duration"]
            cf["discount_value"] = offer["discount_value"]
            cf["is_control"] = int(offer["offer_type"] == "informational")
            for col in ("min_value", "duration", "discount_value"):
                zcol = f"{col}_offer_z"
                if zcol in self._feature_cols:
                    cf[zcol] = (offer[col] - offer_map[col].mean()) / (offer_map[col].std() or 1.0)

            X = cf[self._feature_cols].to_numpy(dtype=float)

            if offer_id in self.learner.control_offer_ids_ or offer_id == self.learner.control_label_:
                score_matrix[:, j] = 0.0
                continue

            idx = cate_labels.index(offer_id)
            uplift = self.learner.predict_cate(X, cate_labels)[:, idx]
            score_matrix[:, j] = uplift * self.avg_ticket - self.offer_costs.get(offer_id, 0.0)

        best_idx = score_matrix.argmax(axis=1)
        return pd.Series(
            [self._offer_ids[i] for i in best_idx],
            index=customer_features.index,
            name="recommended_offer",
        )

    def score_offers(self, X: np.ndarray, offer_ids: list[str]) -> np.ndarray:
        """Score matrix [n_customers, n_offers] of predicted net incremental value."""
        cate_labels = [
            o for o in offer_ids
            if o not in self.learner.control_offer_ids_ and o != self.learner.control_label_
        ]
        cate = self.learner.predict_cate(X, cate_labels)
        scores = np.zeros((X.shape[0], len(offer_ids)))
        for j, oid in enumerate(offer_ids):
            if oid == self.learner.control_label_:
                continue
            idx = cate_labels.index(oid)
            scores[:, j] = cate[:, idx] * self.avg_ticket - self.offer_costs.get(oid, 0.0)
        return scores
