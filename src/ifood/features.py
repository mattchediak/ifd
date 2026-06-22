"""Feature engineering utilities for customer-offer interaction modeling."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def _coalesce_offer_id(value: dict) -> str | None:
    return value.get("offer_id") or value.get("offer id")


def build_customer_features(
    profiles: pd.DataFrame,
    transactions: pd.DataFrame,
    reference_day: int = 0,
) -> pd.DataFrame:
    """
    Aggregate pre-treatment behavioral signals at the customer level.

    Features are computed strictly from events with time <= reference_day to
    avoid temporal leakage when predicting offer response.
    """
    tx = transactions[transactions["time_since_test_start"] <= reference_day].copy()

    spend = (
        tx[tx["event"] == "transaction"]
        .groupby("account_id")["amount"]
        .agg(
            txn_count="count",
            txn_total="sum",
            txn_mean="mean",
            txn_std="std",
        )
        .fillna(0.0)
    )

    prof = profiles.copy()
    prof["registered_on"] = pd.to_datetime(prof["registered_on"], format="%Y%m%d", errors="coerce")
    prof["account_age_days"] = (pd.Timestamp("2018-01-01") - prof["registered_on"]).dt.days
    prof["age"] = prof["age"].clip(lower=18, upper=100)
    prof["credit_card_limit"] = prof["credit_card_limit"].fillna(prof["credit_card_limit"].median())
    prof["gender"] = prof["gender"].fillna("U")

    gender_dummies = pd.get_dummies(prof["gender"], prefix="gender", dtype=float)
    features = (
        prof.set_index("id")
        .join(spend, how="left")
        .join(gender_dummies, how="left")
        .fillna({"txn_count": 0, "txn_total": 0, "txn_mean": 0, "txn_std": 0})
    )

    for col in ("age", "account_age_days", "credit_card_limit", "txn_count", "txn_total", "txn_mean"):
        features[f"{col}_z"] = _zscore(features[col])

    return features.reset_index().rename(columns={"id": "account_id"})


def build_interaction_dataset(
    transactions: pd.DataFrame,
    offers: pd.DataFrame,
    customer_features: pd.DataFrame,
) -> pd.DataFrame:
    """
    Construct a customer × offer panel with funnel outcomes and offer metadata.

    Each row represents one (account_id, offer_id) pair with binary indicators
    for received / viewed / completed and the realized discount cost.
    """
    offers = offers.copy()
    offers["offer_id"] = offers["id"]
    offers["is_control"] = offers["offer_type"].isin({"informational"}).astype(int)

    events = transactions.copy()
    events["offer_id"] = events["value"].apply(_coalesce_offer_id)

    received = (
        events[events["event"] == "offer received"]
        .groupby(["account_id", "offer_id"])
        .agg(received_day=("time_since_test_start", "min"))
        .reset_index()
    )
    viewed = (
        events[events["event"] == "offer viewed"]
        .groupby(["account_id", "offer_id"])
        .size()
        .rename("viewed")
        .reset_index()
    )
    completed = (
        events[events["event"] == "offer completed"]
        .groupby(["account_id", "offer_id"])
        .agg(
            completed=("offer_id", "size"),
            reward=("value", lambda s: s.apply(lambda v: v.get("reward") or 0).sum()),
        )
        .reset_index()
    )

    panel = received.merge(viewed, on=["account_id", "offer_id"], how="left")
    panel = panel.merge(completed, on=["account_id", "offer_id"], how="left")
    panel = panel.merge(offers, on="offer_id", how="left")
    panel = panel.merge(customer_features, on="account_id", how="left")

    panel["viewed"] = panel["viewed"].fillna(0).astype(int).clip(upper=1)
    panel["completed"] = panel["completed"].fillna(0).astype(int).clip(upper=1)
    panel["reward"] = panel["reward"].fillna(0.0)
    panel["converted"] = panel["completed"]

    # Net value proxy: expected gross margin minus realized incentive cost.
    avg_ticket = customer_features["txn_mean"].replace(0, np.nan).median()
    if np.isnan(avg_ticket):
        avg_ticket = transactions.loc[
            transactions["event"] == "transaction", "amount"
        ].mean()
    panel["net_value"] = panel["converted"] * avg_ticket - panel["reward"]

    return panel


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Return modeling feature columns (numeric + offer attributes)."""
    base = [c for c in df.columns if c.endswith("_z")]
    offer_attrs = [
        "min_value",
        "duration",
        "discount_value",
        "is_control",
    ]
    return [c for c in base + offer_attrs if c in df.columns]


def one_hot_offers(df: pd.DataFrame, offer_ids: Sequence[str]) -> pd.DataFrame:
    out = df.copy()
    for oid in offer_ids:
        out[f"offer_{oid[:8]}"] = (out["offer_id"] == oid).astype(float)
    return out


def _zscore(series: pd.Series) -> pd.Series:
    std = series.std()
    if std == 0 or np.isnan(std):
        return pd.Series(0.0, index=series.index)
    return (series - series.mean()) / std
