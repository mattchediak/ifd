"""Offline policy evaluation and uplift diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def qini_curve(
    y: np.ndarray,
    uplift: np.ndarray,
    treatment: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Standard Qini curve (Radcliffe & Surry, 1999).

    Returns (population_fractions, cumulative_incremental_conversions).
    """
    order = np.argsort(-uplift)
    y_sorted = y[order].astype(float)
    t_sorted = treatment[order].astype(float)
    n = len(y)

    n_t = t_sorted.sum()
    n_c = n - n_t
    if n_t == 0 or n_c == 0:
        return np.linspace(0, 1, n + 1), np.zeros(n + 1)

    cum_y_t = np.cumsum(y_sorted * t_sorted)
    cum_y_c = np.cumsum(y_sorted * (1 - t_sorted))
    curve = cum_y_t - cum_y_c * (n_t / n_c)

    fractions = np.arange(1, n + 1) / n
    return fractions, np.concatenate([[0.0], curve])


def qini_coefficient(y: np.ndarray, uplift: np.ndarray, treatment: np.ndarray) -> float:
    """
    Normalized Qini coefficient in [0, 1] when the model ranks perfectly.

    Computed as AUUC(model) - AUUC(random) divided by the maximum achievable lift.
    """
    fractions, curve = qini_curve(y, uplift, treatment)
    n = len(y)
    n_t = treatment.sum()
    n_c = n - n_t
    if n_t == 0 or n_c == 0 or curve[-1] == 0:
        return 0.0

    random_curve = curve[-1] * fractions
    model_auuc = float(np.trapz(curve[1:], fractions))
    random_auuc = float(np.trapz(random_curve, fractions))
    return (model_auuc - random_auuc) / abs(curve[-1])


def auuc(y: np.ndarray, uplift: np.ndarray, treatment: np.ndarray) -> float:
    """Area Under the Uplift Curve — normalized by final lift."""
    fractions, curve = qini_curve(y, uplift, treatment)
    if curve[-1] == 0:
        return 0.0
    return float(np.trapz(curve[1:], fractions) / abs(curve[-1]))


@dataclass
class PolicyEvaluator:
    """Offline policy evaluation utilities."""

    @staticmethod
    def ips_value(
        observed_reward: np.ndarray,
        propensity: np.ndarray,
        policy_prob: np.ndarray,
        behavior_prob: np.ndarray,
    ) -> float:
        weight = policy_prob / np.maximum(behavior_prob, 1e-3)
        return float(np.mean(observed_reward * weight))

    @staticmethod
    def doubly_robust_value(
        observed_reward: np.ndarray,
        propensity: np.ndarray,
        policy_prob: np.ndarray,
        behavior_prob: np.ndarray,
        reward_model: np.ndarray,
    ) -> float:
        correction = policy_prob * (observed_reward - reward_model) / np.maximum(behavior_prob, 1e-3)
        return float(np.mean(reward_model + correction))

    def compare_policies(
        self,
        df: pd.DataFrame,
        policies: dict[str, pd.Series | np.ndarray],
        reward_col: str = "net_value",
        customer_col: str = "account_id",
    ) -> pd.DataFrame:
        """
        Compare policies at customer level using observational matches only.

        Reward is recorded only when the customer actually received the assigned offer.
        """
        rows = []
        n_customers = df[customer_col].nunique()

        for name, assignment in policies.items():
            if isinstance(assignment, np.ndarray):
                policy_map = (
                    df.assign(_assigned=assignment)
                    .drop_duplicates(customer_col)
                    .set_index(customer_col)["_assigned"]
                )
            else:
                policy_map = assignment

            matched_rewards = []
            matched_conversions = []
            for account_id, offer_id in policy_map.items():
                hit = df[(df[customer_col] == account_id) & (df["offer_id"] == offer_id)]
                if len(hit):
                    matched_rewards.append(hit[reward_col].iloc[0])
                    matched_conversions.append(hit["converted"].iloc[0])

            coverage = len(matched_rewards) / n_customers if n_customers else 0.0
            rows.append({
                "policy": name,
                "coverage": coverage,
                "n_matched": len(matched_rewards),
                "mean_reward": float(np.mean(matched_rewards)) if matched_rewards else 0.0,
                "total_reward": float(np.sum(matched_rewards)) if matched_rewards else 0.0,
                "conversion_rate": float(np.mean(matched_conversions)) if matched_conversions else 0.0,
            })
        return pd.DataFrame(rows).sort_values("mean_reward", ascending=False)

    @staticmethod
    def cohort_campaign_baseline(
        df: pd.DataFrame,
        customer_ids: list[str],
        customer_col: str = "account_id",
        reward_col: str = "net_value",
    ) -> float:
        """Average diluted campaign value for a specific customer cohort."""
        subset = df[df[customer_col].isin(customer_ids)]
        if subset.empty:
            return 0.0
        return float(subset.groupby(customer_col)[reward_col].mean().mean())

    @staticmethod
    def matched_customer_ids(
        df: pd.DataFrame,
        assignment: pd.Series,
        customer_col: str = "account_id",
    ) -> list[str]:
        ids = []
        for account_id, offer_id in assignment.items():
            hit = df[(df[customer_col] == account_id) & (df["offer_id"] == offer_id)]
            if len(hit):
                ids.append(account_id)
        return ids

    @staticmethod
    def uplift_at_k(
        y: np.ndarray,
        uplift: np.ndarray,
        treatment: np.ndarray,
        k: float = 0.3,
    ) -> float:
        n_top = max(1, int(len(y) * k))
        top = np.argsort(-uplift)[:n_top]
        y_t, t_t = y[top], treatment[top]
        treat = y_t[t_t == 1].mean() if (t_t == 1).any() else 0.0
        control = y_t[t_t == 0].mean() if (t_t == 0).any() else 0.0
        return float(treat - control)
