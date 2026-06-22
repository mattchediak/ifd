"""End-to-end modeling pipeline for offline evaluation and business projections."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ifood.config import ProjectPaths
from ifood.evaluation import PolicyEvaluator, auuc, qini_coefficient
from ifood.features import build_customer_features, build_interaction_dataset, feature_columns
from ifood.uplift import DRLearner, MultiTreatmentPolicy


def load_raw(paths: ProjectPaths) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    with open(paths.offers) as f:
        offers = pd.DataFrame(json.load(f))
    with open(paths.profile) as f:
        profiles = pd.DataFrame(json.load(f))
    with open(paths.transactions) as f:
        tx_raw = json.load(f)

    transactions = pd.DataFrame([
        {
            "event": r["event"],
            "account_id": r["account_id"],
            "time_since_test_start": r["time_since_test_start"],
            "value": r["value"],
            "amount": r["value"].get("amount"),
        }
        for r in tx_raw
    ])
    return offers, profiles, transactions


def enrich_offer_features(panel: pd.DataFrame, offers: pd.DataFrame) -> pd.DataFrame:
    offer_map = offers.set_index("id")
    for col in ("min_value", "duration", "discount_value"):
        panel[col] = panel["offer_id"].map(offer_map[col])
    panel["is_control"] = panel["offer_type"].eq("informational").astype(int)
    return panel


def _row_from_comparison(comparison: pd.DataFrame, policy: str) -> dict:
    row = comparison.loc[comparison["policy"] == policy]
    if row.empty:
        return {"mean_reward": 0.0, "conversion_rate": 0.0, "coverage": 0.0, "n_matched": 0}
    return row.iloc[0].to_dict()


def main() -> dict:
    paths = ProjectPaths.from_repo_root(ROOT)
    offers, profiles, transactions = load_raw(paths)

    customer_features = build_customer_features(profiles, transactions)
    panel = build_interaction_dataset(transactions, offers, customer_features)
    panel = enrich_offer_features(panel, offers)

    for col in ("min_value", "duration", "discount_value"):
        panel[f"{col}_offer_z"] = (panel[col] - panel[col].mean()) / (panel[col].std() or 1.0)

    feat_cols = [c for c in feature_columns(panel) if c in panel.columns]
    feat_cols += ["min_value_offer_z", "duration_offer_z", "discount_value_offer_z"]

    customers = panel["account_id"].unique()
    rng = np.random.default_rng(42)
    rng.shuffle(customers)
    split = int(0.8 * len(customers))
    train_users = set(customers[:split])
    val_users = set(customers[split:])

    train = panel[panel["account_id"].isin(train_users)].copy()
    val = panel[panel["account_id"].isin(val_users)].copy()

    avg_ticket = float(panel.loc[panel["txn_mean"] > 0, "txn_mean"].median() or 12.77)
    offer_costs = offers.set_index("id")["discount_value"].to_dict()

    policy_model = MultiTreatmentPolicy(
        offer_costs=offer_costs,
        avg_ticket=avg_ticket,
        learner=DRLearner(n_splits=5, random_state=42),
    )
    policy_model.fit(train, feat_cols, outcome_col="converted")

    val_customers = val.drop_duplicates("account_id").set_index("account_id")
    recommended = policy_model.predict_best_offer(val_customers, offers)
    champion = train.groupby("offer_id")["converted"].mean().idxmax()

    champion_policy = pd.Series(champion, index=recommended.index)
    random_policy = pd.Series(
        rng.choice(train["offer_id"].unique(), size=len(recommended)),
        index=recommended.index,
    )

    evaluator = PolicyEvaluator()
    comparison = evaluator.compare_policies(
        val,
        policies={
            "optimized_dr": recommended,
            "best_single_offer": champion_policy,
            "random": random_policy,
        },
    )

    opt = _row_from_comparison(comparison, "optimized_dr")
    champion_row = _row_from_comparison(comparison, "best_single_offer")
    random_row = _row_from_comparison(comparison, "random")

    matched_ids = evaluator.matched_customer_ids(val, recommended)
    campaign_baseline_all = float(val.groupby("account_id")["net_value"].mean().mean())
    campaign_baseline_cohort = evaluator.cohort_campaign_baseline(val, matched_ids)

    lift_vs_cohort = (
        (opt["mean_reward"] - campaign_baseline_cohort) / abs(campaign_baseline_cohort) * 100
        if campaign_baseline_cohort else 0.0
    )
    lift_vs_random = (
        (opt["mean_reward"] - random_row["mean_reward"]) / abs(random_row["mean_reward"]) * 100
        if random_row["mean_reward"] else 0.0
    )

    val_qini = val.copy()
    val_qini["treatment"] = (val_qini["is_control"] == 0).astype(int)
    X_val = val_qini[feat_cols].to_numpy(dtype=float)
    learner = policy_model.learner
    cate_labels = [
        o for o in policy_model._offer_ids
        if o not in learner.control_offer_ids_ and o != learner.control_label_
    ]
    uplift = learner.predict_cate(X_val, cate_labels).max(axis=1)
    y = val_qini["converted"].to_numpy()
    treatment = val_qini["treatment"].to_numpy()

    qini = qini_coefficient(y, uplift, treatment)
    auuc_score = auuc(y, uplift, treatment)
    uplift30 = PolicyEvaluator.uplift_at_k(y, uplift, treatment, k=0.3)

    n_customers = len(profiles)
    n_val_customers = val["account_id"].nunique()
    per_campaign_lift = opt["mean_reward"] - campaign_baseline_cohort
    conservative_annual = per_campaign_lift * int(opt["n_matched"]) * 12
    upside_annual = (opt["mean_reward"] - campaign_baseline_all) * n_customers * 12

    metrics = {
        "n_customers": n_customers,
        "n_val_customers": n_val_customers,
        "n_interactions": len(panel),
        "avg_ticket": round(avg_ticket, 2),
        "control_offer": learner.control_label_,
        "champion_offer": champion,
        "uplift_diagnostics": {
            "qini_coefficient": round(qini, 4),
            "auuc": round(auuc_score, 4),
            "uplift_at_30pct": round(uplift30, 4),
        },
        "campaign_baseline": {
            "all_customers_per_client": round(campaign_baseline_all, 2),
            "matched_cohort_per_client": round(campaign_baseline_cohort, 2),
            "description": "Média diluída do valor líquido por cliente na campanha multi-oferta",
        },
        "matched_observational_evaluation": {
            "optimized_dr": {
                "mean_net_value": round(opt["mean_reward"], 2),
                "conversion_rate": round(opt["conversion_rate"], 4),
                "coverage": round(opt["coverage"], 4),
                "n_matched": int(opt["n_matched"]),
            },
            "best_single_offer": {
                "mean_net_value": round(champion_row["mean_reward"], 2),
                "conversion_rate": round(champion_row["conversion_rate"], 4),
                "coverage": round(champion_row["coverage"], 4),
                "n_matched": int(champion_row["n_matched"]),
            },
            "random": {
                "mean_net_value": round(random_row["mean_reward"], 2),
                "conversion_rate": round(random_row["conversion_rate"], 4),
                "coverage": round(random_row["coverage"], 4),
                "n_matched": int(random_row["n_matched"]),
            },
            "lift_vs_matched_cohort_pct": round(lift_vs_cohort, 1),
            "lift_vs_random_matched_pct": round(lift_vs_random, 1),
        },
        "business_projections": {
            "conservative_annual_brl": round(conservative_annual, 0),
            "conservative_note": (
                "Apenas clientes com match observacional na validação; "
                "não extrapola para a base inteira"
            ),
            "upside_annual_brl": round(upside_annual, 0),
            "upside_note": "Cenário se performance matched generalizar para 17k clientes; requer A/B",
            "per_campaign_lift_per_matched_client_brl": round(per_campaign_lift, 2),
        },
        "policy_comparison": comparison.to_dict(orient="records"),
    }

    paths.data_processed.mkdir(parents=True, exist_ok=True)
    with open(paths.data_processed / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    panel.to_parquet(paths.unified_dataset, index=False)
    customer_features.to_parquet(paths.customer_features, index=False)

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return metrics


if __name__ == "__main__":
    main()
