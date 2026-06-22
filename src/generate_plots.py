"""Generate EDA and model diagnostic plots."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ifood.config import ProjectPaths


def main() -> None:
    paths = ProjectPaths.from_repo_root(ROOT)
    panel = pd.read_parquet(paths.unified_dataset)

    with open(paths.data_processed / "model_metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)

    paths.data_processed.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    panel.groupby("offer_type")["converted"].mean().plot.bar(ax=axes[0], color="#EA1D2C")
    axes[0].set_title("Taxa de Conversão por Tipo")
    axes[0].set_ylabel("Conversão")

    panel.groupby("offer_type")["net_value"].mean().plot.bar(ax=axes[1], color="#3D0000")
    axes[1].set_title("Valor Líquido Médio")

    panel.boxplot(column="net_value", by="offer_type", ax=axes[2])
    axes[2].set_title("Distribuição de Valor Líquido")
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig(paths.data_processed / "eda_funnel.png", dpi=150)
    plt.close()

    results = pd.DataFrame(metrics["policy_comparison"])
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"optimized_dr": "#EA1D2C", "best_single_offer": "#3D0000", "random": "#888888"}
    bar_colors = [colors.get(p, "#CCCCCC") for p in results["policy"]]
    results.set_index("policy")["mean_reward"].plot.bar(ax=ax, color=bar_colors)
    ax.set_title("Valor Líquido Médio — Avaliação Observacional (Matched)")
    ax.set_ylabel("R$ por cliente")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(paths.data_processed / "policy_comparison.png", dpi=150)
    plt.close()

    print(f"Plots saved to {paths.data_processed}")


if __name__ == "__main__":
    main()
