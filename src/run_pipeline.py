#!/usr/bin/env python3
"""
Pipeline completo do case iFood.

Uso (na raiz do repositório):
    python src/run_pipeline.py

Windows PowerShell:
    $env:PYTHONPATH = "src"
    python src/run_pipeline.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ifood.config import ProjectPaths


def _check_raw_data(paths: ProjectPaths) -> None:
    missing = [p for p in (paths.offers, paths.profile, paths.transactions) if not p.exists()]
    if missing:
        names = ", ".join(p.name for p in missing)
        raise FileNotFoundError(
            f"Dados brutos não encontrados: {names}\n"
            "Baixe o dataset e coloque em data/raw/:\n"
            "  https://data-architect-test-source.s3.sa-east-1.amazonaws.com/"
            "ds-technical-evaluation-data.tar.gz"
        )


def main() -> None:
    paths = ProjectPaths.from_repo_root(ROOT)
    _check_raw_data(paths)

    print("=" * 60)
    print("1/3 — ETL (PySpark com fallback pandas)")
    print("=" * 60)
    from ifood.spark_etl import run_etl

    run_etl(paths)

    print("\n" + "=" * 60)
    print("2/3 — Modelagem causal + avaliação de política")
    print("=" * 60)
    from run_modeling import main as run_modeling

    metrics = run_modeling()

    print("\n" + "=" * 60)
    print("3/3 — Gráficos de diagnóstico")
    print("=" * 60)
    from generate_plots import main as generate_plots

    generate_plots()

    m = metrics["matched_observational_evaluation"]["optimized_dr"]
    b = metrics["campaign_baseline"]["all_customers_per_client"]
    proj = metrics["business_projections"]["conservative_annual_brl"]

    print("\n" + "=" * 60)
    print("RESUMO EXECUTIVO")
    print("=" * 60)
    print(f"  Baseline campanha (diluída):     R$ {b:.2f} / cliente")
    print(f"  Política DR (match observacional): R$ {m['mean_net_value']:.2f} / cliente")
    print(f"  Conversão (matched):             {m['conversion_rate']:.1%}")
    print(f"  Cobertura observacional:         {m['coverage']:.1%}")
    print(f"  Projeção anual conservadora:     R$ {proj:,.0f}")
    print("=" * 60)
    print(f"\nMétricas completas: {paths.data_processed / 'model_metrics.json'}")


if __name__ == "__main__":
    main()
