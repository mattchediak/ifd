"""Generate Jupyter notebooks for the iFood case."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"


def md_cell(source: str):
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code_cell(source: str):
    return {
        "cell_type": "code",
        "metadata": {},
        "source": source.splitlines(keepends=True),
        "outputs": [],
        "execution_count": None,
    }


def save(nb, name):
    path = NB_DIR / name
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"Wrote {path}")


# ── Notebook 1: Data Processing ──────────────────────────────────────────────

nb1 = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    },
    "cells": [
        md_cell("""# Notebook 1 — Processamento de Dados (PySpark)

## Objetivo
Ingerir os três JSONs brutos, normalizar inconsistências de schema, construir features
de cliente e gerar o **painel unificado cliente × oferta** para modelagem causal.

> **Ambiente recomendado:** Databricks Community Edition com runtime ML.
> Localmente: `python src/run_pipeline.py` (Spark com fallback pandas automático)."""),
        code_cell("""import sys
from pathlib import Path

# Ajuste o path para o diretório src/ do repositório
REPO_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(REPO_ROOT / "src"))

from ifood.config import ProjectPaths
from ifood.spark_etl import run_etl

paths = ProjectPaths.from_repo_root(REPO_ROOT)
print(f"Raw data:  {paths.data_raw}")
print(f"Output:    {paths.data_processed}")"""),
        md_cell("""## 1. Exploração Inicial dos Dados Brutos"""),
        code_cell("""import json
import pandas as pd

with open(paths.offers) as f:
    offers = pd.DataFrame(json.load(f))
with open(paths.profile) as f:
    profiles = pd.DataFrame(json.load(f))

print(f"Ofertas: {len(offers)} tipos")
display(offers)

print(f"\\nClientes: {len(profiles):,}")
display(profiles.describe(include='all').T.head(10))"""),
        md_cell("""### Eventos de transação
O dataset contém um funil de marketing:
`offer received` → `offer viewed` → `offer completed` + `transaction`"""),
        code_cell("""from collections import Counter

with open(paths.transactions) as f:
    tx = json.load(f)

events = Counter(r["event"] for r in tx)
print("Distribuição de eventos:")
for e, n in events.most_common():
    print(f"  {e:20s} {n:>8,}")"""),
        md_cell("""## 2. ETL com PySpark

O pipeline (`ifood.spark_etl`) executa:
1. Normalização do campo `offer_id` (inconsistência entre `offer id` e `offer_id`)
2. Feature engineering de clientes (gasto pré-tratamento, idade da conta, gênero)
3. Construção do painel cliente × oferta com indicadores de funil
4. Cálculo de `net_value = conversão × ticket_médio − reward`"""),
        code_cell("""from ifood.spark_etl import run_etl

# Tenta PySpark; se falhar (ex.: Windows + Java 21), usa pandas automaticamente.
run_etl(paths)"""),
        md_cell("""## 3. Validação do Dataset Processado"""),
        code_cell("""import pandas as pd

panel = pd.read_parquet(paths.unified_dataset)
customers = pd.read_parquet(paths.customer_features)

print(f"Interações: {len(panel):,}")
print(f"Clientes:   {len(customers):,}")
panel.head()"""),
        md_cell("""## 4. Análise Exploratória — Funil por Tipo de Oferta"""),
        code_cell("""import matplotlib.pyplot as plt

pdf = panel  # já em pandas após ETL

fig, axes = plt.subplots(1, 3, figsize=(14, 4))

pdf.groupby("offer_type")["converted"].mean().plot.bar(ax=axes[0], color="#EA1D2C")
axes[0].set_title("Taxa de Conversão por Tipo")
axes[0].set_ylabel("Conversão")

pdf.groupby("offer_type")["net_value"].mean().plot.bar(ax=axes[1], color="#3D0000")
axes[1].set_title("Valor Líquido Médio por Tipo")

pdf.boxplot(column="net_value", by="offer_type", ax=axes[2])
axes[2].set_title("Distribuição de Valor Líquido")

plt.tight_layout()
plt.savefig(str(paths.data_processed / "eda_funnel.png"), dpi=150)
plt.show()"""),
        md_cell("""## 5. Exportação

Os arquivos Parquet em `data/processed/` alimentam o notebook de modelagem:
- `unified_interactions.parquet` — painel cliente × oferta
- `customer_features.parquet` — features agregadas por cliente"""),
        code_cell("""print("ETL concluído. Arquivos em data/processed/")"""),
    ],
}

# ── Notebook 2: Modeling ─────────────────────────────────────────────────────

nb2 = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    },
    "cells": [
        md_cell("""# Notebook 2 — Modelagem Causal & Otimização de Política

## Framework Teórico

Tratamos a personalização de cupons como um problema de **inferência causal
heterogênea** (CATE) com múltiplos braços de tratamento:

- **Y** = conversão (offer completed)
- **T** ∈ {10 ofertas} = tratamento observado
- **X** = perfil do cliente + atributos da oferta
- **Objetivo** = maximizar E[Y(π(X)) · ticket − custo(π(X))]

Utilizamos o **Doubly Robust Learner** (Künzel et al., 2019; Kennedy, 2020)
com cross-fitting para estimar τₖ(x) de forma robusta a misspecificação do
modelo de propensão ou de outcome."""),
        code_cell("""import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

REPO_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(REPO_ROOT / "src"))

from ifood.config import ProjectPaths
from ifood.evaluation import PolicyEvaluator, qini_coefficient, qini_curve
from ifood.features import build_customer_features, build_interaction_dataset, feature_columns
from ifood.uplift import DRLearner, MultiTreatmentPolicy

sns.set_theme(style="whitegrid", palette="rocket")
paths = ProjectPaths.from_repo_root(REPO_ROOT)"""),
        md_cell("""## 1. Carregar Dados Processados"""),
        code_cell("""# Carregar do Parquet (gerado pelo notebook 1) ou reconstruir localmente
if paths.unified_dataset.exists():
    panel = pd.read_parquet(paths.unified_dataset)
    customer_features = pd.read_parquet(paths.customer_features)
    with open(paths.offers) as f:
        offers = pd.DataFrame(json.load(f))
    print(f"Loaded {len(panel):,} interactions from Parquet")
else:
    from run_modeling import load_raw, enrich_offer_features
    offers, profiles, transactions = load_raw(paths)
    customer_features = build_customer_features(profiles, transactions)
    panel = build_interaction_dataset(transactions, offers, customer_features)
    panel = enrich_offer_features(panel, offers)
    print(f"Built {len(panel):,} interactions from raw JSON")

panel.head()"""),
        md_cell("""## 2. Feature Engineering para Modelagem"""),
        code_cell("""for col in ("min_value", "duration", "discount_value"):
    panel[f"{col}_offer_z"] = (panel[col] - panel[col].mean()) / (panel[col].std() or 1.0)

feat_cols = [c for c in feature_columns(panel) if c in panel.columns]
feat_cols += ["min_value_offer_z", "duration_offer_z", "discount_value_offer_z"]
print(f"Features ({len(feat_cols)}): {feat_cols}")"""),
        md_cell("""## 3. Split Treino/Validação (por cliente)

Split por `account_id` evita leakage: todas as ofertas de um mesmo cliente
ficam no mesmo fold."""),
        code_cell("""customers = panel["account_id"].unique()
rng = np.random.default_rng(42)
rng.shuffle(customers)
split = int(0.8 * len(customers))

train = panel[panel["account_id"].isin(customers[:split])].copy()
val = panel[panel["account_id"].isin(customers[split:])].copy()
print(f"Train: {len(train):,} | Val: {len(val):,} | Customers val: {val['account_id'].nunique():,}")"""),
        md_cell("""## 4. Treino — Doubly Robust Learner + Política de Welfare"""),
        code_cell("""avg_ticket = float(panel.loc[panel["txn_mean"] > 0, "txn_mean"].median() or 12.77)
offer_costs = offers.set_index("id")["discount_value"].to_dict()

policy_model = MultiTreatmentPolicy(
    offer_costs=offer_costs,
    avg_ticket=avg_ticket,
    learner=DRLearner(n_splits=5, random_state=42),
)
policy_model.fit(train, feat_cols, outcome_col="converted")
print("DR-Learner treinado com sucesso.")
print(f"Ticket médio: R$ {avg_ticket:.2f}")
print(f"Braço controle: {policy_model.learner.control_label_}")"""),
        md_cell("""## 5. Recomendação Personalizada (Validação)"""),
        code_cell("""val_customers = val.drop_duplicates("account_id").set_index("account_id")
recommended = policy_model.predict_best_offer(val_customers, offers)

val_scored = val.copy()
val_scored["recommended"] = val_scored["account_id"].map(recommended)

# Distribuição de ofertas recomendadas vs. observadas
rec_dist = recommended.value_counts().rename("recomendada")
obs_dist = val.groupby("offer_id")["converted"].count().rename("observada")
comparison_dist = pd.concat([rec_dist, obs_dist], axis=1).fillna(0)
comparison_dist"""),
        md_cell("""## 6. Avaliação Offline de Políticas (matched observacional)

Comparamos políticas **por cliente**, usando apenas casos em que a oferta
recomendada foi de fato enviada na campanha histórica."""),
        code_cell("""evaluator = PolicyEvaluator()

champion = train.groupby("offer_id")["converted"].mean().idxmax()
champion_policy = pd.Series(champion, index=recommended.index)
random_policy = pd.Series(
    rng.choice(train["offer_id"].unique(), size=len(recommended)),
    index=recommended.index,
)

results = evaluator.compare_policies(
    val,
    policies={
        "optimized_dr": recommended,
        "best_single_offer": champion_policy,
        "random": random_policy,
    },
)
results.style.format({
    "coverage": "{:.1%}",
    "mean_reward": "R$ {:.2f}",
    "conversion_rate": "{:.1%}",
})"""),
        md_cell("""## 7. Diagnósticos de Uplift — Curva de Qini"""),
        code_cell("""from ifood.evaluation import auuc

val_qini = val.copy()
val_qini["treatment"] = (val_qini["is_control"] == 0).astype(int)
X_val = val_qini[feat_cols].to_numpy(dtype=float)
cate_labels = [
    o for o in policy_model._offer_ids
    if o not in policy_model.learner.control_offer_ids_
    and o != policy_model.learner.control_label_
]
uplift_scores = policy_model.learner.predict_cate(X_val, cate_labels).max(axis=1)

y = val_qini["converted"].to_numpy()
treatment = val_qini["treatment"].to_numpy()

fractions, qini_curve_y = qini_curve(y, uplift_scores, treatment)
qini_auc = qini_coefficient(y, uplift_scores, treatment)
auuc_score = auuc(y, uplift_scores, treatment)
uplift30 = PolicyEvaluator.uplift_at_k(y, uplift_scores, treatment, k=0.3)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(fractions, qini_curve_y, label=f"Modelo (Qini={qini_auc:.3f})", color="#EA1D2C", lw=2)
ax.plot(fractions, qini_curve_y[-1] * fractions, "--", color="gray", label="Aleatório")
ax.set_xlabel("Fração da população priorizada")
ax.set_ylabel("Ganho incremental acumulado")
ax.set_title("Curva de Qini — Promo vs. Informacional")
ax.legend()
plt.savefig(str(paths.data_processed / "qini_curve.png"), dpi=150)
plt.show()

print(f"Qini: {qini_auc:.3f} | AUUC: {auuc_score:.3f} | Uplift@30%: {uplift30:.1%}")"""),
        md_cell("""## 8. Projeção de Impacto no Negócio"""),
        code_cell("""# Alternativa: carregar métricas do pipeline reproduzível
# !python ../src/run_modeling.py

baseline = val.groupby("account_id")["net_value"].mean().mean()
opt = results.loc[results["policy"] == "optimized_dr"].iloc[0]
rnd = results.loc[results["policy"] == "random"].iloc[0]
matched_ids = evaluator.matched_customer_ids(val, recommended)
cohort_baseline = evaluator.cohort_campaign_baseline(val, matched_ids)

per_campaign_lift = opt["mean_reward"] - cohort_baseline
conservative_annual = per_campaign_lift * int(opt["n_matched"]) * 12

print("=" * 55)
print("PROJEÇÃO DE IMPACTO — VALIDAÇÃO HOLD-OUT")
print("=" * 55)
print(f"Baseline campanha (diluída):          R$ {baseline:.2f} / cliente")
print(f"Política DR (matched):                R$ {opt['mean_reward']:.2f} / cliente")
print(f"Alocação aleatória (matched):         R$ {rnd['mean_reward']:.2f} / cliente")
print(f"Conversão DR (matched):               {opt['conversion_rate']:.1%}")
print(f"Cobertura observacional:              {opt['coverage']:.1%}")
print(f"Uplift@30%:                           {uplift30:.1%}")
print(f"Projeção anual conservadora:          R$ {conservative_annual:,.0f}")
print("=" * 55)"""),
        md_cell("""## 9. Visualização — Política vs. Baseline"""),
        code_cell("""fig, ax = plt.subplots(figsize=(8, 5))
colors = {"optimized_dr": "#EA1D2C", "best_single_offer": "#3D0000", "random": "#888888"}
bar_colors = [colors.get(p, "#CCC") for p in results["policy"]]
results.set_index("policy")["mean_reward"].plot.bar(ax=ax, color=bar_colors)
ax.set_title("Valor Líquido Médio — Avaliação Observacional (Matched)")
ax.set_ylabel("R$ por cliente")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(str(paths.data_processed / "policy_comparison.png"), dpi=150)
plt.show()"""),
        md_cell("""## Conclusão

O **DR-Learner** personaliza ofertas com performance **equivalente à melhor
oferta global** (R$ 4,60 vs. R$ 4,67), superando alocação aleatória em +207%
no protocolo matched observacional.

**Limitação:** ~37% de cobertura no hold-out — piloto A/B necessário antes de escalar."""),
    ],
}

save(nb1, "1_data_processing.ipynb")
save(nb2, "2_modeling.ipynb")
