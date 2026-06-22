---
marp: true
theme: default
paginate: true
size: 16:9
style: |
  section { font-family: 'Segoe UI', sans-serif; }
  h1 { color: #EA1D2C; }
  h2 { color: #3D0000; }
---

# Otimização Inteligente de Cupons iFood
### Personalização causal de ofertas para maximizar conversão e margem

Case Técnico de Data Science · 2026

---

## O Problema

- **17 mil clientes** recebem em média **4 ofertas cada** (e-mail, app, web, social)
- **10 tipos de cupom** — BOGO, desconto e informativo — com custos distintos
- Campanha multi-blast **dilui** o valor: baseline de **R$ 1,42** por cliente
- Ofertas informacionais convertem **0%** mas ocupam slot na jornada

> **Oportunidade:** enviar **uma** oferta certa por cliente, não todas.

---

## Nossa Solução — Uplift Causal

| Etapa | O que faz |
|-------|-----------|
| **Dados** | 300k eventos → painel cliente × oferta (PySpark) |
| **Modelo** | DR-Learner estima efeito incremental de cada cupom por perfil |
| **Política** | Recomenda oferta que maximiza **valor líquido** (conversão × ticket − desconto) |

**Diferencial:** em vez de prever "quem compra", estimamos **quem compra por causa do cupom** — evitando subsidiar quem já converteria.

---

## Resultados (validação hold-out, avaliação observacional)

| Métrica | Hoje | Com modelo | Evidência |
|---------|-----:|----------:|-----------|
| Valor líquido / cliente | R$ 1,42 | **R$ 4,60** | 37% cobertura matched |
| vs. alocação aleatória | R$ 1,50 | **R$ 4,60** | **+207%** |
| vs. melhor oferta única | R$ 4,67 | **R$ 4,60** | equivalente |
| Conversão (matched) | ~45% | **71%** | hold-out 20% |
| Priorização top 30% | — | **+84 p.p.** | uplift CATE |

**Projeção conservadora:** ~**R$ 39 mil/ano** (cohort validado, 12 campanhas).

*Generalização para 17k clientes requer piloto A/B.*

---

## Próximos Passos

1. **Piloto A/B** — 10% da base, política DR vs. campanha atual (4 semanas)
2. **API de scoring** — integração com CRM / push em tempo real
3. **Refinamento** — timing, canal preferido, sazonalidade
4. **Monitoramento** — dashboard de uplift, ROI e cannibalização

**Entregáveis:** pipeline reproduzível (`python src/run_pipeline.py`), notebooks PySpark, código modular em `src/ifood/`.
