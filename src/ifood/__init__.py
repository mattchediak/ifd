"""iFood offer optimization — causal uplift modeling toolkit."""

from ifood.config import ProjectPaths
from ifood.evaluation import PolicyEvaluator, auuc, qini_coefficient, qini_curve
from ifood.uplift import DRLearner, MultiTreatmentPolicy

__all__ = [
    "ProjectPaths",
    "DRLearner",
    "MultiTreatmentPolicy",
    "PolicyEvaluator",
    "qini_curve",
    "qini_coefficient",
]
