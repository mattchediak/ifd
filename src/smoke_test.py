"""Smoke test — verifica imports e existência dos dados brutos."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ifood.config import ProjectPaths
from ifood.evaluation import PolicyEvaluator, qini_coefficient
from ifood.uplift import DRLearner, MultiTreatmentPolicy


def test_imports():
    paths = ProjectPaths.from_repo_root(ROOT)
    assert paths.offers.exists(), f"Missing {paths.offers}"
    assert paths.profile.exists(), f"Missing {paths.profile}"
    assert paths.transactions.exists(), f"Missing {paths.transactions}"
    print("OK — imports e dados brutos")


if __name__ == "__main__":
    test_imports()
