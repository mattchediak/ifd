"""Project configuration and path resolution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    """Canonical filesystem layout for the iFood case repository."""

    root: Path

    @property
    def data_raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def data_processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def offers(self) -> Path:
        return self.data_raw / "offers.json"

    @property
    def profile(self) -> Path:
        return self.data_raw / "profile.json"

    @property
    def transactions(self) -> Path:
        return self.data_raw / "transactions.json"

    @property
    def unified_dataset(self) -> Path:
        return self.data_processed / "unified_interactions.parquet"

    @property
    def customer_features(self) -> Path:
        return self.data_processed / "customer_features.parquet"

    @classmethod
    def from_repo_root(cls, root: str | Path | None = None) -> ProjectPaths:
        if root is None:
            # src/ifood/config.py -> repo root is two levels up from src/
            root = Path(__file__).resolve().parents[2]
        return cls(root=Path(root))


# Event taxonomy from the Starbucks/iFood marketing funnel
EVENT_RECEIVED = "offer received"
EVENT_VIEWED = "offer viewed"
EVENT_COMPLETED = "offer completed"
EVENT_TRANSACTION = "transaction"

# Informational offers act as a natural low-cost control arm
CONTROL_OFFER_TYPES = {"informational"}
