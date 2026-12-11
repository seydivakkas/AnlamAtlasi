"""Local-only configuration; model loading belongs to M01."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    model_path: Path = Path("models/Bilge-embedding-1B")
    seed: int = 42
    embedding_dimension: int = 2048
    offline: bool = True

    def __post_init__(self):
        if self.offline is not True:
            raise ValueError("Offline mode is required")
        if self.embedding_dimension != 2048:
            raise ValueError("Unexpected embedding dimension")
        if not 0 <= self.seed < 2**32:
            raise ValueError("Invalid seed")
