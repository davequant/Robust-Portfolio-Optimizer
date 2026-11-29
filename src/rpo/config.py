"""Load configs/default.toml into a small dict wrapper with resolved paths."""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class Config(dict):
    """The parsed TOML plus the repository root the relative paths refer to."""

    def __init__(self, data: dict, root: Path):
        super().__init__(data)
        self.root = root

    @property
    def data_dir(self) -> Path:
        p = self.root / self["paths"]["data_dir"]
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def reports_dir(self) -> Path:
        p = self.root / self["paths"]["reports_dir"]
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def configs_dir(self) -> Path:
        return self.root / "configs"


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path else ROOT / "configs" / "default.toml"
    with open(path, "rb") as f:
        data = tomllib.load(f)
    return Config(data, path.resolve().parents[1])
