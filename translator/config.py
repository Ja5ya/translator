"""Load pipeline config from YAML (and optional env overrides)."""

from pathlib import Path
from typing import Any, Optional

import yaml


def load_config(config_path: Optional[Path] = None) -> dict[str, Any]:
    """Load config from config.yaml in project root if path not given."""
    if config_path is None:
        config_path = Path(__file__).resolve().parent.parent / "config.yaml"
    if not config_path.exists():
        return _default_config()
    with open(config_path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return {**_default_config(), **(data or {})}


def _default_config() -> dict[str, Any]:
    return {
        "model": "nllb",
        "model_id": "facebook/nllb-200-distilled-600M",
        "src_lang": "ron_Latn",
        "tgt_lang": "eng_Latn",
        "max_length": 512,
        "batch_size": 8,
        "chunk_size": 400,
        "chunk_overlap": 50,
    }
