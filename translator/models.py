"""Pluggable translation models. Same NLLB logic as translation_model_test.ipynb."""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List

import torch


@dataclass
class TranslatorConfig:
    """Config for one language-pair (RO→EN or EN→RO)."""
    model_id: str
    src_lang: str
    tgt_lang: str
    max_length: int = 512
    batch_size: int = 8


def _build_nllb(cfg: TranslatorConfig, device: str) -> Dict[str, Any]:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg.model_id)
    model = model.to(device)
    return {"model": model, "tokenizer": tokenizer, "cfg": cfg, "device": device}


def _translate_nllb(
    pipe: Dict[str, Any],
    texts: List[str],
    src_lang: str,
    tgt_lang: str,
    max_length: int = 512,
) -> List[str]:
    if not texts:
        return []
    model = pipe["model"]
    tokenizer = pipe["tokenizer"]
    device = pipe["device"]

    tokenizer.src_lang = src_lang
    forced_bos_id = tokenizer.convert_tokens_to_ids(tgt_lang)

    inputs = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    ).to(device)

    out = model.generate(
        **inputs,
        forced_bos_token_id=forced_bos_id,
        max_length=max_length,
    )
    return tokenizer.batch_decode(out, skip_special_tokens=True)


# Registry: model_key -> (config_builder, translate_fn)
# config_builder: (config_dict) -> TranslatorConfig for RO→EN and optionally EN→RO
# We use a single TranslatorConfig for NLLB (same model, different src/tgt).
MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "nllb": {
        "model_id": "facebook/nllb-200-distilled-600M",
        "src_lang": "ron_Latn",
        "tgt_lang": "eng_Latn",
        "build": _build_nllb,
        "translate": _translate_nllb,
    },
    # "seamless": { ... }  # add later
}


def get_config_for_model(
    model_key: str,
    model_id: str | None = None,
    max_length: int = 512,
    batch_size: int = 8,
) -> tuple[TranslatorConfig, TranslatorConfig]:
    """Return (RO→EN config, EN→RO config) for the given model key."""
    entry = MODEL_REGISTRY.get(model_key)
    if not entry:
        raise ValueError(f"Unknown model: {model_key}. Choose from: {list(MODEL_REGISTRY)}")
    mid = model_id or entry["model_id"]
    sl = entry["src_lang"]
    tl = entry["tgt_lang"]
    ro2en = TranslatorConfig(model_id=mid, src_lang=sl, tgt_lang=tl, max_length=max_length, batch_size=batch_size)
    en2ro = TranslatorConfig(model_id=mid, src_lang=tl, tgt_lang=sl, max_length=max_length, batch_size=batch_size)
    return ro2en, en2ro


def build_pipeline(cfg: TranslatorConfig, device: str | None = None) -> Dict[str, Any]:
    """Build translator pipeline (model + tokenizer) for the given config."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model_key = _config_to_model_key(cfg)
    entry = MODEL_REGISTRY[model_key]
    return entry["build"](cfg, device)


def _config_to_model_key(cfg: TranslatorConfig) -> str:
    for k, v in MODEL_REGISTRY.items():
        if v["model_id"] == cfg.model_id:
            return k
    return "nllb"


def translate_batch(
    pipe: Dict[str, Any],
    texts: List[str],
    src_lang: str,
    tgt_lang: str,
    max_length: int = 512,
) -> List[str]:
    """Translate a list of texts. Uses the same backend as the pipeline (e.g. NLLB)."""
    cfg = pipe.get("cfg")
    model_key = _config_to_model_key(cfg) if cfg else "nllb"
    fn = MODEL_REGISTRY[model_key]["translate"]
    return fn(pipe, texts, src_lang, tgt_lang, max_length)
