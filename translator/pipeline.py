"""Pipeline: read input folder, translate RO→EN, optional EN→RO, validate, write output folder."""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .chunking import chunk_text, reassemble_chunks
from .config import load_config
from .models import (
    TranslatorConfig,
    build_pipeline,
    get_config_for_model,
    translate_batch,
)
from .post_edit import apply_post_edit
from .validation import run_validation


def _device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _load_notes(input_dir: Path) -> List[Tuple[str, str]]:
    """Load all UTF-8 .txt files; returns list of (filename, text)."""
    out = []
    for p in sorted(input_dir.glob("*.txt")):
        text = p.read_text(encoding="utf-8").strip()
        if text:
            out.append((p.name, text))
    return out


def _translate_long(
    pipe: Dict[str, Any],
    text: str,
    cfg: TranslatorConfig,
    chunk_size: int,
    chunk_overlap: int,
) -> str:
    """Translate a long text by chunking with overlap."""
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=chunk_overlap)
    if not chunks:
        return ""
    translated = translate_batch(
        pipe,
        chunks,
        cfg.src_lang,
        cfg.tgt_lang,
        cfg.max_length,
    )
    return reassemble_chunks(translated)


def process_one_file(
    input_path: Path,
    ro_text: str,
    pipe_ro2en: Dict[str, Any],
    cfg_ro2en: TranslatorConfig,
    pipe_en2ro: Optional[Dict[str, Any]],
    cfg_en2ro: Optional[TranslatorConfig],
    chunk_size: int,
    chunk_overlap: int,
) -> Tuple[str, Optional[str], Dict[str, Any]]:
    """
    Translate one note: RO→EN, optional EN→RO, run validation.
    Returns (en_text, ro_back or None, report_dict).
    """
    # RO → EN (chunk if long)
    if len(ro_text) <= chunk_size:
        en_list = translate_batch(
            pipe_ro2en, [ro_text], cfg_ro2en.src_lang, cfg_ro2en.tgt_lang, cfg_ro2en.max_length
        )
        en_text = en_list[0] if en_list else ""
    else:
        en_text = _translate_long(
            pipe_ro2en, ro_text, cfg_ro2en, chunk_size, chunk_overlap
        )
    # Optional post-edit: fix known mistranslations (e.g. "la culcare" → "at lunch" → "at bedtime")
    en_text = apply_post_edit(ro_text, en_text)

    ro_back = None
    if pipe_en2ro and cfg_en2ro:
        if len(en_text) <= chunk_size:
            ro_back_list = translate_batch(
                pipe_en2ro, [en_text], cfg_en2ro.src_lang, cfg_en2ro.tgt_lang, cfg_en2ro.max_length
            )
            ro_back = ro_back_list[0] if ro_back_list else None
        else:
            ro_back = _translate_long(
                pipe_en2ro, en_text, cfg_en2ro, chunk_size, chunk_overlap
            )

    report = run_validation(ro_orig=ro_text, en_text=en_text, ro_back=ro_back)
    return en_text, ro_back, report


def process_folder(
    input_dir: Path,
    output_dir: Path,
    *,
    model_key: str = "nllb",
    model_id: Optional[str] = None,
    backtranslate: bool = True,
    batch_size: int = 8,
    max_length: int = 512,
    chunk_size: int = 400,
    chunk_overlap: int = 50,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Process all .txt in input_dir: translate RO→EN, optional EN→RO, validate.
    Writes to output_dir: {stem}.en.txt, {stem}.ro_back.txt (if backtranslate), {stem}.report.json.
    Does not log raw note text to console.
    Returns summary dict: file count, flags counts, etc.
    """
    device = _device()
    cfg_global = load_config(config_path)
    model_key = cfg_global.get("model", model_key)
    model_id = model_id or cfg_global.get("model_id")
    max_length = cfg_global.get("max_length", max_length)
    chunk_size = cfg_global.get("chunk_size", chunk_size)
    chunk_overlap = cfg_global.get("chunk_overlap", chunk_overlap)

    cfg_ro2en, cfg_en2ro = get_config_for_model(
        model_key, model_id=model_id, max_length=max_length, batch_size=batch_size
    )
    pipe_ro2en = build_pipeline(cfg_ro2en, device)
    # Same model for EN→RO; reuse pipeline with different src/tgt
    pipe_en2ro = pipe_ro2en if backtranslate else None

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    notes = _load_notes(Path(input_dir))
    if not notes:
        return {"files_processed": 0, "message": "No .txt files in input dir"}

    summary: Dict[str, Any] = {
        "files_processed": 0,
        "backtranslate": backtranslate,
        "model": model_key,
        "flags_count": {},
        "reports": [],
    }
    flag_counts: Dict[str, int] = {}

    for filename, ro_text in notes:
        stem = Path(filename).stem
        en_text, ro_back, report = process_one_file(
            Path(input_dir) / filename,
            ro_text,
            pipe_ro2en,
            cfg_ro2en,
            pipe_en2ro,
            cfg_en2ro if backtranslate else None,
            chunk_size,
            chunk_overlap,
        )

        (output_dir / f"{stem}.en.txt").write_text(en_text, encoding="utf-8")
        if ro_back is not None:
            (output_dir / f"{stem}.ro_back.txt").write_text(ro_back, encoding="utf-8")

        report["file"] = filename
        for f in report.get("flags", []):
            flag_counts[f] = flag_counts.get(f, 0) + 1
        (output_dir / f"{stem}.report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        summary["reports"].append(report)
        summary["files_processed"] += 1

    summary["flags_count"] = flag_counts
    return summary


def print_summary(summary: Dict[str, Any]) -> None:
    """Print only counts and paths, no raw note content."""
    print(f"Processed: {summary.get('files_processed', 0)} file(s)")
    print(f"Model: {summary.get('model', 'nllb')}")
    print(f"Back-translation: {summary.get('backtranslate', False)}")
    if summary.get("flags_count"):
        print("Flags:", summary["flags_count"])
