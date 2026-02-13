"""Validation: chrF, BERTScore, and rule-based clinical drift checks with flags."""

import json
import logging
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

# Negation cues (RO and EN) – presence/absence should match between RO and RO'
NEGATION_RO = [
    r"\bnu\b", r"\bnici\b", r"\bfără\b", r"\bneprezentând\b", r"\bneprezintă\b",
    r"\bneprezență\b", r"\bnema[iî]\b", r"\bniciun\b", r"\bniciuna\b", r"\bnimeni\b",
]
NEGATION_EN = [
    r"\bno\b", r"\bnot\b", r"\bnever\b", r"\bnone\b", r"\bwithout\b",
    r"\bdoesn't\b", r"\bdon't\b", r"\bdoes not\b", r"\bdo not\b", r"\bno one\b",
]

# Risk keywords – should appear in EN if in RO (simplified)
RISK_RO = [
    r"\bsinucidere\b", r"\bautolesiv\b", r"\bagresiv\b", r"\bpericol\b",
    r"\brisc\b", r"\bviolen\b", r"\bucidere\b", r"\bsuicid\b",
]
RISK_EN = [
    r"\bsuicid", r"\bself[- ]?harm", r"\baggress", r"\bdanger", r"\brisk",
    r"\bviolen", r"\bhomicid", r"\bkill",
]

# Critical clinical term mappings: (RO phrase, EN must contain one of these, EN must NOT contain)
# Used to flag serious mistranslations (e.g. "la culcare" → "at lunch")
CRITICAL_TERMS: List[Tuple[str, List[str], List[str]]] = [
    ("la culcare", ["bedtime", "at night", "at bedtime", "evening", "before bed"], ["at lunch", "lunch"]),
    ("dimineața", ["morning", "in the morning", "a.m"], ["evening", "night"]),
    ("seara", ["evening", "at night", "in the evening", "p.m"], ["morning", "lunch"]),
    ("accese de furie", ["anger", "outburst", "rage", "fury"], ["access"]),
]

# Medication/dose pattern: number + mg (or similar)
MED_PATTERN = re.compile(r"\d+\s*(?:mg|mL|mcg|IU|g)\b", re.I)
# Numbers (digits)
NUMBER_PATTERN = re.compile(r"\d+(?:[.,]\d+)?")


def _extract_numbers(text: str) -> List[str]:
    return NUMBER_PATTERN.findall(text)


def _extract_med_doses(text: str) -> List[str]:
    return MED_PATTERN.findall(text)


def _count_negation_cues(text: str, patterns: List[str]) -> int:
    return sum(1 for p in patterns if re.search(p, text, re.I))


def _count_risk_terms(text: str, patterns: List[str]) -> int:
    return sum(1 for p in patterns if re.search(p, text, re.I))


def _normalize_for_chrf(text: str) -> str:
    """Lowercase and collapse whitespace so chrF focuses on content, not case/spacing."""
    return re.sub(r"\s+", " ", text.lower().strip())


def compute_chrf(
    hypothesis: str,
    reference: str,
    normalize: bool = True,
) -> float:
    """chrF score between one hypothesis and one reference. If normalize=True, lowercases and collapses whitespace to get higher, more comparable scores."""
    try:
        import sacrebleu
        if normalize:
            hypothesis = _normalize_for_chrf(hypothesis)
            reference = _normalize_for_chrf(reference)
        return sacrebleu.sentence_chrf(hypothesis, [reference]).score
    except Exception:
        return 0.0


def _compute_bertscore_subprocess(hypothesis: str, reference: str, lang: str) -> Optional[Tuple[float, float, float]]:
    """Run BERTScore in a subprocess (fresh interpreter) to avoid transformers/regex import conflicts."""
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
            json.dump({"hyp": hypothesis, "ref": reference, "lang": lang}, f, ensure_ascii=False)
            path = f.name
        code = """
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    d = json.load(f)
from bert_score import score
P, R, F1 = score([d["hyp"]], [d["ref"]], lang=d.get("lang", "en"), verbose=False)
print(json.dumps({"p": float(P.item()), "r": float(R.item()), "f1": float(F1.item())}))
"""
        result = subprocess.run(
            [sys.executable, "-c", code, path],
            capture_output=True,
            text=True,
            timeout=60,
            cwd=Path(__file__).resolve().parent.parent,
        )
        Path(path).unlink(missing_ok=True)
        if result.returncode != 0:
            return None
        out = json.loads(result.stdout.strip())
        return (out["p"], out["r"], out["f1"])
    except Exception as e:
        logger.debug("BERTScore subprocess failed: %s", e)
        return None


def compute_bertscore(hypothesis: str, reference: str, lang: str = "en") -> Tuple[float, float, float]:
    """BERTScore P, R, F1. Tries in-process, then subprocess (avoids regex/transformers conflict). Returns (0,0,0) if not available."""
    try:
        from bert_score import score as _bert_score
        P, R, F1 = _bert_score([hypothesis], [reference], lang=lang, verbose=False)
        return (float(P.item()), float(R.item()), float(F1.item()))
    except Exception as e1:
        if lang != "en":
            try:
                from bert_score import score as _bert_score
                P, R, F1 = _bert_score([hypothesis], [reference], lang="en", verbose=False)
                logger.warning("BERTScore lang=%s failed (%s), used en fallback.", lang, e1)
                return (float(P.item()), float(R.item()), float(F1.item()))
            except Exception:
                pass
        # Subprocess fallback: fresh interpreter so transformers/regex not already loaded
        result = _compute_bertscore_subprocess(hypothesis, reference, lang)
        if result:
            logger.info("BERTScore computed via subprocess (in-process failed: %s).", e1)
            return result
        if lang != "en":
            result = _compute_bertscore_subprocess(hypothesis, reference, "en")
            if result:
                logger.info("BERTScore (en) computed via subprocess.")
                return result
        logger.warning("BERTScore failed: %s", e1)
        return (0.0, 0.0, 0.0)


def check_negation_drift(ro_orig: str, ro_back: str) -> bool:
    """True if drift: negation cues mismatch between RO and RO'."""
    n_ro = _count_negation_cues(ro_orig, NEGATION_RO)
    n_back = _count_negation_cues(ro_back, NEGATION_RO)
    return n_ro != n_back


def check_risk_preservation(ro_orig: str, en_text: str) -> bool:
    """True if drift: risk terms in RO but not reflected in EN (simple: no risk term in EN)."""
    n_ro = _count_risk_terms(ro_orig, RISK_RO)
    n_en = _count_risk_terms(en_text, RISK_EN)
    if n_ro == 0:
        return False
    return n_en == 0


def check_med_drift(ro_orig: str, ro_back: str) -> bool:
    """True if drift: medication/dose patterns differ between RO and RO'."""
    med_orig = set(_extract_med_doses(ro_orig))
    med_back = set(_extract_med_doses(ro_back))
    return med_orig != med_back


def check_number_drift(ro_orig: str, ro_back: str, en_text: str) -> bool:
    """True if drift: numbers in RO not preserved in RO' or EN."""
    nums_ro = set(_extract_numbers(ro_orig))
    nums_back = set(_extract_numbers(ro_back))
    nums_en = set(_extract_numbers(en_text))
    if nums_ro != nums_back:
        return True
    # EN should contain at least the same numeric values (may have more from "mg" etc.)
    for n in nums_ro:
        if n not in nums_en and n not in " ".join(nums_en):
            return True
    return False


def check_critical_drift(ro_orig: str, en_text: str) -> bool:
    """True if a critical clinical term was mistranslated (e.g. culcare→lunch)."""
    ro_lower = ro_orig.lower()
    en_lower = en_text.lower()
    for ro_phrase, ok_patterns, bad_patterns in CRITICAL_TERMS:
        if ro_phrase not in ro_lower:
            continue
        has_ok = any(re.search(p, en_lower, re.I) for p in ok_patterns)
        has_bad = any(re.search(p, en_lower, re.I) for p in bad_patterns)
        if has_bad and not has_ok:
            return True
    return False


def run_validation(
    ro_orig: str,
    en_text: str,
    ro_back: str | None,
    normalize_chrf: bool = True,
) -> dict:
    """Compute metrics and drift flags. ro_back is None if back-translation was skipped. BERTScore is omitted (optional)."""
    out = {
        "chrf": 0.0,
        "flags": [],
    }
    if ro_back:
        out["chrf"] = compute_chrf(ro_back, ro_orig, normalize=normalize_chrf)
        if check_negation_drift(ro_orig, ro_back):
            out["flags"].append("NEGATION_DRIFT")
        if check_med_drift(ro_orig, ro_back):
            out["flags"].append("MED_DRIFT")
        if check_number_drift(ro_orig, ro_back, en_text):
            out["flags"].append("NUMBER_DRIFT")
        if check_risk_preservation(ro_orig, en_text):
            out["flags"].append("RISK_TERM_DRIFT")
        # High risk: combination of risk term drift and negation drift
        if "RISK_TERM_DRIFT" in out["flags"] and "NEGATION_DRIFT" in out["flags"]:
            out["flags"].append("HIGH_RISK_DRIFT")
    # Critical mistranslation check (RO vs EN): e.g. "la culcare" → "at lunch"
    if check_critical_drift(ro_orig, en_text):
        out["flags"].append("CRITICAL_DRIFT")
    return out
