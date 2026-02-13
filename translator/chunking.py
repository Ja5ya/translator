"""Chunk long texts by sentence/paragraph with overlap for translation."""

import re
from typing import List


def chunk_text(
    text: str,
    chunk_size: int = 400,
    overlap: int = 50,
) -> List[str]:
    """Split text into chunks by sentences, with overlap. Preserves sentence boundaries."""
    if not text or not text.strip():
        return []
    if len(text) <= chunk_size:
        return [text.strip()]

    # Split on sentence boundaries (., !, ? followed by space or end)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return [text.strip()]

    chunks: List[str] = []
    current: List[str] = []
    current_len = 0
    overlap_sentences: List[str] = []

    for sent in sentences:
        sent_len = len(sent) + 1
        if current_len + sent_len <= chunk_size:
            current.append(sent)
            current_len += sent_len
        else:
            if current:
                chunk = " ".join(current)
                chunks.append(chunk)
                # Keep last few sentences for overlap
                overlap_len = 0
                overlap_sentences = []
                for s in reversed(current):
                    overlap_len += len(s) + 1
                    overlap_sentences.insert(0, s)
                    if overlap_len >= overlap:
                        break
            current = list(overlap_sentences)
            current_len = sum(len(s) + 1 for s in current)
            current.append(sent)
            current_len += sent_len

    if current:
        chunks.append(" ".join(current))
    return chunks


def _words(s: str) -> List[str]:
    return s.split()


def _strip_overlap_prefix(prev: str, current: str, max_overlap_words: int = 15) -> str:
    """Remove from start of current the prefix that overlaps with end of prev (by words)."""
    pw = _words(prev)
    cw = _words(current)
    if not cw or not pw:
        return current
    n = min(max_overlap_words, len(pw), len(cw))
    for k in range(n, 0, -1):
        if pw[-k:] == cw[:k]:
            return " ".join(cw[k:]).strip()
    return current


def reassemble_chunks(translated_chunks: List[str], strip_overlap: bool = True) -> str:
    """Join translated chunks. If strip_overlap=True, deduplicate overlapping starts."""
    if not translated_chunks:
        return ""
    if len(translated_chunks) == 1:
        return translated_chunks[0].strip()
    if not strip_overlap:
        return " ".join(translated_chunks).strip()
    parts = [translated_chunks[0].strip()]
    for i in range(1, len(translated_chunks)):
        stripped = _strip_overlap_prefix(parts[-1], translated_chunks[i])
        if stripped:
            parts.append(stripped)
    return " ".join(parts).strip()
