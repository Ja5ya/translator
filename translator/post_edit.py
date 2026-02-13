"""Optional post-editing to fix known mistranslations (e.g. culcare→bedtime)."""

import re
from typing import List, Tuple

# (RO phrase that must be in source, EN wrong phrase, EN correct replacement)
# Applied when source contains the RO phrase and EN contains the wrong phrase
POST_EDIT_RULES: List[Tuple[str, str, str]] = [
    ("culcare", "at lunch", "at bedtime"),
    ("culcare", "lunch", "bedtime"),
    ("dimineața", "in the evening", "in the morning"),
    ("dimineața", "at night", "in the morning"),
    ("seara", "in the morning", "in the evening"),
    ("seara", "at lunch", "in the evening"),
    ("accese de furie", "anger access", "anger outbursts"),
]


def apply_post_edit(ro_orig: str, en_text: str) -> str:
    """Apply known corrections when source RO contains phrase and EN has wrong translation."""
    ro_lower = ro_orig.lower()
    out = en_text
    for ro_phrase, en_wrong, en_correct in POST_EDIT_RULES:
        if ro_phrase in ro_lower and en_wrong.lower() in out.lower():
            # Replace case-insensitively but preserve surrounding
            out = re.sub(re.escape(en_wrong), en_correct, out, flags=re.I)
    return out
