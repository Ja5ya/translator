# How the model works and how we judge performance

This document explains (1) how Romanian → English → back to Romanian is done, and (2) exactly how we measure and judge performance for real psychiatry notes.

---

## 1. How the model works (Romanian → English → Romanian)

### 1.1 Model: NLLB (No Language Left Behind)

- **What it is:** A single multilingual encoder–decoder (Transformer) that translates between 200+ languages. We use the distilled 600M variant: `facebook/nllb-200-distilled-600M`.
- **How it’s used:** We load the same model twice in terms of *direction*:
  - **RO → EN:** Source language token `ron_Latn` (Romanian), target language token `eng_Latn` (English). The model is given Romanian text and forced to generate English (via `forced_bos_token_id`).
  - **EN → RO (back-translation):** Source `eng_Latn`, target `ron_Latn`. We translate the English output back to Romanian to get RO' for validation.

So the flow is:

```
Original note (RO) → [NLLB: ron_Latn → eng_Latn] → English (EN)
                                                         ↓
Back-translation (RO') ← [NLLB: eng_Latn → ron_Latn] ← English (EN)
```

- **No separate “back-translation model”:** The same NLLB checkpoint is used for both directions; only the source/target language tokens change.
- **Long texts:** If a note is longer than `chunk_size` (config), we split by **sentences** with a small **overlap** (same sentences at the end of one chunk and the start of the next). Each chunk is translated; then we **reassemble** the translated chunks and **strip the overlapping prefix** from each subsequent chunk so the same sentence is not repeated in the final EN or RO' text.

### 1.2 What “performance” means here

- **Translation quality:** How faithful and clinically safe RO→EN is (negations, meds, doses, risk, numbers).
- **Round-trip consistency:** How close RO' is to RO (same meaning and key facts after RO→EN→RO').
- **Automated checks:** We combine a similarity score (chrF, and BERTScore when available) with rule-based **flags** that indicate possible drift or critical errors.

---

## 2. How we judge performance

We judge performance in two ways: (A) **numeric metrics** (chrF, BERTScore) and (B) **rule-based flags** (including a critical-term check). All of this is computed per note and written to `{stem}.report.json`.

### 2.1 Numeric metrics (round-trip: RO vs RO')

The metric compares **back-translation (RO')** to **original Romanian (RO)**. So it measures “how well the round-trip RO→EN→RO' preserves the original text,” not RO vs EN directly.

| Metric | What it measures | How it’s computed |
|--------|-------------------|--------------------|
| **chrF** | Character n-gram overlap (RO' vs RO) | SacreBLEU `sentence_chrf(ro_back, [ro_orig])`. We **normalize** (lowercase, collapse whitespace) before scoring so chrF focuses on content. Higher = more similar (e.g. 75–85 good, 90+ very high). |

- **chrF** is always computed when back-translation is enabled. BERTScore is **not** used (removed).
- **Why chrF rarely reaches 100:** Round-trip RO→EN→RO' almost never reproduces the *exact* original wording (synonyms, word order, punctuation). chrF 75–90 is typically “good” for meaning-preserving MT; 100 would require identical strings. To get **closer to 100**: use the **1.3B model** (default in `config.yaml`) and keep normalization on.

So: **we judge “how well the model does Romanian→English→Romanian” by chrF (RO vs RO').**

### 2.2 Rule-based flags (how we flag problems)

These rules detect specific kinds of drift or errors. They are applied after we have RO, EN, and RO'.

| Flag | Meaning | How we decide |
|------|--------|----------------|
| **NEGATION_DRIFT** | Negation meaning may have changed between RO and RO' | Count of negation cues (e.g. “nu”, “nici”, “fără”) in RO vs RO'; if counts differ → flag. |
| **MED_DRIFT** | Medication/dose info may have changed | Extract dose patterns (e.g. `10 mg`, `2.4 mUI/L`) from RO and RO'; if sets differ → flag. |
| **NUMBER_DRIFT** | Numeric values may have been lost or changed | Compare numeric values in RO, RO', and EN; if RO has numbers missing in RO' or EN → flag. |
| **RISK_TERM_DRIFT** | Risk-related wording in RO not reflected in EN | RO has risk keywords (e.g. sinucidere, risc) but EN has no corresponding risk terms → flag. |
| **HIGH_RISK_DRIFT** | Combined risk + negation concern | Raised when both RISK_TERM_DRIFT and NEGATION_DRIFT are set. |
| **CRITICAL_DRIFT** | Likely critical mistranslation (RO vs EN) | RO contains a critical phrase (e.g. “la culcare”, “dimineața”, “seara”, “accese de furie”) but EN has a wrong equivalent (e.g. “at lunch” for “la culcare”) or missing correct one → flag. |

- **NEGATION_DRIFT / MED_DRIFT / NUMBER_DRIFT / RISK_TERM_DRIFT:** Compare RO with RO' (and EN where relevant) using simple counts and pattern extraction.
- **CRITICAL_DRIFT:** Compares **RO with EN** using a small list of critical clinical terms and allowed/forbidden EN phrases (e.g. “la culcare” must not become “at lunch”).

So: **we judge “how safe and faithful the translation is” by these flags; CRITICAL_DRIFT is reserved for serious mistranslations.**

### 2.3 Summary: how we judge performance

- **Round-trip similarity:** chrF (RO vs RO', normalized) — “how well does RO→EN→RO' preserve the original?”
- **Faithfulness and safety:** Rule-based flags — “did we preserve negations, meds, numbers, risk terms, and avoid critical mistranslations?”
- **Outputs:** For each note, `{stem}.report.json` contains `chrf` and `flags`. The CLI `report` command aggregates mean chrF and flags.

For **real psychiatry notes**, we rely on: (1) chrF for round-trip quality, and (2) flags (especially **CRITICAL_DRIFT** and **HIGH_RISK_DRIFT**) to spot notes that need human review before use.
