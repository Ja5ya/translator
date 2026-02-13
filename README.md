# Romanian → English translation pipeline

Local pipeline for Romanian psychiatry clinical notes: RO→EN translation, optional EN→RO back-translation, and validation (chrF, BERTScore, clinical drift flags).

**How the model works and how we judge performance:** see [PERFORMANCE.md](PERFORMANCE.md).

## Layout

- **`input/`** – UTF-8 `.txt` files (Romanian notes)
- **`output/`** – Created by the pipeline:
  - `{stem}.en.txt` – English translation
  - `{stem}.ro_back.txt` – Romanian back-translation (if `--backtranslate`)
  - `{stem}.report.json` – chrF, BERTScore, and flags (e.g. `NEGATION_DRIFT`, `MED_DRIFT`)
- **`config.yaml`** – Model and limits (easy to change model)
- **`translator/`** – Package: config, models, chunking, validation, pipeline
- **`cli.py`** – CLI: `translate` and `report`

## Usage

From the project root (`/home/jayao/rom_eng_rom_translator`):

```bash
# Install deps
pip install -r requirements.txt

# Translate: input folder → output folder (RO→EN + optional EN→RO + JSON reports)
python cli.py translate --input-dir input --output-dir output --model nllb --backtranslate

# Shorter (uses defaults: input/, output/, nllb, backtranslate=true)
python cli.py translate

# No back-translation
python cli.py translate --no-backtranslate

# Aggregate stats and top 50 most divergent files
python cli.py report --output-dir output --top 50
```

Raw note text is never printed to the console; only paths and aggregate stats.

## Changing the model

1. **Config** – Edit `config.yaml`:
   - `model: nllb` (only `nllb` is implemented for now)
   - `model_id: "facebook/nllb-200-distilled-600M"` (or e.g. `facebook/nllb-200-distilled-1.3B`)
   - `max_length`, `chunk_size`, `chunk_overlap` as needed

2. **CLI** – Same model is used; to add e.g. `seamless` later, extend `translator/models.py`:
   - Add an entry in `MODEL_REGISTRY` with `model_id`, `src_lang`, `tgt_lang`, `build`, and `translate` for that backend.
   - Then: `python cli.py translate --model seamless`

3. **First run** – Uses the same NLLB model as `translation_model_test.ipynb` (`facebook/nllb-200-distilled-600M`). First time will download the model (~1–2 GB).

## Validation and flags

- **chrF** – Round-trip similarity (RO vs RO'). We **normalize** (lowercase, collapse whitespace) before scoring so chrF focuses on content. Higher = better (75–90 typical for good round-trip; 100 would require identical strings).
- **Flags** – `NEGATION_DRIFT`, `MED_DRIFT`, `NUMBER_DRIFT`, `RISK_TERM_DRIFT`, `HIGH_RISK_DRIFT`, **`CRITICAL_DRIFT`**. Known mistranslations are **post-edited** automatically (see `translator/post_edit.py`).

Chunk reassembly strips overlapping prefixes to avoid duplicated sentences.

## Getting higher chrF and fewer flags

- **Higher chrF:** Default model is **1.3B** (`config.yaml`); it gives better round-trip than 600M. chrF is computed on **normalized** text (lowercase, single spaces), so scores are typically a few points higher and more comparable.
- **Fewer flags:** Post-edit fixes known errors (e.g. “at lunch” → “at bedtime” when source has “culcare”). For even fewer flags, keep 1.3B and review/add post-edit rules in `translator/post_edit.py`.
# translator
