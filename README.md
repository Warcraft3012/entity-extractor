# Entity Extractor — Bank Transaction Narrations

An ML pipeline that extracts entity/party names from Indian bank statement narration fields. Runs **fully offline** — no external APIs or LLM calls.

---

## Problem

Each transaction in a bank statement has a narration like:

```
upi-swiggy-swiggyupi@axisbank-utib0000000-209323473444-food
imps-209400523291-googleindiadigital-utib-xxxxxxxxxxx2063-
neftcr-pytm0123456-one97communicationslimited-narpatsinghrajput-ref123
```

The goal is to extract the **entity or party name** from these strings:

| Input | Output |
|---|---|
| `upi-swiggy-swiggyupi@axisbank-...` | `swiggy` |
| `imps-209400523291-googleindiadigital-...` | `googleindiadigital` |
| `neftcr-pytm0123456-one97communicationslimited-...` | `one97communicationslimited` |
| `upi-vanidevirpatel-ranchhodaram98@okicici-...` | `vanidevirpatel` |

---

## Approach

The pipeline uses a **hybrid strategy**: rule-based extraction first, with an ML fallback for edge cases.

### Stage 1 — Rule-based extraction (primary)
Indian bank narrations follow structured formats: `UPI`, `IMPS`, `NEFT CR/DR`, `RTGS`, `NACH`. Each format places the entity name at a predictable position, extractable with regex.

- Fast and fully interpretable
- Covers ~99% of real-world narrations
- No training data required

### Stage 2 — ML fallback (secondary)
For narrations that don't match any rule pattern, a TF-IDF character n-gram + Logistic Regression classifier is trained on labeled samples. This handles unusual or malformed narration formats.

- Trained on labeled data from the provided dataset
- Only activates when rules return no result

### Why this design?
Pure ML would achieve lower accuracy on this task because:
- Most of the signal is structural (position in the narration string), not semantic
- Many entity classes have only 1–2 training examples — too few for reliable ML
- Rules are transparent and debuggable, which matters in a fintech context

---

## Evaluation Results

Evaluated on 1,001 labeled transactions from `Narpat_Transactions.xlsx`:

| Metric | Score |
|---|---|
| Rule-only accuracy | 98.5% |
| Hybrid accuracy | 98.5% |
| Weighted F1 score | 98.41% |
| Labeled samples | 1,001 |
| Unique entities | 411 |

### Known Limitations

1. **Truncated narrations**: Some narrations are cut off mid-entity (e.g. `upi-bhushanramdasnklimited...`). The truncation happens in the source PDF — the entity string is physically longer than what was stored.

2. **Trailing digit ambiguity**: Some entity names end with a digit that's part of the name (e.g. `xxxpgnkotak` vs `xxxpgnkotak811sav`). Without external ground truth, the rule extracts the full token.

3. **Label noise**: A few ground-truth labels appear to be category names (`UPI-Dr`) rather than entity names — these are genuine label inconsistencies in the source data, not model errors.

4. **Unseen narration formats**: If a bank uses a non-standard format not covered by the six regex patterns, the pipeline returns `unknown`. New formats can be added to `_PATTERNS` in `extractor.py`.

---

## Project Structure

```
entity_extractor/
├── extractor.py          # Core pipeline (rules + ML)
├── train_evaluate.py     # Training and full evaluation
├── predict.py            # Inference CLI (single + batch)
├── requirements.txt
├── data/
│   └── Narpat_Transactions.xlsx
├── models/
│   └── ml_fallback.pkl   # Saved ML model (auto-generated)
└── tests/
    └── test_extractor.py
```

---

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train and evaluate

```bash
python train_evaluate.py --data data/Narpat_Transactions.xlsx
```

This trains the ML fallback (if enough data exists) and prints full evaluation scores.

### 3. Predict — single narration

```bash
python predict.py --narration "upi-swiggy-swiggyupi@axisbank-utib0000000-209323473444-food"
```

Output:
```
Input   : upi-swiggy-swiggyupi@axisbank-utib0000000-209323473444-food
Entity  : swiggy
```

### 4. Predict — batch CSV

```bash
python predict.py --input transactions.csv --output results.csv
```

Input CSV must have a `Description` column.

### 5. Run tests

```bash
python -m pytest tests/ -v
```

---

## Adding Support for New Narration Formats

Edit the `_PATTERNS` list in `extractor.py`:

```python
_PATTERNS = [
    # existing patterns ...
    # Add new format:
    (r'newformat[-/][a-z0-9.]+[-/]([a-z0-9._]+)[-/]', 1),
]
```

The second element is the regex capture group number containing the entity name.
