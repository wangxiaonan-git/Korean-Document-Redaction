# Korean Administrative Document Redaction Evaluation

Evaluation utilities for region-based entity matching, privacy protection, and OCR quality.

## Environment

Python 3.10 or later.

```sh
pip install -r requirements.txt
python run.py --data data --predictions predictions.jsonl --ocr ocr.jsonl --output results
```

## Input

Obtain the original dataset by applying for access through [AI Hub](https://www.aihub.or.kr/). The original data are not distributed with this repository. Arrange the evaluation annotations and images as `data/labeled_json/*.json` and `data/ocr_image/*`.

Each annotation JSON contains `image` (`file_name`, `width`, `height`), `text.word` (entries with `wordbox`, `value`, and `source`), and `entities` (entries with `entity_type`, `semantic_role`, `word_ids`, and `text`). Word IDs are zero-based indices into `text.word`. Template words have `source: "form"`. Bounding boxes use pixel coordinates `[x1, y1, x2, y2]`.

Predictions and OCR are JSON Lines files, with one record per document. Document IDs are image filenames without extensions. Example records (synthetic):

```json
{"document":"sample","predictions":[{"label_key":"PS_NAME|APPLICANT","bbox":[10,20,60,40]}]}
```

```json
{"document":"sample","words":[{"id":0,"text":"홍길동","bbox":[10,20,60,40]}]}
```

## Evaluation

- `evaluation.py`: greedy one-to-one matching at 0.5 gold-word coverage; detection F1 ignores labels, strict P/R/F1 requires matching entity type and semantic role. IoU F1 uses strict labels and IoU ≥ 0.5. EDR is the proportion of documents with all entities matched strictly and no extra predictions. Entity scores are micro-averaged.
- `redaction.py`: black rectangles with 4-pixel padding; EPR measures entities with at least 90% of their text strokes covered, ZLDR measures documents with all entities protected, and TOR measures the fraction of template text strokes covered. Strokes are estimated using Otsu thresholding within word boxes.
- `ocr_quality.py`: OCR words with more than 50% of their area inside a gold entity box are concatenated in reading order. ASCII spaces are removed before exact matching and character-level Levenshtein distance. CER is total edit distance divided by total reference characters.

Outputs include aggregate and document-level JSON metrics, redacted images, and an OCR quality CSV. Use a fresh output directory for each prediction set.
