import argparse
import json
from pathlib import Path

from evaluation import evaluate
from geometry import _gold_entities
from ocr_quality import upstage_ocr_quality
from redaction import create_masks


def load_records(path, field):
    records = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                records[row['document']] = row[field]
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--ocr', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    predictions = load_records(args.predictions, 'predictions')
    ocr = load_records(args.ocr, 'words')
    docs = []
    for path in sorted((args.data / 'labeled_json').glob('*.json')):
        data = json.loads(path.read_text(encoding='utf-8'))
        info = data['image']
        name = Path(info['file_name']).stem
        docs.append({'name': name, 'doc_type': data.get('doc_type', ''), 'image_path': str(args.data / 'ocr_image' / info['file_name']), 'width': int(info['width']), 'height': int(info['height']), 'data': data, 'gold': _gold_entities(data), 'upstage_words': ocr[name]})
    if not docs:
        raise ValueError('No annotation files found')
    if any(d['name'] not in predictions for d in docs):
        raise ValueError('Missing prediction records')
    args.output.mkdir(parents=True, exist_ok=True)
    metrics, rows = evaluate(docs, predictions)
    (args.output / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    (args.output / 'document_metrics.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    create_masks(docs, predictions, args.output / 'redacted', 4)
    upstage_ocr_quality(docs, args.output)


if __name__ == '__main__':
    main()
