from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

from geometry import clean_box

def create_masks(docs, predmap, outdir, padding):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for d in tqdm(docs):
        op = outdir / Path(d['image_path']).name
        if op.exists():
            continue
        im = Image.open(d['image_path']).convert('RGB')
        draw = ImageDraw.Draw(im)
        for p in predmap.get(d['name'], []):
            b = p['bbox']
            draw.rectangle([max(0, b[0] - padding), max(0, b[1] - padding), min(d['width'], b[2] + padding), min(d['height'], b[3] + padding)], fill=(0, 0, 0))
        im.save(op, quality=95)

def _stroke_mask(gray, b):
    x1, y1, x2, y2 = map(int, b)
    crop = gray[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros((0, 0), bool)
    _, bw = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return bw == 0

def _privacy_doc(d, preds, padding, threshold):
    gray = cv2.imread(d['image_path'], cv2.IMREAD_GRAYSCALE)
    mask = np.zeros(gray.shape, bool)
    for p in preds:
        x1, y1, x2, y2 = p['bbox']
        mask[max(0, y1 - padding):min(d['height'], y2 + padding), max(0, x1 - padding):min(d['width'], x2 + padding)] = True
    protected = []
    bytype = defaultdict(list)
    for g in d['gold']:
        num = den = 0
        for b in g['word_boxes']:
            st = _stroke_mask(gray, b)
            x1, y1, x2, y2 = b
            den += int(st.sum())
            num += int((st & mask[y1:y2, x1:x2]).sum())
        ratio = num / den if den else 0.0
        ok = ratio >= threshold
        protected.append(ok)
        bytype[g['label_key'].split('|')[0]].append(ok)
    form_num = form_den = 0
    for w in d['data']['text']['word']:
        if w.get('source') != 'form':
            continue
        b = clean_box(w['wordbox'])
        st = _stroke_mask(gray, b)
        x1, y1, x2, y2 = b
        form_den += int(st.sum())
        form_num += int((st & mask[y1:y2, x1:x2]).sum())
    return {'protected': sum(protected), 'entities': len(protected), 'zero_leak': int(all(protected)), 'form_masked': form_num, 'form_strokes': form_den, 'bytype': bytype}
