from geometry import area, intersection_area, iou
from redaction import _privacy_doc

def coverage_score(g, p):
    den = sum((area(b) for b in g['word_boxes']))
    return sum((intersection_area(b, p['bbox']) for b in g['word_boxes'])) / den if den else 0.0

def greedy_matches(gold, preds, threshold, same_label=True, score_kind='coverage'):
    pairs = []
    for gi, g in enumerate(gold):
        for pi, p in enumerate(preds):
            if same_label and g['label_key'] != p['label_key']:
                continue
            s = coverage_score(g, p) if score_kind == 'coverage' else iou(g['bbox'], p['bbox'])
            if s >= threshold:
                pairs.append((s, gi, pi))
    usedg = set()
    usedp = set()
    out = []
    for s, gi, pi in sorted(pairs, reverse=True):
        if gi not in usedg and pi not in usedp:
            usedg.add(gi)
            usedp.add(pi)
            out.append((gi, pi, s))
    return out

def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return (p, r, f)

def _doc_eval(d, preds, match_threshold, padding, privacy_threshold):
    g = d['gold']
    det = greedy_matches(g, preds, match_threshold, False)
    strict = greedy_matches(g, preds, match_threshold, True)
    ref = greedy_matches(g, preds, 0.5, True, 'iou')
    priv = _privacy_doc(d, preds, padding, privacy_threshold)
    return {'document': d['name'], 'doc_type': d['doc_type'], 'gold': len(g), 'pred': len(preds), 'det_tp': len(det), 'strict_tp': len(strict), 'iou_tp': len(ref), 'exact': int(len(strict) == len(g) == len(preds)), **{k: v for k, v in priv.items() if k != 'bytype'}, 'det_matches': det, 'strict_matches': strict, 'privacy_bytype': priv['bytype']}

def _aggregate(rows):
    G = sum((r['gold'] for r in rows))
    P = sum((r['pred'] for r in rows))
    dt = sum((r['det_tp'] for r in rows))
    st = sum((r['strict_tp'] for r in rows))
    it = sum((r['iou_tp'] for r in rows))
    dp, dr, df = prf(dt, P - dt, G - dt)
    sp, sr, sf = prf(st, P - st, G - st)
    _, _, if1 = prf(it, P - it, G - it)
    return {'detection_precision': dp, 'detection_recall': dr, 'detection_f1': df, 'strict_precision': sp, 'strict_recall': sr, 'strict_f1': sf, 'iou50_strict_f1': if1, 'exact_document_rate': sum((r['exact'] for r in rows)) / len(rows), 'entity_protection_rate': sum((r['protected'] for r in rows)) / sum((r['entities'] for r in rows)), 'zero_leakage_document_rate': sum((r['zero_leak'] for r in rows)) / len(rows), 'template_overmask_rate': sum((r['form_masked'] for r in rows)) / sum((r['form_strokes'] for r in rows)) if sum((r['form_strokes'] for r in rows)) else 0.0}


def evaluate(docs, predictions, match_threshold=0.5, padding=4, privacy_threshold=0.9):
    rows = [_doc_eval(d, predictions.get(d["name"], []), match_threshold, padding, privacy_threshold) for d in docs]
    return _aggregate(rows), rows
