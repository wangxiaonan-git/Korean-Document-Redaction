from pathlib import Path

import pandas as pd
from tqdm import tqdm

from geometry import area, intersection_area, reading_order

def upstage_ocr_quality(docs, data_root):
    out = []
    total_dist = total_chars = 0

    def lev(a, b):
        prev = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            cur = [i]
            for j, y in enumerate(b, 1):
                cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
            prev = cur
        return prev[-1]
    for d in tqdm(docs):
        pw = d['upstage_words']
        for g in d['gold']:
            rel = [w for w in pw if area(w['bbox']) and intersection_area(w['bbox'], g['bbox']) / area(w['bbox']) > 0.5]
            pred = ''.join((w['text'] for w in reading_order(rel))).replace(' ', '')
            gold = str(g['text']).replace(' ', '')
            dist = lev(gold, pred)
            total_dist += dist
            total_chars += len(gold)
            out.append({'document': d['name'], 'entity_type': g['label_key'].split('|')[0], 'gold': gold, 'upstage': pred, 'exact': int(gold == pred), 'edit_distance': dist, 'gold_chars': len(gold)})
    df = pd.DataFrame(out)
    summary = [{'entity_type': 'ALL', 'entity_exact_accuracy': df.exact.mean(), 'CER': total_dist / total_chars if total_chars else 0, 'entities': len(df)}]
    for t, g in df.groupby('entity_type'):
        summary.append({'entity_type': t, 'entity_exact_accuracy': g.exact.mean(), 'CER': g.edit_distance.sum() / g.gold_chars.sum() if g.gold_chars.sum() else 0, 'entities': len(g)})
    Path(data_root).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(Path(data_root) / 'ocr_quality.csv', index=False, encoding='utf-8-sig')
    return summary
