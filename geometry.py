from collections import defaultdict
from typing import Sequence, List

def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])

def intersection_area(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))

def iou(a, b):
    inter = intersection_area(a, b)
    den = area(a) + area(b) - inter
    return inter / den if den else 0.0

def union_box(boxes):
    if not boxes:
        return None
    return [min((b[0] for b in boxes)), min((b[1] for b in boxes)), max((b[2] for b in boxes)), max((b[3] for b in boxes))]

def clean_box(b):
    return [int(round(float(x))) for x in b]

def _vertical_same_line(a, b):
    overlap = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    h = min(a[3] - a[1], b[3] - b[1])
    return h > 0 and overlap > 0.5 * h

def reading_order(words: Sequence[dict]) -> List[dict]:
    n = len(words)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def join(a, b):
        a, b = (find(a), find(b))
        if a != b:
            parent[b] = a
    for i in range(n):
        for j in range(i + 1, n):
            if _vertical_same_line(words[i]['bbox'], words[j]['bbox']):
                join(i, j)
    groups = defaultdict(list)
    for i, w in enumerate(words):
        groups[find(i)].append(w)
    rows = list(groups.values())
    rows.sort(key=lambda r: (min((w['bbox'][1] for w in r)), sum(((w['bbox'][1] + w['bbox'][3]) / 2 for w in r)) / len(r)))
    return [w for row in rows for w in sorted(row, key=lambda z: (z['bbox'][0], z['bbox'][1], z['id']))]

def _gold_entities(data):
    words = data['text']['word']
    out = []
    for e in data.get('entities', []):
        ids = [int(i) for i in e['word_ids']]
        out.append({'label_key': f"{e['entity_type']}|{e['semantic_role']}", 'bbox': union_box([clean_box(words[i]['wordbox']) for i in ids]), 'text': e.get('text', ''), 'word_ids': ids, 'word_boxes': [clean_box(words[i]['wordbox']) for i in ids]})
    return out
