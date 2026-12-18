# -*- coding: utf-8 -*-
"""Локальная реализация метрики из docs/solution_estimation.md.

Score = 0.7 * Q_text + 0.3 * Q_img
Q = среднее по классам (присутствуют в эталоне или предсказаниях) от Q_c
Q_c = F1_c * mean_IoU_c,  IoU >= 0.5, сопоставление один-к-одному
(максимум числа пар, при равенстве — максимум суммы IoU).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

IOU_THRESHOLD = 0.5


# ---------- IoU ----------
def iou_span(a, b):
    """a, b: (start, end)"""
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    if inter <= 0:
        return 0.0
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def iou_bbox(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def best_matching(gold, pred, iou_fn):
    """Точное сопоставление один-к-одному для одного (документ, класс).
    gold/pred: списки объектов с ключом 'span'/'bbox'.
    Возвращает (пары [(gi, pi, iou)], tp, fn, fp, sum_iou)."""
    if not gold or not pred:
        return [], 0, len(gold), len(pred), 0.0
    # матрица IoU
    mat = [[iou_fn(gold[i], pred[j]) for j in range(len(pred))] for i in range(len(gold))]
    # для небольших размеров — точный поиск; иначе жадный по IoU
    if len(gold) <= 12 and len(pred) <= 12:
        from functools import lru_cache

        @lru_cache(maxsize=None)
        def solve(gi, used_mask):
            if gi == len(gold):
                return (0, 0.0, ())
            best = solve(gi + 1, used_mask)  # пропустить эталон
            for pj in range(len(pred)):
                if used_mask & (1 << pj):
                    continue
                v = mat[gi][pj]
                if v >= IOU_THRESHOLD:
                    cnt, s, pairs = solve(gi + 1, used_mask | (1 << pj))
                    cand = (cnt + 1, s + v, pairs + ((gi, pj, v),))
                    if (cand[0], cand[1]) > (best[0], best[1]):
                        best = cand
            return best

        cnt, s, pairs = solve(0, 0)
        pairs = list(pairs)
    else:
        cand = sorted(
            ((mat[i][j], i, j) for i in range(len(gold)) for j in range(len(pred)) if mat[i][j] >= IOU_THRESHOLD),
            key=lambda x: -x[0],
        )
        ug, up, pairs = set(), set(), []
        for v, i, j in cand:
            if i in ug or j in up:
                continue
            ug.add(i)
            up.add(j)
            pairs.append((i, j, v))
        cnt = len(pairs)
        s = sum(p[2] for p in pairs)
    tp = cnt
    fn = len(gold) - tp
    fp = len(pred) - tp
    return pairs, tp, fn, fp, s


class Accumulator:
    def __init__(self):
        self.tp = defaultdict(int)
        self.fp = defaultdict(int)
        self.fn = defaultdict(int)
        self.iou_sum = defaultdict(float)
        self.docs = defaultdict(lambda: {"tp": defaultdict(int), "fp": defaultdict(int), "fn": defaultdict(int)})

    def add_doc(self, key, gold_by_cls, pred_by_cls, iou_fn):
        classes = set(gold_by_cls) | set(pred_by_cls)
        for cls in classes:
            g = gold_by_cls.get(cls, [])
            p = pred_by_cls.get(cls, [])
            pairs, tp, fn, fp, s = best_matching(g, p, iou_fn)
            self.tp[cls] += tp
            self.fn[cls] += fn
            self.fp[cls] += fp
            self.iou_sum[cls] += s
            self.docs[key]["tp"][cls] += tp
            self.docs[key]["fp"][cls] += fp
            self.docs[key]["fn"][cls] += fn

    def summary(self):
        classes = set(self.tp) | set(self.fp) | set(self.fn)
        per_class = {}
        qs = []
        for c in sorted(classes):
            tp, fp, fn = self.tp[c], self.fp[c], self.fn[c]
            f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            miou = self.iou_sum[c] / tp if tp else 0.0
            q = f1 * miou
            per_class[c] = {"tp": tp, "fp": fp, "fn": fn, "f1": round(f1, 4), "miou": round(miou, 4), "q": round(q, 4)}
            if tp + fp + fn > 0:
                qs.append(q)
        Q = sum(qs) / len(qs) if qs else 0.0
        return {"Q": round(Q, 4), "n_classes": len(qs), "per_class": per_class}


# ---------- Загрузка предсказаний ----------
def load_text_pred(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            out.setdefault(d.get("id"), d.get("entities", []))
    return out


def load_img_pred(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            key = (d.get("id"), d.get("page", 0))
            if key not in out:
                out[key] = d.get("entities", [])
    return out


def group_text(entities, text_len, valid_types=None):
    """Список сущностей -> dict cls -> [{'span': (s,e)}, ...] с проверкой границ."""
    by = defaultdict(list)
    for e in entities or []:
        try:
            s, en = int(e["start"]), int(e["end"])
        except Exception:
            continue
        if s < 0 or en > text_len or s >= en:
            continue
        t = e.get("type")
        if valid_types is not None and t not in valid_types:
            continue
        by[t].append({"span": (s, en)})
    return by


def group_bbox(entities, width=None, height=None, valid_types=None):
    by = defaultdict(list)
    for e in entities or []:
        bb = e.get("bbox")
        if not isinstance(bb, (list, tuple)) or len(bb) != 4:
            continue
        x1, y1, x2, y2 = map(float, bb)
        if width and height:
            x1 = min(max(x1, 0.0), width)
            x2 = min(max(x2, 0.0), width)
            y1 = min(max(y1, 0.0), height)
            y2 = min(max(y2, 0.0), height)
        if not (x1 < x2 and y1 < y2):
            continue
        t = e.get("type")
        if valid_types is not None and t not in valid_types:
            continue
        by[t].append({"bbox": (x1, y1, x2, y2)})
    return by


def evaluate(text_input_path, text_gold_path, text_pred_path,
             img_gold_path=None, img_pred_path=None, valid_types=None,
             page_sizes=None, verbose=False):
    """Полная оценка. page_sizes: {(id, page): (w,h)} для обрезки bbox."""
    acc_t = Accumulator()
    texts = {}
    with open(text_input_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                texts[d["id"]] = d["text"]
    gold_t = {}
    with open(text_gold_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                gold_t[d["id"]] = d.get("entities", [])
    pred_t = load_text_pred(text_pred_path) if text_pred_path else {}
    for doc_id, text in texts.items():
        g = group_text(gold_t.get(doc_id, []), len(text), valid_types)
        p = group_text(pred_t.get(doc_id, []), len(text), valid_types)
        acc_t.add_doc(doc_id, g, p, lambda a, b: iou_span(a["span"], b["span"]))
    res_t = acc_t.summary()

    res_i = {"Q": 0.0, "n_classes": 0, "per_class": {}}
    if img_gold_path and img_pred_path:
        acc_i = Accumulator()
        gold_i = {}
        with open(img_gold_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    gold_i[(d["id"], d.get("page", 0))] = d
        pred_i = load_img_pred(img_pred_path)
        keys = set(gold_i) | set(pred_i)
        for key in sorted(keys):
            gd = gold_i.get(key, {})
            w = gd.get("width")
            h = gd.get("height")
            if page_sizes and key in page_sizes:
                w, h = page_sizes[key]
            g = group_bbox(gd.get("entities", []), w, h, valid_types)
            p = group_bbox(pred_i.get(key, []), w, h, valid_types)
            acc_i.add_doc(key, g, p, lambda a, b: iou_bbox(a["bbox"], b["bbox"]))
        res_i = acc_i.summary()

    score = 0.7 * res_t["Q"] + 0.3 * res_i["Q"]
    out = {"score": round(score, 4), "Q_text": res_t["Q"], "Q_img": res_i["Q"],
           "text": res_t, "img": res_i}
    if verbose:
        print(f"Score={out['score']:.4f}  Q_text={out['Q_text']:.4f}  Q_img={out['Q_img']:.4f}")
    return out


if __name__ == "__main__":
    # CLI: metric.py --input DIR --text-gold FILE --text-pred FILE [--img-gold FILE --img-pred FILE]
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="каталог input с text_input.jsonl")
    ap.add_argument("--text-gold", required=True)
    ap.add_argument("--text-pred", required=True)
    ap.add_argument("--img-gold")
    ap.add_argument("--img-pred")
    ap.add_argument("--per-class", action="store_true")
    a = ap.parse_args()
    res = evaluate(
        f"{a.input}/text_input.jsonl", a.text_gold, a.text_pred,
        a.img_gold, a.img_pred, verbose=True,
    )
    if a.per_class:
        for mod in ("text", "img"):
            print(f"\n--- {mod}: Q={res[mod]['Q']:.4f} ({res[mod]['n_classes']} классов) ---")
            for c, m in sorted(res[mod]["per_class"].items(), key=lambda kv: kv[1]["q"]):
                print(f"  {c:22s} TP={m['tp']:3d} FP={m['fp']:3d} FN={m['fn']:3d} F1={m['f1']:.3f} IoU={m['miou']:.3f} Q={m['q']:.3f}")
            print(f"- {mod}: TP={sum(m['tp'] for m in res[mod]['per_class'].values())} FP={sum(m['fp'] for m in res[mod]['per_class'].values())} FN={sum(m['fn'] for m in res[mod]['per_class'].values())}")
