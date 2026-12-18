# -*- coding: utf-8 -*-
"""Анализ разметки: распределение классов, дисбаланс, документы без сущностей.

Запуск: python eval/data_analysis.py --input <input_dir> --labels <text_labels.jsonl> [--img-labels ...]
"""
from __future__ import annotations

import argparse
import collections
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--img-labels", default=None)
    a = ap.parse_args()

    texts = {}
    with open(os.path.join(a.input, "text_input.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                texts[d["id"]] = d.get("text", "")
    labels = {}
    with open(a.labels, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                labels[d["id"]] = d.get("entities", [])

    lens = [len(t) for t in texts.values()]
    ent_per_doc = [len(v) for v in labels.values()]
    by_cls = collections.Counter()
    by_cat = collections.Counter()
    for ents in labels.values():
        for e in ents:
            by_cls[e["type"]] += 1
            by_cat[e.get("category", "?")] += 1
    print("=== TEXT ===")
    print(f"documents: {len(texts)}")
    print(f"chars per doc: min={min(lens)} mean={sum(lens)/len(lens):.0f} median={sorted(lens)[len(lens)//2]} max={max(lens)}")
    print(f"entities: {sum(ent_per_doc)}; per doc: min={min(ent_per_doc)} mean={sum(ent_per_doc)/len(ent_per_doc):.2f} max={max(ent_per_doc)}")
    print(f"docs with 0 entities: {sum(1 for x in ent_per_doc if x == 0)} ({100*sum(1 for x in ent_per_doc if x == 0)/len(ent_per_doc):.1f}%)")
    print(f"classes present: {len(by_cls)}")
    print("by category:", dict(by_cat))
    print("class counts (desc):")
    print("  " + ", ".join(f"{k}={v}" for k, v in by_cls.most_common()))
    cnts = list(by_cls.values())
    print(f"imbalance: max={max(cnts)}, min={min(cnts)}, max/min={max(cnts)/max(1,min(cnts)):.0f}, median={sorted(cnts)[len(cnts)//2]}")
    rare = [k for k, v in by_cls.items() if v <= 3]
    print(f"rare classes (<=3 examples): {len(rare)}: {', '.join(rare)}")
    print(f"classes with 1 example: {sum(1 for v in cnts if v == 1)}")
    # text types by doc genre heuristics
    print()
    print("=== IMAGES ===")
    if a.img_labels:
        with open(a.img_labels, encoding="utf-8") as f:
            labs = [json.loads(l) for l in f if l.strip()]
        ib = collections.Counter()
        for d in labs:
            for e in d.get("entities", []):
                ib[e["type"]] += 1
        print(f"pages: {len(labs)}; entities: {sum(ib.values())}; classes: {len(ib)}")
        print("class counts:", ", ".join(f"{k}={v}" for k, v in ib.most_common()))


if __name__ == "__main__":
    main()
