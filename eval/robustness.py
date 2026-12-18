# -*- coding: utf-8 -*-
"""Оценка устойчивости к зашумлённым сканам, JPEG-сжатию, размытию, поворотам («со звёздочкой»).

Берёт сканированную страницу примера (19_audit_7743380443.pdf) с эталонной разметкой,
строит искажённые варианты и прогоняет их через pii_images.process_image.
Запуск: python eval/robustness.py --example <example/public> [--out results.txt]
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import metric  # noqa: E402
import pii_images  # noqa: E402


def _eval_image(ents, gold_entities, w, h, loose=False):
    """loose=True — сопоставление по типу без IoU (для повёрнутого/скошенного изображения,
    где координаты законно находятся в системе искажённого изображения)."""
    gold_by = metric.group_bbox(gold_entities, w, h)
    pred_by = metric.group_bbox(ents, w, h)
    acc = metric.Accumulator()
    if loose:
        acc.add_doc("page", gold_by, pred_by, lambda a, b: 1.0)
    else:
        acc.add_doc("page", gold_by, pred_by, lambda a, b: metric.iou_bbox(a["bbox"], b["bbox"]))
    s = acc.summary()
    totals = {"tp": 0, "fp": 0, "fn": 0}
    for c, m in s["per_class"].items():
        totals["tp"] += m["tp"]; totals["fp"] += m["fp"]; totals["fn"] += m["fn"]
    return totals, s["Q"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--example", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--pdf", default="19_audit_7743380443.pdf")
    a = ap.parse_args()

    import pdfplumber
    from PIL import Image, ImageFilter, ImageEnhance, ImageOps

    pdf_path = os.path.join(a.example, "input", "imgs", a.pdf)
    gold = {}
    with open(os.path.join(a.example, "labels", "imgs_labels.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                gold[(d["id"], d.get("page", 0))] = d
    doc_id = os.path.splitext(a.pdf)[0]
    g = gold[(doc_id, 0)]
    W, H = g.get("width"), g.get("height")

    with pdfplumber.open(pdf_path) as pdf:
        base = pdf.pages[0].to_image(resolution=150).original.convert("RGB")

    variants = {"clean": base}
    buf = io.BytesIO(); base.save(buf, format="JPEG", quality=35); buf.seek(0)
    variants["jpeg_q35"] = Image.open(buf).convert("RGB").copy()
    noise = Image.effect_noise(base.size, 22).convert("RGB")
    variants["noise_15%"] = Image.blend(base, noise, 0.15)
    variants["blur_r1.2"] = base.filter(ImageFilter.GaussianBlur(1.2))
    variants["low_contrast_0.45"] = ImageEnhance.Contrast(base).enhance(0.45)
    d = base.resize((int(W * 0.6), int(H * 0.6)), Image.BILINEAR)
    variants["downscale_60%"] = d.resize((W, H), Image.BILINEAR)
    variants["rot90"] = base.rotate(90, expand=True)
    variants["rot180"] = base.rotate(180, expand=True)
    variants["rot270"] = base.rotate(270, expand=True)
    variants["skew_3deg"] = base.rotate(3, expand=True, fillcolor=(255, 255, 255))

    lines_out = []
    header = f"{'Вариант':22s} {'сущн.':>6s} {'TP':>4s} {'FP':>4s} {'FN':>4s} {'Q_img':>7s}"
    lines_out.append(header)
    print(header)
    tmpdir = tempfile.mkdtemp(prefix="pii_rob_")
    for name, img in variants.items():
        path = os.path.join(tmpdir, name + ".png")
        img.save(path)
        pages = pii_images.process_image(path)
        ents = pages[0][1] if pages else []
        # Для поворотов 90/180/270 автоповорот возвращает исходную ориентацию — сравниваем по IoU.
        # Для скошенного изображения координаты в системе искажённого кадра — сравниваем по типам.
        loose = name.startswith("skew")
        totals, q = _eval_image(ents, g["entities"], W, H, loose=loose)
        row = f"{name:22s} {len(ents):6d} {totals['tp']:4d} {totals['fp']:4d} {totals['fn']:4d} {q:7.3f}"
        if loose:
            row += "  (по типам, без IoU)"
        lines_out.append(row)
        print(row)
    text = "\n".join(lines_out) + "\n"
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text)


if __name__ == "__main__":
    main()
