# -*- coding: utf-8 -*-
"""Решение кейса «Детекция чувствительной информации (ПДн) в текстах и изображениях документов».

Запуск (как при оценке):
    python predict.py --input /data/input --output /data/output

Вход:
    <input>/text_input.jsonl     — тексты ({"id", "text"})
    <input>/images/ (или imgs/)  — PDF/PNG/JPEG
Выход:
    <output>/text_pred.jsonl
    <output>/img_pred.jsonl

Имена функций predict_text(text) и pdf_page_count(path) совместимы с baseline.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from pii_rules import detect_text  # noqa: E402

CONFIDENCE = 0.5
TEXT_IN_NAMES = ("text_input.jsonl",)
IMAGE_DIR_NAMES = ("images", "imgs")


def predict_text(text):
    """Все найденные сущности ПДн в тексте.

    Возвращает список словарей:
        {"start": int, "end": int, "type": str, "category": str, "confidence": float}
    Имя и сигнатура функции совместимы с baseline (predict_text(text)).
    """
    if not text:
        return []
    try:
        ents = detect_text(text)
    except Exception:
        return []
    return [e for e in ents if e.get("confidence", 0.0) >= CONFIDENCE]


def pdf_page_count(path):
    """Число страниц PDF (имя совместимо с baseline)."""
    try:
        import pdfplumber
        with pdfplumber.open(path) as pdf:
            return len(pdf.pages)
    except Exception:
        return 1


def run_text(text_in_path, text_out_path):
    n = 0
    with open(text_in_path, encoding="utf-8") as f, open(text_out_path, "w", encoding="utf-8") as out:
        for line in f:
            if not line.strip():
                continue
            try:
                doc = json.loads(line)
            except Exception:
                continue
            text = doc.get("text") or ""
            if not isinstance(text, str):
                text = str(text)
            ents = predict_text(text)
            out.write(json.dumps({"id": doc.get("id"), "entities": ents}, ensure_ascii=False) + "\n")
            n += 1
    return n


def run_images(images_dir, img_out_path):
    from pii_images import process_images_dir
    rows = process_images_dir(images_dir)
    with open(img_out_path, "w", encoding="utf-8") as out:
        for r in rows:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def main():
    ap = argparse.ArgumentParser(description="Детекция ПДн в текстах, PDF и изображениях")
    ap.add_argument("--input", required=True, help="каталог с text_input.jsonl и images/")
    ap.add_argument("--output", required=True, help="каталог для text_pred.jsonl и img_pred.jsonl")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.output, exist_ok=True)

    # --- текст ---
    text_in = None
    for name in TEXT_IN_NAMES:
        p = os.path.join(args.input, name)
        if os.path.exists(p):
            text_in = p
            break
    text_out = os.path.join(args.output, "text_pred.jsonl")
    if text_in and os.path.exists(text_in):
        n_txt = run_text(text_in, text_out)
    else:
        open(text_out, "w", encoding="utf-8").close()
        n_txt = 0

    # --- изображения / PDF ---
    img_dir = None
    for name in IMAGE_DIR_NAMES:
        p = os.path.join(args.input, name)
        if os.path.isdir(p):
            img_dir = p
            break
    img_out = os.path.join(args.output, "img_pred.jsonl")
    if img_dir:
        n_img = run_images(img_dir, img_out)
    else:
        open(img_out, "w", encoding="utf-8").close()
        n_img = 0

    print(f"[predict] text docs: {n_txt}, image pages: {n_img}, elapsed: {time.time() - t0:.2f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
