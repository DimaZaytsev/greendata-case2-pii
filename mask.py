# -*- coding: utf-8 -*-
"""Дополнительно («со звёздочкой»): маскирование найденных фрагментов ПДн.

Запуск:
    python mask.py --input /path/to/input --output /path/to/masked_output [--mask-char *]

Результат:
    <output>/text_masked.jsonl        — {"id", "masked_text"} (длина текста сохраняется)
    <output>/masked_images/<id>_p<N>.png — страницы PDF/изображения с закрашенными рамками ПДн
    <output>/mask_report.json         — сколько сущностей и символов замаскировано
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import predict  # noqa: E402


def mask_text(text: str, mask_char: str = "*") -> tuple[str, int]:
    ents = predict.predict_text(text)
    chars = list(text)
    covered = 0
    for e in ents:
        s, en = e["start"], e["end"]
        for i in range(max(0, s), min(len(chars), en)):
            if chars[i] not in "\r\n":
                chars[i] = mask_char
                covered += 1
    return "".join(chars), covered


def _mask_pages():
    """Обходит images/ (или imgs/) и рисует поверх рамок ПДн непрозрачные прямоугольники."""
    from PIL import ImageDraw
    from pii_images import process_images_dir, _render_page
    import pdfplumber

    return ImageDraw, process_images_dir, _render_page, pdfplumber


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--mask-char", default="*")
    a = ap.parse_args()
    os.makedirs(a.output, exist_ok=True)
    img_out = os.path.join(a.output, "masked_images")
    os.makedirs(img_out, exist_ok=True)
    report = {"text_docs": 0, "text_entities_masked": 0, "text_chars_masked": 0, "image_pages": 0, "image_entities_masked": 0}

    # --- текст ---
    text_in = os.path.join(a.input, "text_input.jsonl")
    if os.path.exists(text_in):
        with open(text_in, encoding="utf-8") as f, open(os.path.join(a.output, "text_masked.jsonl"), "w", encoding="utf-8") as out:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                text = d.get("text") or ""
                masked, cov = mask_text(text, a.mask_char)
                out.write(json.dumps({"id": d.get("id"), "masked_text": masked}, ensure_ascii=False) + "\n")
                report["text_docs"] += 1
                report["text_chars_masked"] += cov
                report["text_entities_masked"] += len(predict.predict_text(text))

    # --- изображения/PDF ---
    img_dir = None
    for name in ("images", "imgs"):
        p = os.path.join(a.input, name)
        if os.path.isdir(p):
            img_dir = p
            break
    if img_dir:
        ImageDraw, process_images_dir, _render_page, pdfplumber = _mask_pages()
        rows = process_images_dir(img_dir)
        by_doc = {}
        for r in rows:
            by_doc.setdefault(r["id"], {})[r["page"]] = r["entities"]
        from PIL import Image
        for name in sorted(os.listdir(img_dir)):
            path = os.path.join(img_dir, name)
            if not os.path.isfile(path):
                continue
            doc_id, ext = os.path.splitext(name)
            ext = ext.lower()
            pages = by_doc.get(doc_id, {})
            if ext == ".pdf":
                with pdfplumber.open(path) as pdf:
                    for pno, page in enumerate(pdf.pages):
                        img = _render_page(page, resolution=150).copy()
                        draw = ImageDraw.Draw(img)
                        for e in pages.get(pno, []):
                            draw.rectangle(e["bbox"], fill=(0, 0, 0))
                            report["image_entities_masked"] += 1
                        img.save(os.path.join(img_out, f"{doc_id}_p{pno}.png"))
                        report["image_pages"] += 1
            elif ext in (".png", ".jpg", ".jpeg"):
                img = Image.open(path)
                if img.mode != "RGB":
                    img = img.convert("RGB")
                img = img.copy()
                draw = ImageDraw.Draw(img)
                for e in pages.get(0, []):
                    draw.rectangle(e["bbox"], fill=(0, 0, 0))
                    report["image_entities_masked"] += 1
                img.save(os.path.join(img_out, f"{doc_id}_p0.png"))
                report["image_pages"] += 1

    with open(os.path.join(a.output, "mask_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
