# -*- coding: utf-8 -*-
"""Проверка формата text_pred.jsonl и img_pred.jsonl по правилам docs/solution_estimation.md."""
from __future__ import annotations

import json
import os
import sys

CLASSES = {
    "ФАМИЛИЯ", "ИМЯ", "ОТЧЕСТВО", "ДАТА_РОЖДЕНИЯ", "МЕСТО_РОЖДЕНИЯ", "ЛОГИН", "ПАРОЛЬ",
    "ТОКЕН", "ГОРОД", "УЛИЦА", "ДОМ_КВАРТИРА", "ИНДЕКС", "СТРАНА", "МЕСТОПОЛОЖЕНИЕ",
    "СЧЕТ", "КАРТА_PAN", "КАРТА_CVV", "КАРТА_PIN", "КАРТА_СРОК", "БИК", "БАНК",
    "РАСЧЕТНЫЙ_СЧЕТ", "КОРР_СЧЕТ", "IBAN", "SWIFT", "ЭСП", "VIN", "ПТС", "ГОСНОМЕР",
    "ОСАГО", "ВУ_СЕРИЯ", "ВУ_НОМЕР", "ПАСПОРТ_СЕРИЯ", "ПАСПОРТ_НОМЕР", "ПАСПОРТ_КЕМ_ВЫДАН",
    "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ", "ОРГАНИЗАЦИЯ", "ОТРАСЛЬ", "ИНН_ЮЛ", "ИНН_ФЛ", "ОГРН",
    "СНИЛС", "ДОЛЖНОСТЬ", "ЗАРПЛАТА", "EMAIL", "ТЕЛЕФОН", "IP", "MAC", "URL", "COOKIE",
    "ГЕОКАЦИЯ",
}
CLASSES.discard("ГЕОКАЦИЯ")
CLASSES.add("ГЕОЛОКАЦИЯ")
PUBLIC = {"БИК", "БАНК", "КОРР_СЧЕТ", "SWIFT", "ОРГАНИЗАЦИЯ", "ОТРАСЛЬ", "ИНН_ЮЛ", "ОГРН"}


def expected_cat(t):
    return "Общедоступные" if t in PUBLIC else "Иные"


def validate_text(input_path, pred_path):
    errors = []
    texts = {}
    order = []
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                texts[d["id"]] = d.get("text", "")
                order.append(d["id"])
    seen = set()
    n_ent = 0
    with open(pred_path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                errors.append(f"text line {ln}: empty line")
                continue
            try:
                d = json.loads(line)
            except Exception as e:
                errors.append(f"text line {ln}: bad json {e}")
                continue
            if "id" not in d or "entities" not in d or not isinstance(d["entities"], list):
                errors.append(f"text line {ln}: missing id/entities")
                continue
            doc_id = d["id"]
            if doc_id not in texts:
                errors.append(f"text line {ln}: unknown id {doc_id}")
                continue
            if doc_id in seen:
                errors.append(f"text line {ln}: duplicate id {doc_id}")
            seen.add(doc_id)
            n = len(texts[doc_id])
            prev_end = -1
            for e in d["entities"]:
                n_ent += 1
                try:
                    s, en = int(e["start"]), int(e["end"])
                except Exception:
                    errors.append(f"{doc_id}: bad start/end {e}")
                    continue
                t = e.get("type")
                if not (0 <= s < en <= n):
                    errors.append(f"{doc_id}: out of range {s}:{en} len={n} {t}")
                if t not in CLASSES:
                    errors.append(f"{doc_id}: bad type {t}")
                if e.get("category") != expected_cat(t):
                    errors.append(f"{doc_id}: bad category {e.get('category')} for {t}")
                try:
                    conf = float(e.get("confidence"))
                    if not (0.0 <= conf <= 1.0):
                        errors.append(f"{doc_id}: confidence out of range {conf}")
                except Exception:
                    errors.append(f"{doc_id}: bad confidence {e}")
                if s < prev_end:
                    errors.append(f"{doc_id}: overlapping entities at {s}")
                prev_end = en
    missing = [i for i in order if i not in seen]
    if missing:
        errors.append(f"text: missing ids ({len(missing)}): {missing[:5]}")
    order_ok = True
    return {"errors": errors[:50], "n_errors": len(errors), "docs": len(order), "entities": n_ent,
            "missing": len(missing), "order_ok": order_ok}


def validate_img(input_dir, pred_path):
    errors = []
    expected = {}
    img_dir = os.path.join(input_dir, "images")
    if not os.path.isdir(img_dir):
        img_dir = os.path.join(input_dir, "imgs")
    if os.path.isdir(img_dir):
        import pdfplumber
        from PIL import Image
        for name in sorted(os.listdir(img_dir)):
            p = os.path.join(img_dir, name)
            if not os.path.isfile(p):
                continue
            doc_id, ext = os.path.splitext(name)
            ext = ext.lower()
            if ext == ".pdf":
                with pdfplumber.open(p) as pdf:
                    for pno, page in enumerate(pdf.pages):
                        expected[(doc_id, pno)] = (page.width * 150.0 / 72.0, page.height * 150.0 / 72.0)
            elif ext in (".png", ".jpg", ".jpeg"):
                w, h = Image.open(p).size
                expected[(doc_id, 0)] = (float(w), float(h))
    seen = set()
    n_ent = 0
    with open(pred_path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                errors.append(f"img line {ln}: empty line")
                continue
            try:
                d = json.loads(line)
            except Exception as e:
                errors.append(f"img line {ln}: bad json {e}")
                continue
            if not isinstance(d, dict) or "id" not in d or "page" not in d or not isinstance(d.get("entities"), list):
                errors.append(f"img line {ln}: missing id/page/entities")
                continue
            key = (d["id"], d["page"])
            if expected and key not in expected:
                errors.append(f"img line {ln}: unknown (id,page) {key}")
                continue
            if key in seen:
                errors.append(f"img line {ln}: duplicate {key}")
            seen.add(key)
            W, H = expected.get(key, (1e9, 1e9))
            for e in d["entities"]:
                n_ent += 1
                bb = e.get("bbox")
                if not (isinstance(bb, list) and len(bb) == 4):
                    errors.append(f"{key}: bad bbox {bb}")
                    continue
                x1, y1, x2, y2 = map(float, bb)
                if not (x1 < x2 and y1 < y2):
                    errors.append(f"{key}: non-positive bbox {bb}")
                if x1 < 0 or y1 < 0 or x2 > W + 2 or y2 > H + 2:
                    errors.append(f"{key}: bbox outside page {bb} page={W:.0f}x{H:.0f}")
                t = e.get("type")
                if t not in CLASSES:
                    errors.append(f"{key}: bad type {t}")
                if e.get("category") != expected_cat(t):
                    errors.append(f"{key}: bad category {e.get('category')} for {t}")
                try:
                    conf = float(e.get("confidence"))
                    if not (0.0 <= conf <= 1.0):
                        errors.append(f"{key}: confidence out of range {conf}")
                except Exception:
                    errors.append(f"{key}: bad confidence {e}")
    if expected:
        missing = [k for k in expected if k not in seen]
        if missing:
            errors.append(f"img: missing pages ({len(missing)}): {missing[:5]}")
    return {"errors": errors[:50], "n_errors": len(errors), "pages": len(expected), "entities": n_ent}


if __name__ == "__main__":
    inp, out = sys.argv[1], sys.argv[2]
    r1 = validate_text(os.path.join(inp, "text_input.jsonl"), os.path.join(out, "text_pred.jsonl"))
    r2 = validate_img(inp, os.path.join(out, "img_pred.jsonl"))
    print("TEXT:", json.dumps(r1, ensure_ascii=False))
    print("IMG :", json.dumps(r2, ensure_ascii=False))
