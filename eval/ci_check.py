# -*- coding: utf-8 -*-
"""CI-проверка качества и формата на тестовых фикстурах.

Запуск (после работы predict.py):
    python eval/ci_check.py --example tests/example --out out --png-case tests/png_case --png-out out_png
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metric  # noqa: E402
import validate  # noqa: E402
import fix_labels  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--example", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--png-case", default=None)
    ap.add_argument("--png-out", default=None)
    a = ap.parse_args()

    ok = True
    # 1) формат text_pred.jsonl / img_pred.jsonl на example
    inp = os.path.join(a.example, "input")
    rt = validate.validate_text(os.path.join(inp, "text_input.jsonl"), os.path.join(a.out, "text_pred.jsonl"))
    ri = validate.validate_img(inp, os.path.join(a.out, "img_pred.jsonl"))
    print("FORMAT text:", json.dumps({k: rt[k] for k in ("n_errors", "docs", "entities", "missing")}, ensure_ascii=False))
    print("FORMAT img :", json.dumps({k: ri[k] for k in ("n_errors", "pages", "entities")}, ensure_ascii=False))
    if rt["n_errors"] or rt["docs"] != 100 or rt["entities"] < 350:
        ok = False
    if ri["n_errors"] or ri["pages"] != 2:
        ok = False

    # 2) метрика на исправленной разметке
    fixed = os.path.join(a.out, "fixed_labels.jsonl")
    fix_labels.main(a.example, fixed)
    res = metric.evaluate(
        os.path.join(inp, "text_input.jsonl"),
        fixed,
        os.path.join(a.out, "text_pred.jsonl"),
        os.path.join(a.example, "labels", "imgs_labels.jsonl"),
        os.path.join(a.out, "img_pred.jsonl"),
        verbose=True,
    )
    print(json.dumps({"score": res["score"], "Q_text": res["Q_text"], "Q_img": res["Q_img"]}, ensure_ascii=False))
    if res["Q_text"] < 0.99 or res["Q_img"] < 0.70 or res["score"] < 0.90:
        ok = False

    # 3) PNG-кейс (OCR изображения): формат и непустые предсказания
    if a.png_case and a.png_out:
        pinp = os.path.join(a.png_case, "input")
        rpt = validate.validate_text(os.path.join(pinp, "text_input.jsonl"), os.path.join(a.png_out, "text_pred.jsonl"))
        rpi = validate.validate_img(pinp, os.path.join(a.png_out, "img_pred.jsonl"))
        ents_png = rpi["entities"]
        print("PNG case:", json.dumps({"text_entities": rpt["entities"], "img_entities": ents_png,
                                      "errors": rpt["n_errors"] + rpi["n_errors"]}, ensure_ascii=False))
        if rpt["n_errors"] or rpi["n_errors"] or rpt["entities"] < 3 or ents_png < 5:
            ok = False

    print("CI_CHECK:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
