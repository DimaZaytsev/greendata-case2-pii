# -*- coding: utf-8 -*-
"""Извлечение ПДн из PDF и изображений (PNG/JPEG).

- PDF с текстовым слоем: pdfplumber (MIT) / pdfminer.six (MIT) — слова с координатами
  в пунктах (начало координат слева сверху) переводятся в пиксели 150 DPI (× 150/72).
- PDF без текстового слоя (сканы) и растровые изображения: рендер pdfplumber/pypdfium2
  (Apache-2.0/BSD-3) в 150 DPI + Tesseract OCR (Apache-2.0, rus+eng).
- Текст каждой строки прогоняется через тот же правиловый детектор pii_rules,
  найденные сущности отображаются на объединение рамок слов строки.

Лицензии всех зависимостей — permissive (MIT / Apache-2.0 / BSD-3-Clause / Apache-2.0 Tesseract).
"""
from __future__ import annotations

import os
import re
import shutil

from pii_rules import detect_text

SCALE_150 = 150.0 / 72.0
OCR_LANG = os.environ.get("PII_OCR_LANG", "rus+eng")
OCR_PAD = float(os.environ.get("PII_OCR_PAD", "0.35"))


# ----------------------------------------------------------------------------
# Настройка Tesseract (локально и в Docker)
# ----------------------------------------------------------------------------
def _configure_tesseract():
    try:
        import pytesseract
    except Exception:
        return None
    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd and os.path.exists(env_cmd):
        pytesseract.pytesseract.tesseract_cmd = env_cmd
    elif not shutil.which("tesseract"):
        for cand in (
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
            os.path.expandvars(r"%LOCALAPPDATA%\Tesseract-OCR\tesseract.exe"),
        ):
            if os.path.exists(cand):
                pytesseract.pytesseract.tesseract_cmd = cand
                break
    # локальная папка tessdata рядом с решением (если есть и не задана переменная)
    if not os.environ.get("TESSDATA_PREFIX"):
        here = os.path.dirname(os.path.abspath(__file__))
        for cand in (
            os.path.join(here, "tessdata"),
            os.path.join(here, "dev", "tools", "tessdata"),
            os.path.join(here, "..", "tessdata"),
        ):
            if os.path.isdir(cand) and os.path.exists(os.path.join(cand, "rus.traineddata")):
                os.environ["TESSDATA_PREFIX"] = os.path.abspath(cand)
                break
    return pytesseract


# ----------------------------------------------------------------------------
# Линии -> сущности
# ----------------------------------------------------------------------------
_LEGAL_FORM_RE = re.compile(
    r"^(?:Акционерное\s+общество|Общество\s+с\s+ограниченной\s+ответственностью|Публичное\s+акционерное\s+общество|"
    r"Закрытое\s+акционерное\s+общество|Открытое\s+акционерное\s+общество|Публичного\s+акционерного\s+общества|"
    r"Акционерному\s+обществу|Обществу\s+с\s+ограниченной\s+ответственностью)\s*$",
    re.IGNORECASE,
)
_UNCLOSED_ORG_RE = re.compile(
    r"(?:Общество\s+с\s+ограниченной\s+ответственностью|Акционерное\s+общество|Публичное\s+акционерное\s+общество|"
    r"Публичного\s+акционерного\s+общества|Закрытое\s+акционерное\s+общество|Открытое\s+акционерное\s+общество|"
    r"ООО|ОАО|ЗАО|ПАО|АО|ФГУП|ГУП|МУП|НКО|АНО)\s*«[^»]*$",
    re.IGNORECASE,
)


def _line_extras(text, prev_text, prev_unclosed_org, cur_unclosed_org):
    """Дополнительные сущности для построчных документов (PDF/OCR)."""
    extra = []  # (start, end, cls, conf)
    stripped = text.strip()
    if not stripped:
        return extra
    ls = len(text) - len(text.lstrip())
    le = len(text.rstrip())

    def whole(cls, conf=0.9):
        extra.append((ls, le, cls, conf))

    core = stripped.rstrip(",.;:«» ").lstrip("« ")
    prev_ctx = prev_text if isinstance(prev_text, str) else " ".join(prev_text)
    prev_lines = [prev_text] if isinstance(prev_text, str) else list(prev_text)
    if re.fullmatch(r"\d{6}", stripped):
        whole("ИНДЕКС", 0.9)
    elif re.fullmatch(r"«[^»]{2,90}»", stripped) and any(_LEGAL_FORM_RE.match(p.strip()) for p in prev_lines[-2:]):
        whole("ОРГАНИЗАЦИЯ", 0.9)
    elif _LEGAL_FORM_RE.match(stripped):
        whole("ОРГАНИЗАЦИЯ", 0.9)
    elif re.search(r"муниципальн\w*\s+округ", stripped, re.IGNORECASE):
        whole("МЕСТОПОЛОЖЕНИЕ", 0.85)
    elif re.fullmatch(r"[А-ЯЁ][а-яё\-]+", core) and re.search(r"муниципальн\w*\s+округ", prev_ctx, re.IGNORECASE):
        whole("МЕСТОПОЛОЖЕНИЕ", 0.8)
    if prev_unclosed_org:
        m = re.match(r"^[^«»]{1,90}»", text)
        if m:
            extra.append((ls, ls + m.end(), "ОРГАНИЗАЦИЯ", 0.88))
    return extra


def _entities_from_lines(lines):
    """lines: список (text, words), words = [(ws, we, x0, y0, x1, y1), ...].
    Возвращает список сущностей с bbox в координатах страницы."""
    out = []
    recent_texts = []  # последние 2 строки (для контекстных эвристик вёрстки)
    prev_unclosed_org = False
    for text, words in lines:
        if not text or not text.strip():
            continue
        try:
            ents = detect_text(text)
        except Exception:
            ents = []
        cur_unclosed_org = bool(_UNCLOSED_ORG_RE.search(text.rstrip()))
        prev_ctx = recent_texts[-2:] if recent_texts else ""
        for s, e, cls, conf in _line_extras(text, prev_ctx, prev_unclosed_org, cur_unclosed_org):
            extra_ent = {
                "start": s, "end": e, "type": cls,
                "category": ("Общедоступные" if cls == "ОРГАНИЗАЦИЯ" else "Иные"),
                "confidence": conf,
            }
            ents = [x for x in ents if x["end"] <= s or x["start"] >= e] + [extra_ent]
        recent_texts.append(text)
        recent_texts = recent_texts[-2:]
        prev_unclosed_org = cur_unclosed_org
        for e in ents:
            s, en = e["start"], e["end"]
            boxes = [w[2:6] for w in words if w[1] > s and w[0] < en]
            if not boxes:
                continue
            x0 = min(b[0] for b in boxes)
            y0 = min(b[1] for b in boxes)
            x1 = max(b[2] for b in boxes)
            y1 = max(b[3] for b in boxes)
            if x1 - x0 < 1 or y1 - y0 < 1:
                continue
            out.append({
                "bbox": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
                "type": e["type"],
                "category": e["category"],
                "confidence": e["confidence"],
            })
    return out


# ----------------------------------------------------------------------------
# PDF (pdfplumber: текст и рендер)
# ----------------------------------------------------------------------------
def _pdf_digital_lines(page):
    """Строки из текстового слоя страницы pdfplumber (координаты в пикселях 150 DPI)."""
    words = page.extract_words(keep_blank_chars=False, use_text_flow=False)
    if not words:
        return []
    ws = sorted(words, key=lambda w: (round(w["top"], 1), w["x0"]))
    # 1) группируем слова в визуальные строки по вертикали (допуск 3 pt)
    groups = []
    cur = [ws[0]]
    for w in ws[1:]:
        if abs(w["top"] - cur[0]["top"]) <= 3.0:
            cur.append(w)
        else:
            groups.append(cur)
            cur = [w]
    groups.append(cur)
    # 2) внутри строки режем на колонки по большому горизонтальному разрыву
    segments = []
    for grp in groups:
        grp.sort(key=lambda w: w["x0"])
        seg = [grp[0]]
        for w in grp[1:]:
            if w["x0"] - seg[-1]["x1"] > 12.0:
                segments.append(seg)
                seg = [w]
            else:
                seg.append(w)
        segments.append(seg)
    lines = []
    for seg in segments:
        text = ""
        spans = []
        for w in seg:
            if text:
                text += " "
            s = len(text)
            txt = w["text"]
            text += txt
            spans.append((s, len(text), w["x0"] * SCALE_150, w["top"] * SCALE_150,
                          w["x1"] * SCALE_150, w["bottom"] * SCALE_150))
        lines.append((text, spans))
    return lines


def _ocr_lines_from_image(img):
    pytesseract = _configure_tesseract()
    if pytesseract is None:
        return []
    try:
        from pytesseract import Output
    except Exception:
        return []
    try:
        data = pytesseract.image_to_data(img, lang=OCR_LANG, output_type=Output.DICT, config="--psm 3")
    except Exception:
        try:
            data = pytesseract.image_to_data(img, lang="eng", output_type=Output.DICT, config="--psm 3")
        except Exception:
            return []
    n = len(data.get("text", []))
    groups = {}
    for i in range(n):
        txt = (data["text"][i] or "").strip()
        if not txt:
            continue
        try:
            conf = float(data["conf"][i])
        except Exception:
            conf = -1.0
        if conf < 0:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        x0 = float(data["left"][i])
        y0 = float(data["top"][i])
        x1 = x0 + float(data["width"][i])
        y1 = y0 + float(data["height"][i])
        groups.setdefault(key, []).append((x0, y0, x1, y1, txt))
    lines = []
    for key in sorted(groups):
        ws = sorted(groups[key], key=lambda z: z[0])
        text = ""
        spans = []
        for x0, y0, x1, y1, txt in ws:
            if text:
                text += " "
            s = len(text)
            text += txt
            # Tesseract даёт «плотную» рамку строки без выносных элементов;
            # разметка ПДн — по рамке строки шрифта, поэтому расширяем по вертикали.
            h = max(1.0, y1 - y0)
            pad = OCR_PAD * h
            spans.append((s, len(text), x0, max(0.0, y0 - pad), x1, y1 + pad))
        lines.append((text, spans))
    return lines


def _ocr_variants(img):
    """Варианты предобработки для сложных сканов/фото (шум, низкий контраст, мелкий текст)."""
    variants = []
    try:
        from PIL import Image, ImageOps, ImageEnhance
        g = ImageOps.grayscale(img)
        g = ImageOps.autocontrast(g, cutoff=1)
        w, h = g.size
        if max(w, h) < 2200:
            k = 2.0 if max(w, h) < 1400 else 1.5
            resample = getattr(Image, "LANCZOS", getattr(Image, "BICUBIC", 1))
            g = g.resize((max(1, int(w * k)), max(1, int(h * k))), resample)
        variants.append(g.convert("RGB"))
        c = ImageEnhance.Contrast(ImageOps.grayscale(img)).enhance(1.6)
        variants.append(c.convert("RGB"))
    except Exception:
        pass
    return variants


def _cyr_stats(lines):
    """(число кириллических букв, общее число символов) в распознанных строках."""
    s = "".join(t for t, _ in lines)
    cyr = sum(1 for c in s if ("А" <= c <= "я") or c in "Ёё")
    return cyr, len(s)


def _osd_rotate_angle(img):
    """Угол поворота (0/90/180/270) для исправления ориентации страницы через Tesseract OSD.
    Возвращает None, если OSD недоступен или не смог определить ориентацию."""
    try:
        import pytesseract
        from pytesseract import Output
        d = pytesseract.image_to_osd(img, output_type=Output.DICT)
        ang = int(d.get("rotate", 0)) % 360
        return ang if ang in (0, 90, 180, 270) else None
    except Exception:
        return None


def _ocr_lines_best(img, min_chars=40):
    """OCR с запасными вариантами: предобработка и автоповорот при плохом распознавании.

    На обычных русскоязычных сканах срабатывает первый проход (без накладных расходов).
    Если текста мало (шум, низкий контраст, мелкий шрифт) — пробуются варианты
    предобработки. Если кириллицы мало (страница повёрнута на 90/180/270°, и OCR выдал
    «мусорный» латинский текст) — ориентация определяется через Tesseract OSD, страница
    поворачивается и распознаётся заново; при недоступности OSD — перебор поворотов.
    """
    lines = _ocr_lines_from_image(img)
    cyr, chars = _cyr_stats(lines)
    # Ориентация страницы по Tesseract OSD: повёрнутые сканы (90/180/270°) читаются
    # вертикально/вверх ногами с перестановкой слов, поэтому OSD проверяем всегда.
    ang = _osd_rotate_angle(img)
    if ang in (90, 180, 270):
        try:
            # Tesseract OSD: rotate — на сколько градусов по часовой стрелке повернуть страницу
            cand = _ocr_lines_from_image(img.rotate(-ang, expand=True))
            if sum(len(t) for t, _ in cand) >= 15:
                lines = cand
                cyr, chars = _cyr_stats(lines)
        except Exception:
            pass
    if chars >= min_chars and cyr >= 0.5 * chars:
        return lines
    best, best_key = lines, (cyr, chars)

    def consider(cand):
        nonlocal best, best_key
        key = _cyr_stats(cand)
        if key > best_key:
            best, best_key = cand, key

    if chars < min_chars:
        for var in _ocr_variants(img):
            consider(_ocr_lines_from_image(var))
        if best_key[0] >= 20 and best_key[0] >= 0.5 * max(1, best_key[1]):
            return best
    if ang is None:
        # OSD недоступен/не смог определить ориентацию — перебираем повороты вручную
        for a in (90, 180, 270):
            try:
                rot = img.rotate(-a, expand=True)
            except Exception:
                continue
            consider(_ocr_lines_from_image(rot))
            if best_key[0] >= 20 and best_key[0] >= 0.8 * max(1, best_key[1]):
                break
            for var in _ocr_variants(rot):
                consider(_ocr_lines_from_image(var))
    return best


def _render_page(page, resolution=150):
    """Рендер страницы pdfplumber в PIL-изображение (через pypdfium2)."""
    return page.to_image(resolution=resolution).original


def process_pdf(path):
    """Возвращает список (page_no, entities)."""
    import pdfplumber
    results = []
    with pdfplumber.open(path) as pdf:
        for pno, page in enumerate(pdf.pages):
            lines = []
            try:
                digital = _pdf_digital_lines(page)
            except Exception:
                digital = []
            digital_chars = sum(len(t.strip()) for t, _ in digital)
            if digital_chars >= 15:
                lines = digital
            else:
                # скан: рендерим в 150 DPI и распознаём (с запасными вариантами предобработки)
                try:
                    img = _render_page(page, resolution=150)
                    lines = _ocr_lines_best(img)
                except Exception:
                    lines = []
                if not lines and digital:
                    lines = digital
            try:
                ents = _entities_from_lines(lines)
            except Exception:
                ents = []
            results.append((pno, ents))
    return results


def process_image(path):
    """PNG/JPEG -> список (0, entities)."""
    from PIL import Image
    try:
        img = Image.open(path)
        if img.mode != "RGB":
            img = img.convert("RGB")
    except Exception:
        return [(0, [])]
    lines = _ocr_lines_best(img)
    return [(0, _entities_from_lines(lines))]


IMAGE_EXTS = (".pdf", ".png", ".jpg", ".jpeg")


def process_images_dir(images_dir):
    """Обходит каталог с изображениями/PDF. Возвращает список записей для img_pred.jsonl."""
    rows = []
    if not os.path.isdir(images_dir):
        return rows
    for name in sorted(os.listdir(images_dir)):
        path = os.path.join(images_dir, name)
        if not os.path.isfile(path):
            continue
        doc_id, ext = os.path.splitext(name)
        ext = ext.lower()
        if ext not in IMAGE_EXTS:
            continue
        try:
            if ext == ".pdf":
                pages = process_pdf(path)
            else:
                pages = process_image(path)
        except Exception:
            pages = [(0, [])]
        for pno, ents in pages:
            rows.append({"id": doc_id, "page": pno, "entities": ents})
    return rows
