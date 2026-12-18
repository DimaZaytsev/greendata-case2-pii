# -*- coding: utf-8 -*-
"""Замер скорости: задержка на документ/страницу (p50/p95/max) и память процесса.

Запуск:
    python eval/benchmark.py --input <input_dir> --out benchmark.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import predict  # noqa: E402


def _rss_mb():
    try:
        import psutil  # type: ignore
        return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)
    except Exception:
        pass
    try:
        # Linux (в т.ч. Docker): /proc/self/statm, второй столбец — RSS в страницах
        with open("/proc/self/statm", encoding="ascii") as f:
            rss_pages = int(f.read().split()[1])
        return round(rss_pages * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024), 1)
    except Exception:
        pass
    try:
        # Windows без psutil: рабочее множество процесса через ctypes
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        h = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return round(pmc.WorkingSetSize / (1024 * 1024), 1)
    except Exception:
        pass
    return None


def pct(values, p):
    if not values:
        return None
    vs = sorted(values)
    k = min(len(vs) - 1, max(0, int(round((p / 100.0) * (len(vs) - 1)))))
    return vs[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    res = {"input": a.input, "rss_start_mb": _rss_mb()}
    # --- текст: замер по каждому документу ---
    text_in = os.path.join(a.input, "text_input.jsonl")
    lat = []
    docs = 0
    chars = 0
    if os.path.exists(text_in):
        with open(text_in, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                text = d.get("text") or ""
                t0 = time.perf_counter()
                ents = predict.predict_text(text)
                dt = time.perf_counter() - t0
                lat.append(dt)
                docs += 1
                chars += len(text)
    res["text"] = {
        "docs": docs, "chars_total": chars,
        "total_s": round(sum(lat), 4),
        "mean_ms": round(1000 * statistics.mean(lat), 2) if lat else None,
        "p50_ms": round(1000 * pct(lat, 50), 2) if lat else None,
        "p95_ms": round(1000 * pct(lat, 95), 2) if lat else None,
        "max_ms": round(1000 * max(lat), 2) if lat else None,
        "throughput_docs_per_s": round(docs / sum(lat), 1) if lat and sum(lat) > 0 else None,
    }
    # --- изображения/PDF: замер по каждому файлу/странице ---
    img_dir = None
    for name in ("images", "imgs"):
        p = os.path.join(a.input, name)
        if os.path.isdir(p):
            img_dir = p
            break
    if img_dir:
        from pii_images import process_pdf, process_image
        pages = []
        for name in sorted(os.listdir(img_dir)):
            path = os.path.join(img_dir, name)
            if not os.path.isfile(path):
                continue
            ext = os.path.splitext(name)[1].lower()
            t0 = time.perf_counter()
            if ext == ".pdf":
                rows = process_pdf(path)
            elif ext in (".png", ".jpg", ".jpeg"):
                rows = process_image(path)
            else:
                continue
            dt = time.perf_counter() - t0
            for pno, ents in rows:
                pages.append({"file": name, "page": pno, "time_s": round(dt / max(1, len(rows)), 3), "entities": len(ents)})
        times = [x["time_s"] for x in pages]
        res["images"] = {
            "pages": len(pages),
            "total_s": round(sum(times), 3),
            "p50_s": round(pct(times, 50), 3) if times else None,
            "p95_s": round(pct(times, 95), 3) if times else None,
            "max_s": round(max(times), 3) if times else None,
            "per_page": pages,
        }
    res["rss_end_mb"] = _rss_mb()
    # оценка на закрытый тест (10 000 текстов, 100 страниц) по p95
    est = None
    if lat or (img_dir and res.get("images", {}).get("pages")):
        t95 = (res["text"]["p95_ms"] or 0) / 1000.0
        i95 = (res.get("images", {}).get("p95_s") or 0)
        est = round(10000 * t95 + 100 * i95, 1)
    res["estimate_closed_test_p95_s"] = est
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
