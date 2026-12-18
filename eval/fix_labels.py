# -*- coding: utf-8 -*-
"""Строит исправленную разметку example_dataset.

В 10 текстах примера в e-mail вставлено «fake.» (после @), но start/end
остались от исходного текста без вставки. Здесь мы удаляем «fake.», проверяем,
что все эталонные text[start:end] совпадают с полем text, и переносим
координаты на реальный (мутированный) текст.
"""
import json
import sys
import os


def strip_fake(text):
    """Удаляет вставки 'fake.' внутри e-mail; возвращает (orig, mapping_orig_to_mut)."""
    chars = []
    # map: позиция в orig (граница) -> позиция в mut
    boundary = [0]
    i = 0
    n = len(text)
    while i < n:
        if text.startswith("fake.", i) and i > 0 and text[i - 1] == "@":
            i += 5
            continue
        chars.append(text[i])
        i += 1
        boundary.append(i)
    return "".join(chars), boundary


def main(base, out_path):
    docs = {}
    with open(os.path.join(base, "input", "text_input.jsonl"), encoding="utf-8") as f:
        order = []
        for l in f:
            if l.strip():
                d = json.loads(l)
                docs[d["id"]] = d["text"]
                order.append(d["id"])
    labs = {}
    with open(os.path.join(base, "labels", "text_labels.jsonl"), encoding="utf-8") as f:
        for l in f:
            if l.strip():
                d = json.loads(l)
                labs[d["id"]] = d["entities"]

    fixed_all = {}
    stats = {"docs_changed": 0, "ents_moved": 0, "inserted_fake_inside_entity": 0, "unresolved": 0}
    for doc_id, ents in labs.items():
        text = docs[doc_id]
        orig, boundary = strip_fake(text)
        # проверяем, что все сущности совпадают с "text" в orig-координатах
        need_fix = any(text[e["start"]:e["end"]] != e["text"] for e in ents)
        if not need_fix:
            fixed_all[doc_id] = ents
            continue
        stats["docs_changed"] += 1
        new_ents = []
        for e in ents:
            s, en = e["start"], e["end"]
            if text[s:en] == e["text"]:
                ns, ne = s, en
            elif orig[s:en] == e["text"]:
                # координаты от исходного текста -> координаты реального текста
                ns, ne = boundary[s], boundary[en]
                if text[ns:ne] != e["text"]:
                    # ожидаемо: внутрь сущности (e-mail) вставлено «fake.» — координаты
                    # теперь охватывают реальный фрагмент целиком, это не ошибка
                    stats["inserted_fake_inside_entity"] += 1
            else:
                stats["unresolved"] += 1
                ns, ne = boundary[min(s, len(orig))], boundary[min(en, len(orig))]
            ne_obj = {"start": ns, "end": ne, "type": e["type"], "category": e["category"]}
            if "confidence" in e:
                ne_obj["confidence"] = e["confidence"]
            new_ents.append(ne_obj)
            if (ns, ne) != (s, en):
                stats["ents_moved"] += 1
        fixed_all[doc_id] = new_ents

    with open(out_path, "w", encoding="utf-8") as f:
        for doc_id in order:
            f.write(json.dumps({"id": doc_id, "entities": fixed_all.get(doc_id, [])}, ensure_ascii=False) + "\n")
    print("fixed labels written:", out_path)
    print("stats:", stats)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
