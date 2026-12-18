# -*- coding: utf-8 -*-
"""Локальное live-демо для защиты: ввод текста или загрузка PDF/PNG/JPEG → подсветка ПДн.

Запуск:
    python demo.py                 # откроет http://127.0.0.1:8765 в браузере
    python demo.py --port 8800 --no-browser
    python demo.py --selftest      # быстрая самопроверка (для CI)

Только стандартная библиотека + уже используемые зависимости решения (pdfplumber, Pillow,
pytesseract/Tesseract). Сеть не требуется, сервер слушает только localhost.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import shutil
import sys
import tempfile
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import predict  # noqa: E402

MAX_BODY = 40 * 1024 * 1024  # 40 МБ на файл

EXAMPLE_TEXT = """Здравствуйте!

Передаю данные нового сотрудника: Смирнов Виктор Сергеевич, дата рождения 16.07.1983, паспорт 20 12 291193, СНИЛС 368-107-632 90.
Телефон: 8 (918) 794-86-51, почта smirnov@example.ru, карта для зарплаты 2201 1575 6988 7632, срок действия 09/29, CVV 108.
Организация: ООО «АвтоМаркет», ИНН 7426489930, ОГРН 1422228628810, р/с 40702810941478050557, БИК 044061293.
Он работает с сервера 151.190.254.83, ключ gd_demo_7f3a9c2e5b1d4f6a8c0e2b4d."""


# ----------------------------------------------------------------------------
# Обработка запросов (текст, файл)
# ----------------------------------------------------------------------------
def _mask_text(text: str, mask_char: str = "*") -> str:
    from mask import mask_text as mt
    masked, _ = mt(text, mask_char)
    return masked


def handle_text(text: str, mask: bool = False) -> dict:
    ents = predict.predict_text(text or "")
    out = {"entities": ents, "text_length": len(text or "")}
    if mask:
        out["masked_text"] = _mask_text(text or "")
    return out


def handle_file(data: bytes, filename: str, mask: bool = False) -> dict:
    ext = os.path.splitext(filename)[1].lower()
    if ext not in (".pdf", ".png", ".jpg", ".jpeg"):
        raise ValueError("Поддерживаются PDF, PNG, JPEG")
    tmpdir = tempfile.mkdtemp(prefix="pii_demo_")
    try:
        path = os.path.join(tmpdir, "upload" + ext)
        with open(path, "wb") as f:
            f.write(data)
        pages = []
        if ext == ".pdf":
            import pdfplumber
            from pii_images import process_pdf, _render_page
            results = process_pdf(path)
            with pdfplumber.open(path) as pdf:
                for pno, ents in results:
                    page = pdf.pages[pno]
                    img = _render_page(page, resolution=150)
                    if mask:
                        from PIL import ImageDraw
                        img = img.copy()
                        d = ImageDraw.Draw(img)
                        for e in ents:
                            d.rectangle(e["bbox"], fill=(0, 0, 0))
                    W, H = img.size
                    buf = io.BytesIO()
                    img.save(buf, format="PNG")
                    pages.append({
                        "page": pno, "width": W, "height": H,
                        "image": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii"),
                        "entities": ents,
                    })
        else:
            from PIL import Image, ImageDraw
            from pii_images import process_image
            results = process_image(path)
            ents = results[0][1] if results else []
            img = Image.open(path)
            img.load()
            W, H = img.size
            rgb = img.convert("RGB")
            if mask:
                rgb = rgb.copy()
                d = ImageDraw.Draw(rgb)
                for e in ents:
                    d.rectangle(e["bbox"], fill=(0, 0, 0))
                W, H = rgb.size
            buf = io.BytesIO()
            rgb.save(buf, format="PNG")
            pages.append({
                "page": 0, "width": W, "height": H,
                "image": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii"),
                "entities": ents,
            })
        return {"filename": filename, "pages": pages}
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


SAMPLE_FILES = {
    "digital": (os.path.join("tests", "example", "input", "imgs", "08_audit_2723088770.pdf"), "08_audit_2723088770.pdf"),
    "scan": (os.path.join("tests", "example", "input", "imgs", "19_audit_7743380443.pdf"), "19_audit_7743380443.pdf"),
    "png": (os.path.join("tests", "png_case", "input", "images", "scan_sample.png"), "scan_sample.png"),
}


def handle_sample(name: str, mask: bool = False) -> dict:
    """Готовый пример из тестовых фикстур (для демо и скриншотов): digital | scan | png."""
    if name not in SAMPLE_FILES:
        raise ValueError("Неизвестный пример")
    rel, fname = SAMPLE_FILES[name]
    path = os.path.join(HERE, rel)
    if not os.path.exists(path):
        raise FileNotFoundError("Фикстуры не распакованы: запустите python tests/restore_fixtures.py")
    with open(path, "rb") as f:
        return handle_file(f.read(), fname, mask=mask)


# ----------------------------------------------------------------------------
# HTML-страница (inline CSS/JS, без внешних ресурсов)
# ----------------------------------------------------------------------------
HTML_PAGE = r"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GreenData · Детекция ПДн — демо</title>
<style>
:root{--green:#1f8a4c;--dark:#123d2a;--gray:#3c4550;--light:#eef7f1;--line:#d5e6dc;--red:#c0392b;--blue:#1f6fb2;}
*{box-sizing:border-box}
body{margin:0;font-family:"Segoe UI",Calibri,Arial,sans-serif;color:var(--gray);background:#f6faf7}
.wrap{max-width:1120px;margin:0 auto;padding:18px 20px 60px}
header{display:flex;align-items:center;gap:14px;margin:6px 0 16px}
.bar{width:8px;height:44px;background:var(--green);border-radius:3px}
h1{font-size:24px;margin:0;color:var(--dark)}
.sub{font-size:13px;color:#6b7785;margin-top:2px}
.tabs{display:flex;gap:8px;margin:14px 0 10px}
.tab{padding:9px 18px;border:1px solid var(--line);background:#fff;border-radius:8px;cursor:pointer;font-size:15px;color:var(--gray)}
.tab.active{background:var(--green);color:#fff;border-color:var(--green);font-weight:600}
.card{background:#fff;border:1px solid var(--line);border-radius:12px;padding:16px 18px;margin-bottom:14px}
textarea{width:100%;min-height:150px;font-family:Consolas,"Courier New",monospace;font-size:14px;line-height:1.45;padding:10px 12px;border:1px solid var(--line);border-radius:8px;resize:vertical}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:10px}
button.primary{background:var(--green);color:#fff;border:none;padding:10px 20px;border-radius:8px;font-size:15px;cursor:pointer;font-weight:600}
button.primary:hover{background:#17703d}
button.ghost{background:#fff;color:var(--dark);border:1px solid var(--line);padding:9px 16px;border-radius:8px;font-size:14px;cursor:pointer}
button.ghost:hover{background:var(--light)}
label.chk{display:flex;align-items:center;gap:6px;font-size:14px;cursor:pointer;user-select:none}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin:4px 0 10px}
.chip{background:var(--light);border:1px solid var(--line);border-radius:999px;padding:4px 12px;font-size:13px;color:var(--dark)}
.chip b{color:var(--green)}
.hl{white-space:pre-wrap;word-break:break-word;font-family:Consolas,"Courier New",monospace;font-size:14px;line-height:1.75;padding:12px;border:1px solid var(--line);border-radius:8px;background:#fcfefd;max-height:420px;overflow:auto}
mark{padding:1px 3px;border-radius:4px;position:relative}
mark.inye{background:#ffe2d6;box-shadow:inset 0 -2px 0 #e67e22}
mark.obsche{background:#dbeeff;box-shadow:inset 0 -2px 0 #3b8fd6}
mark sup{font-size:9px;font-weight:700;color:#555;margin-left:3px;font-family:"Segoe UI",Arial,sans-serif;letter-spacing:.2px}
table{border-collapse:collapse;width:100%;font-size:13.5px;margin-top:8px}
th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}
th{background:var(--green);color:#fff;font-weight:600;position:sticky;top:0}
td.mono{font-family:Consolas,monospace;font-size:12.5px;color:#444}
.tblwrap{max-height:320px;overflow:auto;border:1px solid var(--line);border-radius:8px}
.drop{border:2px dashed var(--line);border-radius:10px;padding:22px;text-align:center;color:#6b7785;background:#fbfefc}
.drop input{margin-top:8px}
.stage{position:relative;display:inline-block;max-width:100%;border:1px solid var(--line);border-radius:8px;overflow:hidden;background:#fff}
.stage img{display:block;max-width:100%;height:auto}
.box{position:absolute;border:2px solid var(--green);background:rgba(31,138,76,.08);border-radius:2px}
.box.inye{border-color:#d35400;background:rgba(211,84,0,.08)}
.box.obsche{border-color:#1f6fb2;background:rgba(31,111,178,.08)}
.box span{position:absolute;left:-2px;top:-17px;font-size:10px;font-weight:700;color:#fff;background:var(--green);padding:1px 5px;border-radius:3px 3px 0 0;white-space:nowrap}
.box.inye span{background:#d35400}
.box.obsche span{background:#1f6fb2}
.hidden{display:none}
.note{font-size:12.5px;color:#6b7785;margin-top:8px}
.err{color:var(--red);font-weight:600;margin-top:8px}
.pagetabs{display:flex;gap:6px;margin-top:8px}
.pagetab{padding:4px 12px;border:1px solid var(--line);border-radius:6px;background:#fff;cursor:pointer;font-size:13px}
.pagetab.active{background:var(--dark);color:#fff;border-color:var(--dark)}
footer{margin-top:26px;font-size:12.5px;color:#7a8794}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="bar"></div>
    <div>
      <h1>Детекция персональных данных (ПДн)</h1>
      <div class="sub">Кейс 2 · GreenData · локальное демо: правила + OCR (Tesseract), 51 класс · работает без сети</div>
    </div>
  </header>

  <div class="tabs">
    <button class="tab active" id="tabText" onclick="showTab('text')">Текст</button>
    <button class="tab" id="tabFile" onclick="showTab('file')">PDF / изображение</button>
  </div>

  <div id="panelText">
    <div class="card">
      <textarea id="textInput" spellcheck="false"></textarea>
      <div class="row">
        <button class="primary" onclick="runText()">Проверить</button>
        <button class="ghost" onclick="loadExample()">Пример</button>
        <button class="ghost" onclick="clearText()">Очистить</button>
        <label class="chk"><input type="checkbox" id="maskText"> Показать маску (заменить ПДн на *)</label>
      </div>
      <div id="textErr" class="err"></div>
    </div>
    <div class="card hidden" id="textResult">
      <div class="chips" id="textChips"></div>
      <div id="textHl" class="hl"></div>
      <div id="maskWrap" class="hidden" style="margin-top:12px">
        <div class="note">Замаскированный текст (длина сохранена):</div>
        <div id="textMask" class="hl"></div>
      </div>
      <div class="tblwrap"><table id="textTable"></table></div>
    </div>
  </div>

  <div id="panelFile" class="hidden">
    <div class="card">
      <div class="drop">
        Выберите файл: <b>PDF</b> (цифровой или скан), <b>PNG</b>, <b>JPEG</b>
        <br><input type="file" id="fileInput" accept=".pdf,.png,.jpg,.jpeg">
      </div>
      <div class="row">
        <button class="primary" onclick="runFile()">Проверить файл</button>
        <label class="chk"><input type="checkbox" id="maskFile"> Замаскировать (закрасить рамки)</label>
        <span id="fileName" class="note"></span>
      </div>
      <div class="row">
        <span class="note">Примеры:</span>
        <button class="ghost" onclick="runSample('digital')">Цифровой PDF</button>
        <button class="ghost" onclick="runSample('scan')">Скан PDF</button>
        <button class="ghost" onclick="runSample('png')">PNG-скан</button>
      </div>
      <div id="fileErr" class="err"></div>
    </div>
    <div class="card hidden" id="fileResult">
      <div class="chips" id="fileChips"></div>
      <div class="pagetabs" id="pageTabs"></div>
      <div style="margin-top:10px"><div class="stage" id="stage"><img id="pageImg" alt="страница"><div id="overlay"></div></div></div>
      <div class="tblwrap"><table id="fileTable"></table></div>
    </div>
  </div>

  <footer>Демо работает локально на вашем компьютере (127.0.0.1), данные никуда не отправляются. Сторонние API и LLM не используются.</footer>
</div>

<script>
const EXAMPLE = __EXAMPLE__;
const CAT = {};

function esc(s){return s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");}
function loadExample(){ document.getElementById("textInput").value = EXAMPLE; runText(); }
function clearText(){ document.getElementById("textInput").value=""; document.getElementById("textResult").classList.add("hidden"); document.getElementById("textErr").textContent=""; }
function showTab(t){
  document.getElementById("panelText").classList.toggle("hidden", t!=="text");
  document.getElementById("panelFile").classList.toggle("hidden", t!=="file");
  document.getElementById("tabText").classList.toggle("active", t==="text");
  document.getElementById("tabFile").classList.toggle("active", t==="file");
}
function catClass(c){ return (c==="Общедоступные") ? "obsche" : "inye"; }

function renderHighlight(text, ents){
  let out="", pos=0;
  const sorted=[...ents].sort((a,b)=>a.start-b.start);
  for(const e of sorted){
    if(e.start<pos) continue;
    out += esc(text.slice(pos, e.start));
    const cls=catClass(e.category);
    out += '<mark class="'+cls+'" title="'+esc(e.type)+' · '+e.confidence+'">'+esc(text.slice(e.start,e.end))+'<sup>'+esc(e.type)+'</sup></mark>';
    pos=e.end;
  }
  out += esc(text.slice(pos));
  return out;
}
function renderTable(tableId, ents, text){
  const t=document.getElementById(tableId);
  let h="<thead><tr><th>#</th><th>Класс</th><th>Категория</th><th>Увер.</th><th>Фрагмент</th><th>Позиция / bbox</th></tr></thead><tbody>";
  const sorted=[...ents].sort((a,b)=>(a.start??0)-(b.start??0)||((a.bbox?a.bbox[1]:0)-(b.bbox?b.bbox[1]:0)));
  sorted.forEach((e,i)=>{
    const frag = text!==null && e.start!==undefined ? esc(text.slice(e.start,e.end)) : "—";
    const pos = e.start!==undefined ? (e.start+"–"+e.end) : (e.bbox?e.bbox.map(v=>Math.round(v)).join(", "):"");
    h+="<tr><td>"+(i+1)+"</td><td><b>"+esc(e.type)+"</b></td><td>"+esc(e.category)+"</td><td>"+e.confidence+"</td><td class='mono'>"+frag+"</td><td class='mono'>"+pos+"</td></tr>";
  });
  h+="</tbody>";
  t.innerHTML = ents.length ? h : "<tbody><tr><td>Ничего не найдено</td></tr></tbody>";
}
function renderChips(id, ents){
  const classes=new Set(ents.map(e=>e.type));
  const pub=ents.filter(e=>e.category==="Общедоступные").length;
  document.getElementById(id).innerHTML =
    '<span class="chip">Найдено сущностей: <b>'+ents.length+'</b></span>'+
    '<span class="chip">Классов: <b>'+classes.size+'</b></span>'+
    '<span class="chip">Иные: <b>'+(ents.length-pub)+'</b></span>'+
    '<span class="chip">Общедоступные: <b>'+pub+'</b></span>';
}

async function runText(){
  const text=document.getElementById("textInput").value;
  document.getElementById("textErr").textContent="";
  if(!text.trim()){ document.getElementById("textResult").classList.add("hidden"); return; }
  try{
    const mask=document.getElementById("maskText").checked;
    const r=await fetch("/api/text",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({text:text, mask:mask})});
    if(!r.ok) throw new Error("HTTP "+r.status);
    const d=await r.json();
    document.getElementById("textResult").classList.remove("hidden");
    renderChips("textChips", d.entities);
    document.getElementById("textHl").innerHTML = renderHighlight(text, d.entities);
    renderTable("textTable", d.entities, text);
    const mw=document.getElementById("maskWrap");
    if(mask && d.masked_text!==undefined){ mw.classList.remove("hidden"); document.getElementById("textMask").textContent=d.masked_text; }
    else{ mw.classList.add("hidden"); }
  }catch(e){ document.getElementById("textErr").textContent="Ошибка: "+e.message; }
}

let fileData=null;
document.getElementById("fileInput").addEventListener("change", e=>{
  fileData=e.target.files[0]||null;
  document.getElementById("fileName").textContent = fileData ? ("Выбран: "+fileData.name+" ("+Math.round(fileData.size/1024)+" КБ)") : "";
});
async function runFile(){
  document.getElementById("fileErr").textContent="";
  if(!fileData){ document.getElementById("fileErr").textContent="Сначала выберите файл"; return; }
  try{
    document.getElementById("fileErr").textContent="Обработка… (скан с OCR может занять 2–5 секунд)";
    const mask=document.getElementById("maskFile").checked;
    const r=await fetch("/api/file",{method:"POST",headers:{"Content-Type":"application/octet-stream","X-Filename":encodeURIComponent(fileData.name),"X-Mask":mask?"1":"0"},body:await fileData.arrayBuffer()});
    if(!r.ok){ const t=await r.text(); throw new Error(t||("HTTP "+r.status)); }
    const d=await r.json();
    document.getElementById("fileErr").textContent="";
    renderFile(d);
  }catch(e){ document.getElementById("fileErr").textContent="Ошибка: "+e.message; }
}
function renderFile(d){
  document.getElementById("fileResult").classList.remove("hidden");
  const pages=d.pages||[];
  const tabs=document.getElementById("pageTabs"); tabs.innerHTML="";
  pages.forEach((pg,i)=>{
    const b=document.createElement("button"); b.className="pagetab"+(i===0?" active":""); b.textContent="Стр. "+(pg.page+1);
    b.onclick=()=>{ [...tabs.children].forEach(x=>x.classList.remove("active")); b.classList.add("active"); renderPage(pg); };
    tabs.appendChild(b);
  });
  if(pages.length) renderPage(pages[0]);
}
function renderPage(pg){
  renderChips("fileChips", pg.entities);
  document.getElementById("pageImg").src=pg.image;
  const ov=document.getElementById("overlay"); ov.innerHTML="";
  for(const e of pg.entities){
    const [x1,y1,x2,y2]=e.bbox;
    const div=document.createElement("div");
    div.className="box "+catClass(e.category);
    div.style.left=(x1/pg.width*100)+"%"; div.style.top=(y1/pg.height*100)+"%";
    div.style.width=((x2-x1)/pg.width*100)+"%"; div.style.height=((y2-y1)/pg.height*100)+"%";
    const sp=document.createElement("span"); sp.textContent=e.type;
    div.appendChild(sp); ov.appendChild(div);
  }
  renderTable("fileTable", pg.entities, null);
}

async function runSample(name){
  document.getElementById("fileErr").textContent="Обработка… (скан с OCR может занять 2–5 секунд)";
  try{
    const mask=document.getElementById("maskFile").checked;
    const r=await fetch("/api/sample?name="+encodeURIComponent(name)+(mask?"&mask=1":""));
    if(!r.ok) throw new Error(await r.text());
    const d=await r.json();
    document.getElementById("fileErr").textContent="";
    document.getElementById("fileName").textContent="Пример: "+d.filename;
    renderFile(d);
  }catch(e){ document.getElementById("fileErr").textContent="Ошибка: "+e.message; }
}
(function(){
  const Q=new URLSearchParams(location.search);
  if(Q.get("mask")==="1"){ document.getElementById("maskText").checked=true; }
  if(Q.get("tab")==="file"){ showTab("file"); }
  if(Q.get("sample")){
    document.getElementById("maskFile").checked = Q.get("mask")==="1";
    showTab("file");
    runSample(Q.get("sample"));
  } else {
    loadExample();
  }
})();
</script>
</body>
</html>
"""


def build_html() -> str:
    return HTML_PAGE.replace("__EXAMPLE__", json.dumps(EXAMPLE_TEXT, ensure_ascii=False))


class Handler(BaseHTTPRequestHandler):
    server_version = "PiiDemo/1.0"

    def log_message(self, fmt, *args):  # тише в консоли
        pass

    def _send(self, code, body: bytes, ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send(200, build_html().encode("utf-8"), "text/html; charset=utf-8")
        elif parsed.path == "/api/sample":
            qs = urllib.parse.parse_qs(parsed.query)
            try:
                res = handle_sample((qs.get("name") or [""])[0], (qs.get("mask") or ["0"])[0] == "1")
                self._send(200, json.dumps(res, ensure_ascii=False).encode("utf-8"))
            except Exception as e:  # noqa: BLE001
                self._send(404, str(e).encode("utf-8"), "text/plain; charset=utf-8")
        else:
            self._send(404, b"not found", "text/plain; charset=utf-8")

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except Exception:
            length = 0
        if length <= 0 or length > MAX_BODY:
            self._send(413, json.dumps({"error": "too large or empty"}).encode("utf-8"))
            return
        data = self.rfile.read(length)
        try:
            if self.path == "/api/text":
                req = json.loads(data.decode("utf-8"))
                res = handle_text(req.get("text", ""), bool(req.get("mask")))
            elif self.path == "/api/file":
                fname = urllib.parse.unquote(self.headers.get("X-Filename") or "upload.png")
                fname = os.path.basename(fname)
                res = handle_file(data, fname, self.headers.get("X-Mask") == "1")
            else:
                self._send(404, b"not found", "text/plain; charset=utf-8")
                return
            self._send(200, json.dumps(res, ensure_ascii=False).encode("utf-8"))
        except Exception as e:  # noqa: BLE001
            self._send(400, str(e).encode("utf-8"), "text/plain; charset=utf-8")


def selftest() -> int:
    ents = predict.predict_text("ФИО: Иванов Иван Иванович, телефон +7 912 345-67-89, почта ivanov@example.ru")
    types = {e["type"] for e in ents}
    assert {"ФАМИЛИЯ", "ИМЯ", "ОТЧЕСТВО", "ТЕЛЕФОН", "EMAIL"} <= types, types
    res = handle_text(EXAMPLE_TEXT, mask=True)
    assert len(res["entities"]) >= 15 and "masked_text" in res, len(res["entities"])
    png = os.path.join(HERE, "tests", "png_case", "input", "images", "scan_sample.png")
    if os.path.exists(png):
        out = handle_file(open(png, "rb").read(), "scan_sample.png", mask=False)
        n = len(out["pages"][0]["entities"])
        assert n >= 5, n
        s1 = handle_sample("png", mask=True)
        assert len(s1["pages"][0]["entities"]) == n
        d1 = handle_sample("digital", mask=False)
        assert len(d1["pages"][0]["entities"]) == 19, len(d1["pages"][0]["entities"])
    html = build_html()
    assert "/api/text" in html and "/api/file" in html and "__EXAMPLE__" not in html and "Здравствуйте" in html
    print("DEMO SELFTEST: PASS (text entities:", len(res["entities"]), ")")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Локальное live-демо детекции ПДн")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    server = None
    port = a.port
    for _ in range(20):
        try:
            server = ThreadingHTTPServer((a.host, port), Handler)
            break
        except OSError:
            port += 1
    if server is None:
        print("Не удалось занять порт", file=sys.stderr)
        sys.exit(1)
    url = f"http://{a.host}:{port}/"
    print(f"[demo] Демо запущено: {url}")
    print("[demo] Остановить: Ctrl+C")
    if not a.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[demo] Остановлено")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
