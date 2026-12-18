FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PII_OCR_LANG=rus+eng

# Tesseract OCR (русский + английский) и утилиты для загрузки улучшенных моделей tessdata_best.
# Модели скачиваются на этапе сборки образа: при запуске контейнера сеть недоступна (--network none).
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr tesseract-ocr-rus tesseract-ocr-eng tesseract-ocr-osd \
        curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && TESSDATA="$(find /usr/share -name rus.traineddata -printf '%h\n' | head -n 1)" \
    && if [ -n "$TESSDATA" ]; then \
         curl -fsSL -o "$TESSDATA/rus.traineddata" https://github.com/tesseract-ocr/tessdata_best/raw/main/rus.traineddata || true; \
         curl -fsSL -o "$TESSDATA/eng.traineddata" https://github.com/tesseract-ocr/tessdata_best/raw/main/eng.traineddata || true; \
       fi

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY predict.py pii_rules.py pii_images.py mask.py demo.py ./
COPY eval/ ./eval/

CMD ["python", "predict.py", "--input", "/data/input", "--output", "/data/output"]
