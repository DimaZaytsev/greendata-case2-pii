# -*- coding: utf-8 -*-
"""Распаковывает tests/fixtures.zip в tests/ (example/ и png_case/) для локального запуска и CI."""
import os
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ZIP = os.path.join(HERE, "fixtures.zip")
if not os.path.exists(ZIP):
    raise SystemExit("tests/fixtures.zip not found")
with zipfile.ZipFile(ZIP) as z:
    z.extractall(HERE)
print("fixtures restored:", sorted(x for x in os.listdir(HERE) if os.path.isdir(os.path.join(HERE, x)) and x not in ("__pycache__",)))
