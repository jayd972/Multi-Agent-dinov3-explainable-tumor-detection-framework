# utils/io.py
import json
from pathlib import Path


def read_json(p):
    return json.loads(Path(p).read_text())
