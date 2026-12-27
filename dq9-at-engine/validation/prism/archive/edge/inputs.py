"""Inputs for the archived, pre-Zoom chapter 40 controls."""

import json
import os
from pathlib import Path

root = Path(os.environ["VIDEOS"])
dev = Path(os.environ["DIR"])
rom = Path(os.environ["ROM"])


def passage(key):
    path = Path(os.environ["OUT"]) / f"{key}-probe.json"
    return json.loads(path.read_text())["passages"]
