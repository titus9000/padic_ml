"""Dataset loaders. Raw files are cached under ./data (not versioned)."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

SMS_SPAM_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"


def load_sms_spam(cache_dir: str | Path = "data") -> tuple[list[str], np.ndarray]:
    """UCI SMS Spam Collection (Almeida & Hidalgo, 2011): 5,574 SMS, 747 spam.

    Returns (texts, y) with y = 1 for spam, 0 for ham.
    """
    cache = Path(cache_dir) / "SMSSpamCollection"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(SMS_SPAM_URL, timeout=60) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extract("SMSSpamCollection", cache.parent)
    texts, labels = [], []
    for line in cache.read_text(encoding="utf-8").splitlines():
        label, text = line.split("\t", 1)
        texts.append(text)
        labels.append(1 if label == "spam" else 0)
    return texts, np.array(labels)
