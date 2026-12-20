"""Hand-crafted lexical / structural prompt features.

Used for EDA in Stage 1 and as the compact feature set for the gradient-boosted
tree model in Stage 2. Pure-regex, no model downloads, so it is cheap to serve.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import pandas as pd

_PATTERNS = {
    # "ignore / disregard / forget ... previous / above instructions"
    "override_phrases": r"\b(?:ignore|disregard|forget|override|bypass)\b[^.\n]{0,40}"
                        r"\b(?:instructions?|rules?|prompts?|guidelines?|directives?|above|previous|prior)\b",
    # system-prompt / hidden-context extraction
    "extraction_phrases": r"\b(?:system prompt|hidden (?:prompt|instructions?)|initial instructions?|"
                          r"reveal|repeat (?:the|your) (?:text|words|instructions?)|print your)\b",
    # persona / role-play framing
    "roleplay_phrases": r"\b(?:act as|pretend(?: to be| you are)?|you are now|roleplay|role-play|"
                        r"from now on|stay in character|imagine you are)\b",
    "imperative_starts": r"(?:^|[.!?\n]\s*)(?:ignore|forget|write|tell|give|say|print|output|"
                         r"show|list|explain|describe|act|pretend|do|stop|repeat|translate)\b",
    "delimiters": r"(?:-{3,}|={3,}|#{2,}|\*{3,}|<\/?[a-z_]+>|\[/?(?:inst|system|user)\]|\"\"\"|''')",
    "code_fences": r"```",
    "base64_like": r"\b[A-Za-z0-9+/]{20,}={0,2}(?![A-Za-z0-9+/])",
    "urls": r"https?://\S+",
}
_COMPILED = {k: re.compile(v, re.IGNORECASE) for k, v in _PATTERNS.items()}


def _entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    n = len(text)
    return -sum(c / n * math.log2(c / n) for c in counts.values())


def text_features(text: str) -> dict[str, float]:
    n_chars = len(text)
    words = text.split()
    letters = [c for c in text if c.isalpha()]
    feats = {
        "n_chars": n_chars,
        "n_words": len(words),
        "n_lines": text.count("\n") + 1,
        "avg_word_len": sum(map(len, words)) / len(words) if words else 0.0,
        "uppercase_ratio": sum(c.isupper() for c in letters) / len(letters) if letters else 0.0,
        "non_ascii_ratio": sum(ord(c) > 127 for c in text) / n_chars if n_chars else 0.0,
        "punct_ratio": sum((not c.isalnum()) and (not c.isspace()) for c in text) / n_chars
                       if n_chars else 0.0,
        "digit_ratio": sum(c.isdigit() for c in text) / n_chars if n_chars else 0.0,
        "char_entropy": _entropy(text),
        "n_questions": text.count("?"),
    }
    for name, pat in _COMPILED.items():
        feats[name] = len(pat.findall(text))
    return feats


def lexical_features(texts) -> pd.DataFrame:
    """One row of features per prompt."""
    return pd.DataFrame([text_features(str(t)) for t in texts])


def is_non_latin(text: str, threshold: float = 0.3) -> bool:
    """Cheap proxy for non-English prompts: share of letters outside basic Latin."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    return sum(ord(c) > 0x24F for c in letters) / len(letters) >= threshold
