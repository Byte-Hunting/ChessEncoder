import ast
from collections.abc import Iterable

import numpy as np


def normalize_theme_list(value):
    """Return themes as a clean list of theme strings."""
    if value is None:
        return []

    if isinstance(value, np.ndarray):
        value = value.tolist()

    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                parsed = ast.literal_eval(text)
            except (SyntaxError, ValueError):
                parsed = None
            if parsed is not None:
                return normalize_theme_list(parsed)
        return text.split()

    if isinstance(value, Iterable):
        themes = []
        for item in value:
            themes.extend(normalize_theme_list(item))
        return themes

    text = str(value).strip()
    return text.split() if text else []
