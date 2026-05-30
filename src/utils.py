"""Shared utilities: config loading, JSON/JSONL IO, seeding, answer-letter helpers.

All other scripts import from here so that paths, schemas and option-letter
handling stay consistent across the pipeline.
"""
from __future__ import annotations

import json
import os
import random
from typing import Any, Dict, Iterable, List, Optional

# ScienceQA questions have up to ~5 options; keep a stable letter alphabet.
LETTERS = "ABCDEFGHIJ"


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def load_config(path: str) -> Dict[str, Any]:
    """Load a YAML config file into a dict.

    PyYAML is still the recommended parser. The tiny fallback keeps smoke tests
    usable in bare Python environments before dependencies are installed; it
    supports the simple nested key/value YAML used by this project.
    """
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    try:
        import yaml

        cfg = yaml.safe_load(text)
    except Exception:
        cfg = _load_simple_yaml(text)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config {path} did not parse to a dict.")
    return cfg


def _parse_scalar(value: str) -> Any:
    value = value.split("#", 1)[0].strip()
    if value == "":
        return {}
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    if value.lower() in {"null", "none"}:
        return None
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part.strip()) for part in inner.split(",")]
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return value[1:-1]
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _load_simple_yaml(text: str) -> Dict[str, Any]:
    root: Dict[str, Any] = {}
    stack: List[tuple[int, Dict[str, Any]]] = [(-1, root)]
    for raw in text.splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        line = raw.strip()
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        key = key.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        parsed = _parse_scalar(val)
        parent[key] = parsed
        if isinstance(parsed, dict):
            stack.append((indent, parsed))
    return root


def cfg_get(cfg: Dict[str, Any], dotted_key: str, default: Any = None) -> Any:
    """Read a nested config value with a dotted path, e.g. 'model.backend'."""
    node: Any = cfg
    for part in dotted_key.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


# --------------------------------------------------------------------------- #
# Filesystem / IO
# --------------------------------------------------------------------------- #
def ensure_dir(path: str) -> str:
    """Create a directory (and parents) if needed; return the path."""
    os.makedirs(path, exist_ok=True)
    return path


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    """Read a JSONL file into a list of dicts (empty list if file is missing)."""
    if not os.path.exists(path):
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    """Write an iterable of dicts to a JSONL file (overwrites)."""
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: str, row: Dict[str, Any]) -> None:
    """Append a single dict as one JSONL line (used for resumable inference)."""
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str, obj: Any) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    """Seed python / numpy / torch (torch optional so utils import stays light)."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# Answer-letter helpers
# --------------------------------------------------------------------------- #
def index_to_letter(idx: int) -> str:
    if idx is None or idx < 0 or idx >= len(LETTERS):
        return ""
    return LETTERS[idx]


def letter_to_index(letter: Optional[str]) -> int:
    if not letter:
        return -1
    letter = letter.strip().upper()[:1]
    return LETTERS.index(letter) if letter in LETTERS else -1


def option_letters(n: int) -> List[str]:
    """Return the first n option letters, e.g. n=4 -> ['A','B','C','D']."""
    return list(LETTERS[:n])
