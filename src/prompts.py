"""Prompt construction and answer parsing for the four inference strategies.

Strategies: text_only, direct, caption (evidence-then-answer), self-consistency
(uses the same `direct` prompt but sampled multiple times).

Leakage rule: prompts may include ScienceQA `hint` and `lecture` (these are part
of the question context), but NEVER the gold `answer`/`answer_letter` or the
`explanation`/`solution` text.
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

from utils import option_letters

ANSWER_FORMAT = (
    "Respond in EXACTLY this format and nothing else:\n"
    "Answer: <one option letter>\n"
    "Reason: <one short sentence>"
)

CAPTION_FORMAT = (
    "Respond in EXACTLY this format and nothing else:\n"
    "Evidence: <one sentence describing the relevant visual evidence>\n"
    "Answer: <one option letter>\n"
    "Reason: <one short sentence>"
)


def _choice_block(choices: List[str]) -> str:
    letters = option_letters(len(choices))
    return "\n".join(f"{l}. {c}" for l, c in zip(letters, choices))


def _context_block(rec: Dict) -> str:
    """Allowed context only (hint + lecture). No gold answer / explanation."""
    parts = []
    if rec.get("hint"):
        parts.append(f"Hint: {rec['hint']}")
    if rec.get("lecture"):
        # keep it short to avoid blowing up the context window
        lecture = rec["lecture"]
        if len(lecture) > 600:
            lecture = lecture[:600] + " ..."
        parts.append(f"Background: {lecture}")
    return "\n".join(parts)


def build_prompt(rec: Dict, strategy: str) -> str:
    """Return the text prompt for a record under a given strategy."""
    q = rec["question"]
    choices = _choice_block(rec["choices"])
    ctx = _context_block(rec)
    header = "You are answering a multiple-choice science question."
    if strategy == "text_only":
        header += " Ignore any image; answer from the text only."

    blocks = [header]
    if ctx:
        blocks.append(ctx)
    blocks.append(f"Question: {q}")
    blocks.append(f"Options:\n{choices}")
    blocks.append(CAPTION_FORMAT if strategy == "caption" else ANSWER_FORMAT)
    return "\n\n".join(blocks)


def build_verifier_prompt(rec: Dict, cand_a: str, cand_b: str) -> str:
    """Ask the model to choose between the top-2 candidate option letters."""
    choices = _choice_block(rec["choices"])
    return (
        "You previously considered two possible answers to this question.\n"
        f"Question: {rec['question']}\n"
        f"Options:\n{choices}\n\n"
        f"Candidate answers: {cand_a} and {cand_b}.\n"
        "Check the image evidence and the question constraints, then decide which "
        "candidate is better supported. Respond EXACTLY as:\n"
        "Final Answer: <one option letter>\n"
        "Verifier Reason: <one short sentence>"
    )


_ANS_RE = re.compile(r"(?:final\s+answer|answer)\s*[:：]\s*\(?\s*([A-J])", re.IGNORECASE)
_BARE_RE = re.compile(r"\b([A-J])\b")


def parse_answer(text: str, n_options: int) -> Tuple[str, bool]:
    """Extract an option letter from model output.

    Returns (letter, parse_ok). letter is "" if nothing valid was found.
    Only letters within the valid option range are accepted.
    """
    if not text:
        return "", False
    valid = set(option_letters(n_options))
    m = _ANS_RE.search(text)
    if m and m.group(1).upper() in valid:
        return m.group(1).upper(), True
    # fallback: first standalone valid letter anywhere in the text
    for m in _BARE_RE.finditer(text.upper()):
        if m.group(1) in valid:
            return m.group(1), True
    return "", False
