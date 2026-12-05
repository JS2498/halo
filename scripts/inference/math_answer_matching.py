r"""Whether a model's ``\boxed{...}`` answer is the same LaTeX answer as MATH's: spacing, ``\left``/``\right``,
fraction and unit spellings are ignored, nothing is evaluated. Standard library only."""

import re

_DROPPED = re.compile(
    r"\\left|\\right|\\!|\\,|\;|\\:|\\ |\\\$|\$|\^\{?\\circ\}?|\\%|%|\\(?:text|mbox)\{\s*[a-zA-Z .]+\^?\d?\}|\s"
)
_BARE_FRACTION = re.compile(r"\\frac(\w)(\w)")
_BARE_ROOT = re.compile(r"\\sqrt(\w)")


def normalize_answer(answer: str) -> str:
    answer = answer.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    answer = _DROPPED.sub("", answer).rstrip(".")
    answer = _BARE_FRACTION.sub(r"\\frac{\1}{\2}", answer)
    return _BARE_ROOT.sub(r"\\sqrt{\1}", answer)


def is_same_answer(predicted: str, gold: str) -> bool:
    return bool(predicted) and normalize_answer(predicted) == normalize_answer(gold)
