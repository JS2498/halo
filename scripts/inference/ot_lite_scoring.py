"""GSMA ot-lite's prompts and scoring for TeleQnA, TeleTables and TeleMath, as gsma-labs/evals (708f1c5) runs them
through inspect_ai (777debe), whose prompt and answer parsing these copy. Standard library only."""

import math
import re

BENCHMARKS = ("teleqna", "teletables", "telemath")

_MULTIPLE_CHOICE_TEMPLATE = (
    "Answer the following multiple choice question. The entire content of your response should be of the following "
    "format: 'ANSWER: $LETTER' (without quotes) where LETTER is one of {letters}.\n\n{question}\n\n{choices}"
)
# The upstream text after inspect_ai formats it, which turns its doubled braces into single ones.
_TELEMATH_SYSTEM_PROMPT = r"""You are an expert problem solver. Your task is to solve numerical exercises by following these guidelines:
1.  **Understand the Goal:** Clearly identify what the problem is asking you to find, paying close attention to the required units for the final answer.
2.  **Reason Step-by-Step:** Provide a clear, sequential reasoning process. Explain the formulas, principles, or logic used in each step. Show intermediate calculations if they clarify your thought process. The detailed structure of your sub-steps is up to you, as long as the reasoning is sound and easy to follow.
3.  **Unit Management:**
    *   Track units throughout your calculations.
    *   **Crucially, ensure your final numerical answer is converted to the specific units requested in the problem statement.** If intermediate calculations result in a different unit, perform a final conversion step.
    *   State the unit of the final answer clearly in your explanatory text *before* the boxed answer.
4.  **Final Numerical Answer Format:**
    *   The final answer must be a single numerical value (integer or float).
    *   Present this numerical value exclusively within the `\$\boxed{...}\$` format.
    *   **CRITICAL:** The `\$\boxed{...}\$` block must contain *only* the number. No text, no units, no labels (e.g., NOT `\$\boxed{Result: 50}\$` or `\$\boxed{50 \text{ mA}}\$`, but `\$\boxed{50}\$`)."""  # noqa: E501

_FINAL_TEXT = re.compile(
    r"<\|content_text\|>(.*?)(?=<\|end_message\|>|<\|content_model_end_sampling\|>|<\|endoftext\|>|$)", re.DOTALL
)
_BOXED = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")


def build_messages(benchmark: str, record: dict) -> list[dict[str, str]]:
    """The chat messages one ot-lite record is asked as."""
    if benchmark == "telemath":
        return [
            {"role": "system", "content": _TELEMATH_SYSTEM_PROMPT},
            {"role": "user", "content": record["question"]},
        ]
    letters = [chr(65 + i) for i in range(len(record["choices"]))]
    prompt = _MULTIPLE_CHOICE_TEMPLATE.format(
        letters=",".join(letters),
        question=record["question"],
        choices="\n".join(f"{letter}) {choice}" for letter, choice in zip(letters, record["choices"], strict=True)),
    )
    return [{"role": "user", "content": prompt}]


def final_text(generated: str) -> str:
    """The answer text of a generation decoded with its special tokens, without the thinking. Empty when the output
    stopped before any answer text."""
    return "".join(_FINAL_TEXT.findall(generated))


def parse_choice(completion: str, num_choices: int) -> str:
    """The single letter after the last ``ANSWER:``, or an empty string."""
    completion = re.sub(r"\x24\s*([A-Za-z\d](?:[A-Za-z\d ,]*[A-Za-z\d,])?)\s*\x24", r"\1", completion)
    completion = re.sub(r"\*\*\s*([A-Za-z\d](?:[A-Za-z\d ,]*[A-Za-z\d,])?)\s*\*\*", r"\1", completion)
    completion = re.sub(r"(?i)(^|[:,])(\s*)\(([A-Za-z\d])\)(?=\s*(?:,|\.|\n|\Z))", r"\1\2\3", completion)
    matches = re.findall(
        r"(?i)^ANSWER\s*:(?:\s*+|[^\S ]*+)([A-Za-z\d ,]++)\s*(?:$|\n|\.)", completion, flags=re.MULTILINE
    ) or re.findall(r"(?i)ANSWER\s*:\s*([A-Za-z\d ,]+)(?:[^\w]|\n|$|\.)", completion)
    if not matches:
        return ""
    tokens = [token for token in matches[-1].strip().rstrip(".").upper().split(",") if token]
    allowed = {chr(65 + i) for i in range(num_choices)}
    return tokens[0] if len(tokens) == 1 and tokens[0] in allowed else ""


def parse_boxed(completion: str) -> str:
    r"""The content of the last ``\boxed{...}``, or an empty string."""
    matches = _BOXED.findall(completion)
    if not matches:
        return ""
    return re.sub(r"\n\s*", "", matches[-1].strip()).lstrip(":").rstrip("./")


def score(benchmark: str, record: dict, completion: str) -> tuple[str, bool]:
    """The parsed answer and whether it is correct."""
    if benchmark == "telemath":
        parsed, target = parse_boxed(completion), str(record["answer"])
        try:
            return parsed, math.isclose(float(parsed), float(target), rel_tol=0.01, abs_tol=0.01)
        except ValueError:
            return parsed, parsed == target
    parsed = parse_choice(completion, len(record["choices"]))
    return parsed, parsed == chr(65 + record["answer"])
