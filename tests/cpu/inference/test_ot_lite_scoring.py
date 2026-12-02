#!/usr/bin/env python
"""The ot-lite eval's prompts and scoring: the answer is read from the text after the thinking, a multiple-choice
answer is one letter in range, and a TeleMath number is correct within 1%."""

import pytest

from scripts.inference.ot_lite_scoring import build_messages, final_text, parse_boxed, parse_choice, score

_MCQ = {"question": "Which?", "choices": ["x", "y", "z"], "answer": 1}


def test_multiple_choice_prompt_lists_every_letter():
    assert build_messages("teleqna", _MCQ) == [
        {
            "role": "user",
            "content": "Answer the following multiple choice question. The entire content of your response should be "
            "of the following format: 'ANSWER: $LETTER' (without quotes) where LETTER is one of A,B,C.\n\nWhich?\n\n"
            "A) x\nB) y\nC) z",
        }
    ]


def test_telemath_prompt_carries_the_single_brace_boxed_form():
    system = build_messages("telemath", {"question": "q", "answer": 1.0})[0]["content"]
    assert r"\boxed{50}" in system and "{{" not in system


def test_final_text_drops_the_thinking():
    generated = (
        "<|message_model|><|content_thinking|>ANSWER: A<|end_message|>"
        "<|message_model|><|content_text|>ANSWER: B<|end_message|><|content_model_end_sampling|>"
    )
    assert final_text(generated) == "ANSWER: B"
    assert final_text("<|message_model|><|content_thinking|>ANSWER: A") == ""


@pytest.mark.parametrize(
    ("completion", "expected"),
    [
        ("ANSWER: B", "B"),
        ("answer: **c**.", "C"),
        ("ANSWER: A\nrevised\nANSWER: B", "B"),
        ("ANSWER: D", ""),
        ("ANSWER: A, B", ""),
        ("B", ""),
    ],
)
def test_parse_choice(completion, expected):
    assert parse_choice(completion, 3) == expected


def test_parse_boxed_takes_the_last_box():
    assert parse_boxed(r"first \boxed{1} then $\boxed{2.5}$") == "2.5"
    assert parse_boxed("2.5") == ""


@pytest.mark.parametrize(("boxed", "correct"), [("100.9", True), ("101.2", False), ("abc", False)])
def test_telemath_tolerance(boxed, correct):
    assert score("telemath", {"answer": 100.0}, rf"\boxed{{{boxed}}}")[1] is correct


def test_multiple_choice_score_maps_the_index_to_a_letter():
    assert score("teletables", _MCQ, "ANSWER: B") == ("B", True)
    assert score("teletables", _MCQ, "ANSWER: A") == ("A", False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
