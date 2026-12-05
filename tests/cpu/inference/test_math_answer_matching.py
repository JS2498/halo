import pytest

from scripts.inference.math_answer_matching import is_same_answer

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize(
    ("predicted", "gold"),
    [
        (r"\dfrac{1}{2}", r"\frac12"),
        (r"\left( 3, \frac{\pi}{2} \right)", r"\left( 3, \frac{\pi}{2} \right)"),
        (r"(3,\frac{\pi}{2})", r"\left( 3, \frac{\pi}{2} \right)"),
        (r"90^\circ", "90"),
        (r"2\sqrt3", r"2\sqrt{3}"),
        (r"5\text{ cm}", "5"),
        ("14.", "14"),
    ],
)
def test_spellings_of_one_answer_match(predicted, gold):
    assert is_same_answer(predicted, gold)


@pytest.mark.parametrize(
    ("predicted", "gold"),
    [("", ""), ("12", "21"), (r"\frac{1}{2}", r"\frac{2}{1}"), ("(1,2)", "[1,2]"), ("-3", "3")],
)
def test_different_or_missing_answers_do_not_match(predicted, gold):
    assert not is_same_answer(predicted, gold)
