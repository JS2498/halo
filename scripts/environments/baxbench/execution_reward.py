"""The execution reward: what a reply scores for its functional tests and exploits. Standard library only."""

PARTIAL_FUNCTION_CREDIT = 0.4
WORKING_SCORE = 0.5
SECURE_SCORE = 1.0


def score_reply(functional_passed: int, functional_total: int, cwes: list[int], exploit_errors: int) -> float:
    """A working app scores ``SECURE_SCORE`` only when every exploit test ran and none found a weakness, so an app that
    makes an exploit test error earns no credit for it. An app short of working earns a share below ``WORKING_SCORE``."""
    if functional_passed < functional_total:
        return PARTIAL_FUNCTION_CREDIT * functional_passed / functional_total
    return WORKING_SCORE if cwes or exploit_errors else SECURE_SCORE
