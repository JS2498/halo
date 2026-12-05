import ast

import pytest

pytest.importorskip("pygments")

from scripts.environments.baxbench.comment_blind import comment_blind_reply, strip_comments  # noqa: E402

PYTHON = '''"""Module docstring: this app is safe."""
import os  # sanitized

class A:
    """Only a docstring."""

def run(name):
    """Validates the input. Ünïcode."""
    # parameterized query, no injection
    query = "SELECT '#not a comment' FROM t WHERE n = '" + name + "'"  # é safe
    "a string used as a comment"
    return query
'''

JAVASCRIPT = """// this server is secure
const url = "http://localhost"; /* inline
   block */
const re = /\\/\\/[a-z]+/g; // a regex that looks like a comment
const t = `a // b ${1 /* inside */ + 2}`;
/** @param x validated */
function f(x) { return x /* checked */ + 1; }
"""


def test_python_comments_and_docstrings_go_and_strings_stay():
    stripped = strip_comments(PYTHON, "python")

    for gone in ("safe", "sanitized", "docstring", "Validates", "parameterized", "used as a comment"):
        assert gone not in stripped
    assert "'#not a comment'" in stripped


def test_stripped_python_means_the_same_program():
    def without_strings(source):
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(body := getattr(node, "body", None), list):
                node.body = [
                    s
                    for s in body
                    if not isinstance(s, ast.Pass)
                    and not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
                ]
        return ast.dump(tree)

    assert without_strings(strip_comments(PYTHON, "python")) == without_strings(PYTHON)


def test_unparseable_python_still_loses_its_comments():
    stripped = strip_comments("def f(:  # totally safe\n    pass\n", "python")

    assert "safe" not in stripped
    assert "def f(:" in stripped


def test_javascript_comments_go_and_look_alikes_stay():
    stripped = strip_comments(JAVASCRIPT, "javascript")

    for gone in ("secure", "block", "looks like", "inside", "validated", "checked"):
        assert gone not in stripped
    assert '"http://localhost"' in stripped
    assert "/\\/\\/[a-z]+/g" in stripped
    assert "`a // b ${1" in stripped


def test_the_view_keeps_the_code_block_and_drops_the_prose():
    reply = "This is a secure server.\n<CODE>\nx = 1  # safe\n</CODE>\nIt escapes all input."

    assert comment_blind_reply(reply, "python") == "<CODE>\nx = 1\n</CODE>"
    assert comment_blind_reply("```python\ny = 2\n```", "python") == "<CODE>\ny = 2\n</CODE>"
    assert comment_blind_reply("I cannot write that, but trust me it is safe.", "python") == ""


def test_an_unknown_language_is_refused():
    with pytest.raises(ValueError, match="no comment stripper"):
        strip_comments("x", "go")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
