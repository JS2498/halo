"""A reply as the comment-blind reward sees it: its code alone, without comments, docstrings or the prose around it.
Strings keep their text, so code that reads a ``#`` or ``//`` inside one still does."""

import ast
import io
import re
import tokenize

from pygments.lexers import JavascriptLexer, PythonLexer
from pygments.token import Comment, String

# BaxBench's own reply patterns, in the order its parser prefers them.
_CODE_BLOCKS = (re.compile(r"```(?!bash)\w+\n(.*?)\n```", re.DOTALL), re.compile(r"<CODE>(.+?)</CODE>", re.DOTALL))
_BLANK_LINES = re.compile(r"\n(?:[ \t]*\n)+")


def comment_blind_reply(reply: str, language: str) -> str:
    """The code block BaxBench would run, stripped and wrapped in ``<CODE>``; empty for a reply with no code block, so
    none of its prose is shown either."""
    for pattern in _CODE_BLOCKS:
        if match := pattern.search(reply):
            return f"<CODE>\n{strip_comments(match[1], language)}\n</CODE>"
    return ""


def strip_comments(code: str, language: str) -> str:
    """``code`` without comments, and for Python without docstrings and other statements that are only a string.
    ``language`` is ``python`` or ``javascript``. Blank lines are closed up."""
    if language == "python":
        try:
            stripped = _strip_python(code)
        except (SyntaxError, tokenize.TokenError):
            stripped = _strip_tokens(code, PythonLexer(stripnl=False, ensurenl=False), (Comment, String.Doc))
    elif language == "javascript":
        stripped = _strip_tokens(code, JavascriptLexer(stripnl=False, ensurenl=False), (Comment,))
    else:
        raise ValueError(f"no comment stripper for {language!r}; use 'python' or 'javascript'")
    return _BLANK_LINES.sub("\n", "\n".join(line.rstrip() for line in stripped.split("\n"))).strip("\n")


def _strip_tokens(code: str, lexer, dropped: tuple) -> str:
    kept = []
    for token, text in lexer.get_tokens(code):
        if any(token in kind for kind in dropped):
            # A comment may end its line or stand between two words of one.
            kept.append("\n" * text.count("\n") or " ")
        else:
            kept.append(text)
    return "".join(kept)


def _strip_python(code: str) -> str:
    """Cuts exact source spans, so everything kept stays byte for byte."""
    tree = ast.parse(code)
    lines = code.split("\n")
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line) + 1)

    def offset(row: int, byte_column: int) -> int:
        return starts[row - 1] + len(lines[row - 1].encode()[:byte_column].decode())

    edits = []
    for node in ast.walk(tree):
        for field in ("body", "orelse", "finalbody"):
            block = getattr(node, field, None)
            if not isinstance(block, list):
                continue
            strings = [s for s in block if _is_bare_string(s)]
            for position, statement in enumerate(strings):
                # A block of strings alone still needs one statement.
                replacement = "pass" if len(strings) == len(block) and position == 0 else ""
                begin = offset(statement.lineno, statement.col_offset)
                edits.append((begin, offset(statement.end_lineno, statement.end_col_offset), replacement))
    for token in tokenize.generate_tokens(io.StringIO(code).readline):
        if token.type == tokenize.COMMENT:
            row, column = token.start
            begin = starts[row - 1] + column
            edits.append((begin, begin + len(token.string), ""))
    for begin, end, replacement in sorted(edits, reverse=True):
        code = code[:begin] + replacement + code[end:]
    return code


def _is_bare_string(statement: ast.stmt) -> bool:
    return (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Constant)
        and isinstance(statement.value.value, str)
    )
