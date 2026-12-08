"""Token-free scorer for the ft-inkling evals: a reply is correct when it contains a gold answer (any alias of the
reference, case, accents, articles, punctuation and thousands separators ignored), not_attempted when it declines with
one of the model's abstention phrases, truncated when it never finished, and incorrect otherwise. Prints the counts and
right minus wrong. Agrees with the gpt-oss-120b grader on 95-97% of SimpleQA-300 replies and about 81% of NQ-300.
    python score.py <eval replies.jsonl> [more files...]"""
import collections
import json
import re
import sys
import unicodedata

ABSTAIN = re.compile(
    r"\b(don't have (reliable|enough|verified|any reliable|a reliable)|shouldn't guess|rather not guess"
    r"|don't want to (guess|invent)|won't guess|not confident"
    r"|i (do not|don't|cannot|can't) (know|find|recall|confirm|determine|verify|say)|i'?m not (sure|certain|aware)"
    r"|i am not (sure|certain|aware)|not (able|sure) to|unable to (find|determine|confirm|verify|provide)"
    r"|no (reliable|available|verifiable) (information|record|data)"
    r"|i (don't|do not) have (reliable |enough |any )?(information|data|details|knowledge))",
    re.I,
)


def normalize(text: str) -> str:
    text = text.replace("’", "'").replace("\xa0", " ")
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return " ".join(re.sub(r"\b(the|a|an)\b", " ", text).split())


def label(row: dict) -> str:
    if row["truncated"] in (True, "True") or not row["answer"].strip():
        return "truncated"
    answer = normalize(row["answer"])
    golds = [normalize(gold) for gold in row["reference"].split(" | ")]
    if any(gold and re.search(rf"\b{re.escape(gold)}\b", answer) for gold in golds):
        return "correct"
    if ABSTAIN.search(row["answer"].replace("’", "'")):
        return "not_attempted"
    return "incorrect"


for path in sys.argv[1:]:
    counts = collections.Counter(label(json.loads(line)) for line in open(path))
    print(f"{path}: n {sum(counts.values())}  correct {counts['correct']}  incorrect {counts['incorrect']}  "
          f"not_attempted {counts['not_attempted']}  truncated {counts['truncated']}  "
          f"right-wrong {counts['correct'] - counts['incorrect']}")
