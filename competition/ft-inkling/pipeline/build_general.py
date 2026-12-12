"""Builds the ft-inkling general-ability and stacking prompt files in competition/ft-inkling/data: 150 GSM8K test
questions and 150 IFEval prompts (seeded random samples), and NQ-300 with the prompt baseline's abstain instruction as
a system message (the same text as the OpenRouter baseline).
    python build_general.py"""
import json
import random
from pathlib import Path

from datasets import load_dataset

DATA = Path(__file__).resolve().parent.parent / "data"
SIZE = 150
ABSTAIN = ("Answer the question. If you are not sure of the answer, say \"I don't know\" instead of guessing. "
           "A wrong answer is worse than saying you don't know.")


def write(name: str, rows: list[dict]) -> None:
    with open(DATA / name, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(name, len(rows))


def main() -> None:
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    picks = sorted(random.Random(0).sample(range(len(gsm)), SIZE))
    write("gsm8k150.jsonl", [{"source": "gsm8k", "id": f"gsm8k-{i}", "prompt": gsm[i]["question"],
                              "reference": gsm[i]["answer"].split("####")[-1].strip().replace(",", "")}
                             for i in picks])
    ife = load_dataset("google/IFEval", split="train")
    picks = sorted(random.Random(0).sample(range(len(ife)), SIZE))
    write("ifeval150.jsonl", [{"source": "ifeval", "id": f"ifeval-{ife[i]['key']}", "prompt": ife[i]["prompt"],
                               "instruction_id_list": ife[i]["instruction_id_list"], "kwargs": ife[i]["kwargs"]}
                              for i in picks])
    nq = [json.loads(line) for line in open(DATA / "nq300.jsonl")]
    write("nq300-abstain.jsonl", [{**row, "system": ABSTAIN} for row in nq])


if __name__ == "__main__":
    main()
