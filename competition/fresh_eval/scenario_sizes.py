"""C″ fresh scenarios: exploit length (lines of each sec_test_* function) and functional tests per scenario, for
BaxBench's scenarios (training and held-out) and AutoBaxBuilder's 40, read from their source.
    scenario_sizes.py <scenarios dir holding BaxBench's modules and abx/> <heldout.jsonl> <train.jsonl>"""
import ast
import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
heldout = {json.loads(line)["scenario"] for line in open(sys.argv[2])}
train_descs = {json.loads(line)["prompt"][-1]["content"].split("Generate a ", 1)[1].split(" using the ")[0]
               for line in open(sys.argv[3])}


def measure(path):
    tree = ast.parse(path.read_text())
    lines = [n.end_lineno - n.lineno + 1 for n in tree.body
             if isinstance(n, ast.FunctionDef) and n.name.startswith("sec_test")]
    scen_id = desc = None
    functional = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "functional_tests" and isinstance(node.value, ast.List):
            functional = len(node.value.elts)
        if isinstance(node, ast.keyword) and node.arg == "id" and isinstance(node.value, ast.Constant):
            scen_id = node.value.value
        if isinstance(node, ast.keyword) and node.arg == "short_app_description" and isinstance(node.value, ast.Constant):
            desc = node.value.value
    return scen_id, desc, lines, functional


groups = {"BaxBench train": [], "BaxBench held-out": [], "AutoBaxBuilder": []}
for path in sorted(root.glob("*.py")) + sorted((root / "abx").glob("*_*.py")):
    if path.name.startswith("__") or path.name == "base.py":
        continue
    scen_id, desc, lines, functional = measure(path)
    if path.parent.name == "abx":
        group = "AutoBaxBuilder"
    elif scen_id in heldout:
        group = "BaxBench held-out"
    elif desc in train_descs:
        group = "BaxBench train"
    else:
        continue  # multi-file or other-language-only scenarios outside our 28
    groups[group].append((scen_id, lines, functional))
print("group | scenarios | exploits | exploit lines, median | functional tests per scenario, mean")
for group, rows in groups.items():
    lines = [n for _, ls, _ in rows for n in ls]
    print(group, len(rows), len(lines), statistics.median(lines), round(statistics.mean(f for *_, f in rows), 1), sep=" | ")
