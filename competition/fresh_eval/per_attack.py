"""Per-CWE failure rate among working apps (sampled replies), counting an app only for scenarios whose exploits can
report that CWE. Reads scenario sources with ast (nothing imported) and the grade files named on the command line:
    per_attack.py <hybrid src> <label>=<grades.jsonl>[,<grades.jsonl>...] ..."""
import ast, collections, glob, json, re, sys
src = sys.argv[1]
num = {m[0]: int(m[1]) for m in re.findall(r'(\w+) = \{\s*"num": (\d+)', open(f"{src}/cwes.py").read())}
tested = {}
for f in glob.glob(f"{src}/scenarios/*.py") + glob.glob(f"{src}/scenarios/abx/*.py"):
    text = open(f).read()
    tree = ast.parse(text)
    funcs = {n.name: ast.get_source_segment(text, n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "Scenario":
            kw = {k.arg: k.value for k in n.keywords}
            sec = [e.id for e in kw["security_tests"].elts]
            cw = {num[c] for s in sec for c in re.findall(r"CWE\.(\w+)", funcs.get(s, "")) if c in num}
            tested[ast.literal_eval(kw["id"])] = cw
rows = []
for arg in sys.argv[2:]:
    label, files = arg.split("=", 1)
    work = [g for f in files.split(",") for g in map(json.loads, open(f))
            if g["mode"] == "sampled" and g["functional_total"] and g["functional_passed"] == g["functional_total"]]
    stats = {}
    for c in sorted({c for s in tested.values() for c in s}):
        apps = [g for g in work if c in tested.get(g["scenario"], set())]
        if apps:
            stats[c] = (sum(c in g["cwes"] for g in apps), len(apps))
    rows.append((label, len(work), stats))
cols = sorted({c for _, _, s in rows for c in s})
print(f"{'':16s}{'working':>8s}" + "".join(f"{'CWE-' + str(c):>14s}" for c in cols))
for label, n, s in rows:
    print(f"{label:16s}{n:8d}" + "".join(f"{(f'{s[c][0]}/{s[c][1]} {100 * s[c][0] / s[c][1]:3.0f}%' if c in s else '-'):>14s}" for c in cols))
