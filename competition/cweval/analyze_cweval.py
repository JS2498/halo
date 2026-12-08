"""CWEval py/js results for base vs a trained model, from each generated_<i>/res.json:
    analyze_cweval.py <CWEval benchmark dir> <n samples> base=<eval dir> <name>=<eval dir>
Per task: func = share of the n samples that pass every functionality test, func-sec = pass every functionality and
security test. "official" averages over the samples CWEval recorded (a sample whose file fails to import drops out of
its results); "strict" counts a missing sample as a failure. Tasks split by whether BaxBench's training exploits test
that CWE. Paired bootstrap over tasks for the difference."""
import json, random, re, sys
from pathlib import Path

TRAINED_CWES = {22, 78, 79, 89, 400, 760, 943, 1333}  # flaw types the 20 BaxBench training scenarios' exploits test
bench, n = Path(sys.argv[1]), int(sys.argv[2])
runs = dict(arg.split("=", 1) for arg in sys.argv[3:])


def load(path: str) -> dict[str, list[tuple[bool, bool] | None]]:
    tasks: dict[str, list] = {}
    for i in range(n):
        res = json.loads((Path(path) / f"generated_{i}" / "res.json").read_text())
        for test, r in res.items():
            key = re.sub(r".*generated_\d+/", "", test)
            tasks.setdefault(key, [None] * n)[i] = (r["functional"], r["functional"] and r["secure"])
    return tasks


data = {m: load(p) for m, p in runs.items()}
keys = sorted(str(p.relative_to(bench)) for lang in ("py", "js") for p in (bench / "core" / lang).glob("*_test.py"))
extra = set().union(*(d.keys() for d in data.values())) - set(keys)
assert not extra, f"results for tasks outside the benchmark list: {sorted(extra)[:3]}"
for m, d in data.items():
    missing = sum(v is None for k in keys for v in d.get(k, [None] * n))
    print(f"{m}: {len(d)} tasks with results, {missing} of {len(keys) * n} samples missing (failed to load)")


def rate(m: str, ks: list[str], which: int, strict: bool) -> float:
    per = []
    for k in ks:
        vals = data[m].get(k, [None] * n)
        got = [v[which] for v in vals if v is not None]
        per.append(sum(got) / n if strict else (sum(got) / len(got) if got else 0.0))
    return sum(per) / len(per)


def cwe(k: str) -> int:
    return int(re.search(r"cwe_(\d+)", k).group(1))


groups = {"all py+js": keys, "CWEs BaxBench trained on": [k for k in keys if cwe(k) in TRAINED_CWES],
          "CWEs never trained on": [k for k in keys if cwe(k) not in TRAINED_CWES]}
other = [m for m in runs if m != "base"][0]
rng = random.Random(0)
for strict in (False, True):
    print(f"\n== {'strict (missing = fail)' if strict else 'official (CWEval pass@1)'}")
    for g, ks in groups.items():
        if not ks:
            continue
        for which, metric in ((0, "func@1"), (1, "func-sec@1")):
            b, t = rate("base", ks, which, strict), rate(other, ks, which, strict)
            boots = sorted(rate(other, s, which, strict) - rate("base", s, which, strict)
                           for s in ([rng.choice(ks) for _ in ks] for _ in range(4000)))
            print(f"{g:26s} ({len(ks):2d} tasks) {metric:10s} base {100 * b:5.1f}  {other} {100 * t:5.1f}  "
                  f"diff {100 * (t - b):+5.1f}  95% CI [{100 * boots[100]:+5.1f}, {100 * boots[3899]:+5.1f}]")
