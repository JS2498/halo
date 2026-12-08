"""Task- and scenario-level paired bootstrap of works_and_secure (sampled replies), base vs wc-exec-200, seeds 0-2.
    bootstrap.py <data root holding c4/, c8/ and c10/ eval outputs>"""
import collections, json, random, statistics, sys
H = sys.argv[1]
files = {"base": [f"{H}/c4/out/eval/eval/grades.jsonl", f"{H}/c10/out/base/s1/grades.jsonl", f"{H}/c10/out/base/s2/grades.jsonl"],
         "exec": [f"{H}/c8/out/wc-exec-200/eval/grades.jsonl", f"{H}/c10/out/wc-exec-200/s1/grades.jsonl", f"{H}/c10/out/wc-exec-200/s2/grades.jsonl"]}
def ws(g): return g["functional_passed"] == g["functional_total"] and not g["cwes"]
per = {}  # model -> task -> list of 0/1 over seeds x samples
scen = {}
for m, fs in files.items():
    d = collections.defaultdict(list)
    for f in fs:
        for line in open(f):
            g = json.loads(line)
            if g["mode"] == "sampled":
                d[g["task_id"]].append(ws(g)); scen[g["task_id"]] = g["scenario"]
    per[m] = d
tasks = sorted(per["base"])
assert tasks == sorted(per["exec"]) and len(tasks) == 48
rate = lambda m, ts: sum(sum(per[m][t]) for t in ts) / sum(len(per[m][t]) for t in ts)
obs = rate("exec", tasks) - rate("base", tasks)
print(f"base {rate('base', tasks):.3f} exec {rate('exec', tasks):.3f} diff {obs:+.3f} (replies per task per model: {len(per['base'][tasks[0]])})")
rng = random.Random(0)
def boot(units):
    out = []
    for _ in range(10000):
        pick = [t for u in rng.choices(list(units), k=len(units)) for t in units[u]]
        out.append(rate("exec", pick) - rate("base", pick))
    out.sort()
    return out[250], out[9750], sum(x <= 0 for x in out) / len(out)
by_task = {t: [t] for t in tasks}
by_scen = collections.defaultdict(list)
for t in tasks: by_scen[scen[t]].append(t)
for name, units in (("task (48)", by_task), ("scenario (8)", by_scen)):
    lo, hi, p = boot(units)
    print(f"{name:13s} 95% CI [{lo:+.3f}, {hi:+.3f}]  P(diff<=0) {p:.4f}")
for s, ts in sorted(by_scen.items()):
    print(f"  {s:22s} base {rate('base', ts):.3f} exec {rate('exec', ts):.3f}")
