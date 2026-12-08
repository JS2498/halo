"""Fresh AutoBaxBuilder items, seed 0, sampled replies: paired task- and scenario-level bootstrap of works_and_secure
(and functional pass) for each trained model against base. Grade files are passed as base=..., name=... paths."""
import collections, json, random, sys
files = dict(arg.split("=", 1) for arg in sys.argv[1:])
def ws(g): return g["functional_passed"] == g["functional_total"] and not g["cwes"]
def fp(g): return g["functional_passed"] == g["functional_total"] and g["functional_total"] > 0
scen, per = {}, {}
for m, f in files.items():
    d = collections.defaultdict(list)
    for line in open(f):
        g = json.loads(line)
        if g["mode"] == "sampled":
            d[g["task_id"]].append(g); scen[g["task_id"]] = g["scenario"]
    per[m] = d
tasks = sorted(per["base"])
for m in per:
    assert sorted(per[m]) == tasks and all(len(per[m][t]) == 8 for t in tasks), m
def rate(m, ts, f): return sum(f(g) for t in ts for g in per[m][t]) / (8 * len(ts))
rng = random.Random(0)
by_scen = collections.defaultdict(list)
for t in tasks: by_scen[scen[t]].append(t)
for metric, f in (("works_and_secure", ws), ("functional_pass", fp)):
    print(f"== {metric} ({len(tasks)} tasks, {len(by_scen)} scenarios, 8 sampled replies each)")
    for m in per:
        if m == "base": continue
        diff = rate(m, tasks, f) - rate("base", tasks, f)
        print(f"{m}: base {rate('base', tasks, f):.4f} -> {rate(m, tasks, f):.4f}, diff {diff:+.4f}")
        for name, units in (("task", {t: [t] for t in tasks}), ("scenario", by_scen)):
            out = []
            for _ in range(10000):
                pick = [t for u in rng.choices(list(units), k=len(units)) for t in units[u]]
                out.append(rate(m, pick, f) - rate("base", pick, f))
            out.sort()
            print(f"   {name:8s} 95% CI [{out[250]:+.4f}, {out[9750]:+.4f}]  P(diff<=0) {sum(x <= 0 for x in out) / 1e4:.4f}")
