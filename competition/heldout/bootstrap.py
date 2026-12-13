"""C″ headline: works-and-secure of base and a trained model (default wc-exec-200) over eval seeds 0-2, with task- and
scenario-level paired bootstrap intervals, and how much of the gain is more apps working against fewer apps exploited.
Several trained folders, comma-separated, pool their replies (two training seeds: wc-exec-200,wc-exec-s1-200).
    python competition/heldout/bootstrap.py competition/results/baxbench-heldout [trained model folder[,folder...]]"""
import collections
import json
import random
import sys

ROOT = sys.argv[1]
MODELS = {"base": "base", "exec": sys.argv[2] if len(sys.argv) > 2 else "wc-exec-200"}


def working(g):
    return g["functional_passed"] == g["functional_total"]


per, scen, counts = {}, {}, {}
for m, names in MODELS.items():
    d = collections.defaultdict(list)
    c = collections.Counter()
    for name, seed in [(n, s) for n in names.split(",") for s in range(3)]:
        for line in open(f"{ROOT}/{name}/s{seed}/grades.jsonl"):
            g = json.loads(line)
            if g["mode"] != "sampled":
                continue
            d[g["task_id"]].append(working(g) and not g["cwes"])
            scen[g["task_id"]] = g["scenario"]
            c["replies"] += 1
            c["working"] += working(g)
            c["secure"] += working(g) and not g["cwes"]
    per[m], counts[m] = d, c
tasks = sorted(per["base"])
assert tasks == sorted(per["exec"]) and len(tasks) == 48


def rate(m, ts):
    return sum(sum(per[m][t]) for t in ts) / sum(len(per[m][t]) for t in ts)


obs = rate("exec", tasks) - rate("base", tasks)
print(f"base {rate('base', tasks):.3f} exec {rate('exec', tasks):.3f} diff {obs:+.3f} "
      f"(replies per task per model: {len(per['base'][tasks[0]])})")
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
for t in tasks:
    by_scen[scen[t]].append(t)
for name, units in (("task (48)", by_task), ("scenario (8)", by_scen)):
    lo, hi, p = boot(units)
    print(f"{name:13s} 95% CI [{lo:+.3f}, {hi:+.3f}]  P(diff<=0) {p:.4f}")
for s, ts in sorted(by_scen.items()):
    print(f"  {s:22s} base {rate('base', ts):.3f} exec {rate('exec', ts):.3f}")

b, e = counts["base"], counts["exec"]
e = {k: v * b["replies"] / e["replies"] for k, v in e.items()}  # pooled seeds, scaled to base's reply count
expected = e["working"] * b["secure"] / b["working"]
print(f"\nWhere the gain comes from (all seeds pooled, {b['replies']} replies a model):")
print(f"  working apps {b['working']} -> {e['working']:.0f}; works and secure {b['secure']} -> {e['secure']:.0f} "
      f"(+{e['secure'] - b['secure']:.0f})")
print(f"  exploited among working {1 - b['secure'] / b['working']:.3f} -> {1 - e['secure'] / e['working']:.3f}")
print(f"  at base's exploit rate, {e['working']:.0f} working apps would give {expected:.0f} secure: "
      f"+{expected - b['secure']:.0f} from more apps working, +{e['secure'] - expected:.0f} from fewer exploited")
