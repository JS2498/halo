"""C″ regression check: IFEval, GSM8K and MMLU scores of base and wc-exec-200 from lm-eval's results files (written by
scripts/environments/baxbench/regression.sh), with each score's binomial standard error.
    python competition/heldout/regression_summary.py competition/results/regression"""
import glob
import json
import math
import sys

ROOT = sys.argv[1]
METRICS = {"ifeval": ("ifeval", "prompt_level_strict_acc,none"), "gsm8k": ("gsm8k", "exact_match,flexible-extract")}


def score(path, task):
    j = json.load(open(path))
    if task in METRICS:
        name, metric = METRICS[task]
        return j["results"][name][metric], j["n-samples"][name]["effective"]
    # MMLU flan CoT: lm-eval's group mean weights subjects equally; this is the mean over all questions.
    n = sum(v["effective"] for v in j["n-samples"].values())
    hits = sum(j["results"][k]["exact_match,flexible-extract"] * v["effective"] for k, v in j["n-samples"].items())
    return hits / n, n


print("task | base | wc-exec-200 | change, points | questions | standard error of one score, points")
for task in ("ifeval", "gsm8k", "mmlu_flan_cot_zeroshot"):
    (b, n), (e, _) = (score(glob.glob(f"{ROOT}/{m}/{task}.json")[0], task) for m in ("base", "wc-exec-200"))
    se = 100 * math.sqrt(b * (1 - b) / n)
    print(task, f"{b:.3f}", f"{e:.3f}", f"{100 * (e - b):+.1f}", n, f"{se:.1f}", sep=" | ")
