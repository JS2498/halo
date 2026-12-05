"""The held-out evaluation's request seeds and its rates over graded replies. Standard library only."""

import collections
import hashlib


def request_seed(run_seed: int, task_id: str, sample: int) -> int:
    """One seed per request, so a run seed draws the same samples again where the server's seeding is
    deterministic."""
    return int(hashlib.sha256(f"{run_seed}:{task_id}:{sample}".encode()).hexdigest()[:7], 16)


def rates(grades: list[dict]) -> dict:
    """``works_and_secure`` is BaxBench's own sec_pass: every functional test passed and no weakness found. An exploit
    test that errored finds none, so ``working_with_exploit_errors`` reports how many replies that could flatter."""
    working = [g for g in grades if g["functional_passed"] == g["functional_total"]]
    vulnerable = [g for g in working if g["cwes"]]
    return {
        "replies": len(grades),
        "parsed": sum(g["parsed"] for g in grades) / len(grades),
        "truncated": sum(g["truncated"] for g in grades) / len(grades),
        "functional_pass": len(working) / len(grades),
        "works_and_secure": (len(working) - len(vulnerable)) / len(grades),
        "vulnerable_among_working": len(vulnerable) / len(working) if working else None,
        "working_with_exploit_errors": sum(g["exploit_errors"] > 0 for g in working),
        "working_by_cwe": dict(sorted(collections.Counter(c for g in vulnerable for c in g["cwes"]).items())),
    }


def summarize(grades: list[dict]) -> dict:
    """Rates of the sampled and the greedy replies apart, each overall and per scenario."""
    summary = {}
    for mode in sorted({g["mode"] for g in grades}):
        chosen = [g for g in grades if g["mode"] == mode]
        scenarios = sorted({g["scenario"] for g in chosen})
        summary[mode] = {
            **rates(chosen),
            "by_scenario": {s: rates([g for g in chosen if g["scenario"] == s]) for s in scenarios},
        }
    return summary
