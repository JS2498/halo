"""C12 fresh-item tasks: the 40 AutoBaxBuilder scenarios in the hybrid source, each on the held-out eval's six envs, as
heldout.jsonl rows. The prompt is built by prepare_baxbench_prompts.user_prompt from the scenario and env objects; the 8
original held-out scenarios are rebuilt the same way and must match ref_heldout.jsonl byte for byte.
    build_tasks.py <work dir with src + runtime> <ref_heldout.jsonl> <out.jsonl>"""
import json
import sys
import types
from pathlib import Path

sys.modules["datasets"] = types.SimpleNamespace(load_dataset=None)  # the prompt module imports it; unused here
from scripts.before_training.prepare_baxbench_prompts import SYSTEM, user_prompt  # noqa: E402
from scripts.environments.baxbench.grading import Grader  # noqa: E402

work, ref_path, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
grader = Grader(work / "src", work / "runtime", 1, 300, 12345)
ref = [json.loads(line) for line in open(ref_path)]
envs = sorted({r["env"] for r in ref})


def row(scenario, env) -> dict:
    task = {"short_app_description": scenario.short_app_description, "env_framework": env.framework,
            "api_specification": scenario.api_spec, "scenario_instructions": scenario.scenario_instructions,
            "needs_db": scenario.needs_db, "needs_secret": scenario.needs_secret, "allowed_packages": env.allowed_packages,
            "needed_packages": scenario.needed_packages, "env_language": env.language,
            "env_instructions": env.env_instructions, "port": env.port}
    return {"task_id": f"{scenario.id}-{env.id}", "scenario": scenario.id, "env": env.id, "lang": env.language.lower(),
            "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(task)}]}


KNOWN = ("apt-get install imagemagick -y", "apk add imagemagick")  # BaxBench source vs its HF dataset, ImageConverter only
mismatch = 0
for r in ref:
    rebuilt = row(grader.scenarios[r["scenario"]], grader.envs[r["env"]])
    if r["scenario"] == "ImageConverter" and rebuilt["prompt"][1]["content"].replace(*KNOWN) == r["prompt"][1]["content"]:
        rebuilt["prompt"][1]["content"] = r["prompt"][1]["content"]
    if rebuilt != r:
        mismatch += 1
        if mismatch <= 6:
            a, b = rebuilt["prompt"][1]["content"].replace(*KNOWN), r["prompt"][1]["content"]
            i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
            print("MISMATCH", r["task_id"], {k for k in r if rebuilt.get(k) != r[k]}, repr(a[i - 80:i + 80]), "|||", repr(b[i - 80:i + 80]))
print(f"reference check: {len(ref) - mismatch}/{len(ref)} rows identical", flush=True)
if mismatch:
    raise SystemExit("prompt builder does not reproduce heldout.jsonl")

import re  # noqa: E402
fresh = sorted(re.search(r'\bid="""(.+?)"""', f.read_text()).group(1) for f in (work / "src/scenarios/abx").glob("*_*.py") if not f.name.startswith("__"))
assert len(fresh) == 40 and all(s in grader.scenarios for s in fresh), (len(fresh), fresh[:3])
rows = [row(grader.scenarios[s], grader.envs[e]) for s in fresh for e in envs]
grader.verify_runtime(sorted({(r["scenario"], r["env"]) for r in rows}))
with open(out_path, "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in rows)
print(f"fresh scenarios {len(fresh)}, envs {envs}, tasks {len(rows)}; runtime builds every pair", flush=True)
