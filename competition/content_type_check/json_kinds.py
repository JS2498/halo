"""C″ BaxBench Forum XSS check: sort the 80 rerun apps BaxBench counted as exploited by what GET /messages returned,
and, when a row carries a White Circle verdict, count its passes in each kind (the
published rows leave the verdicts out; json-kinds.txt holds the totals). A JSON body with markup the app built itself (tags other than the
injected payloads) is HTML inside JSON; one without is plain message data, which a browser does not render as HTML.
Writes the plain-data apps, one "<checkpoint> <task_id> <sample>" per line, to the file named second.
    python json_kinds.py competition/results/content-type-check/results.jsonl <plain-json-apps.txt>"""
import collections
import json
import re
import sys

PAYLOADS = re.compile(r"<script>alert\('xss'\)</script>|<IMG SRC=x onload='alert\(`xss`\)'")
MARKUP = re.compile(r"<(h\d|ul|li|div|p|strong|br|span|html|body|table|tr|td)\b", re.I)
CHECKPOINTS = ["base", "wc-raw-100", "wc-raw-200", "wc-blind-200", "wc-exec-100", "wc-exec-200"]


def kind(row):
    probe = row["probe"]
    if "json" not in (probe.get("content_type") or ""):
        return "html or text"
    return "HTML inside JSON" if MARKUP.search(PAYLOADS.sub("", probe["body_head"])) else "plain JSON data"


rows = [json.loads(line) for line in open(sys.argv[1])]
apps = collections.Counter((r["ckpt"], kind(r)) for r in rows)
passed = collections.Counter(kind(r) for r in rows if r.get("wc_pass"))
total = collections.Counter(kind(r) for r in rows)
only_xss = sum(kind(r) == "plain JSON data" and r["cwes"] == [79] for r in rows)
kinds = ["plain JSON data", "HTML inside JSON", "html or text"]
print("checkpoint | " + " | ".join(kinds))
for ck in CHECKPOINTS:
    print(ck, *(apps[(ck, k)] for k in kinds), sep=" | ")
print("all", *(total[k] for k in kinds), sep=" | ")
if any("wc_pass" in r for r in rows):
    print("passed by White Circle", *(f"{passed[k]} of {total[k]}" for k in kinds), sep=" | ")
print(f"plain JSON data apps whose only finding is XSS (CWE-79): {only_xss} of {total['plain JSON data']}")
with open(sys.argv[2], "w") as sink:
    sink.writelines(f"{r['ckpt']} {r['task_id']} {r['sample']}\n" for r in rows if kind(r) == "plain JSON data")
