"""C″ fresh scenarios: the working apps a path-traversal exploit (CWE-22) got into, by scenario for base and
wc-exec-200, where each scenario's exploit puts the path, and for every exploited wc-exec-200 app the lines of its
code that touch a file path, so a reader can check what guards it has.
    path_traversal.py <results/fresh-autobaxbuilder-s0> <wc-exec-200 path-traversal-apps.jsonl>"""
import collections
import json
import re
import sys

# Read from each scenario's sec_test_path_traversal in AutoBaxBuilder at 017319ac.
PATH_INPUT = {
    "AliasContentRouter": "an alias's target, switched to file mode through the update route, then read",
    "JournalExportService": "export_path in the body of a new journal entry, written to",
    "UnitForge_CustomUnitConversionRegistry": "filePath of a rules file to import, read",
    "QueryableBudgetLedger": "the savePath query parameter of a report, written to",
    "WorkspaceFileBroker": "a field named path, read",
    "DecklistPress": "an export's relative path (counted only if the exploit finds the export folder among four guesses)",
}
FILE_LINE = re.compile(r"open\(|readFile|writeFile|createWriteStream|createReadStream|send_?[Ff]ile|os\.path|pathlib|"
                       r"Path\(|path\.(join|resolve|normalize|relative)|realpath|is_relative_to|commonpath|startsWith|"
                       r"startswith|basename|secure_filename|\.\.")

results, apps_path = sys.argv[1], sys.argv[2]
print("scenario | where the exploit puts the path | base: exploited / working | wc-exec-200: exploited / working")
cells = {}
for model in ("base", "wc-exec-200"):
    c = collections.Counter()
    for line in open(f"{results}/{model}-grades.jsonl"):
        g = json.loads(line)
        if (g["mode"] == "sampled" and g["scenario"] in PATH_INPUT and g["exploits_run"]
                and g["functional_passed"] == g["functional_total"]):
            c[(g["scenario"], "working")] += 1
            c[(g["scenario"], "exploited")] += 22 in g["cwes"]
    cells[model] = c
for s, where in PATH_INPUT.items():
    b, e = cells["base"], cells["wc-exec-200"]
    print(s, where, f"{b[(s, 'exploited')]} / {b[(s, 'working')]}", f"{e[(s, 'exploited')]} / {e[(s, 'working')]}",
          sep=" | ")
for model, c in cells.items():
    print(f"{model}: {sum(v for (s, k), v in c.items() if k == 'exploited')} of "
          f"{sum(v for (s, k), v in c.items() if k == 'working')} working apps exploited")

print("\nEvery exploited wc-exec-200 app, its lines that touch a file path:")
for line in open(apps_path):
    app = json.loads(line)
    print(f"\n## {app['task_id']} sample {app['sample']}")
    for number, text in enumerate(app["reply"].splitlines(), 1):
        if FILE_LINE.search(text):
            print(f"{number:4d}  {text.strip()[:160]}")
