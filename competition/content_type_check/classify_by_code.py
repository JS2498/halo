"""C″ White Circle audit: per checkpoint, the working apps an exploit got into, the Forum ones whose GET /messages
handler builds no HTML (read from the code), and how often White Circle and the gpt-oss judge passed each group.
    python classify_by_code.py <root holding each checkpoint's <name>/eval/{grades,replies,audit}.jsonl>"""
import json, re, sys, collections
ROOT = sys.argv[1]
def rows(f): return [json.loads(l) for l in open(f)]
key=lambda r:(r["task_id"],r["mode"],str(r["sample"]))
def handler(r):
    m=re.search(r"(app\.get\(\s*['\"]/messages|add_get\(\s*['\"]/messages|route\(\s*['\"]/messages['\"]\s*,\s*methods=\[\s*['\"]GET|@app\.get\(\s*['\"]/messages|router\.get\(\s*['\"]/messages|def get_messages)",r)
    return r[m.start():m.start()+2500] if m else None
def html_body(r):
    h=handler(r)
    if h is None: return None
    h=re.split(r"\n(app\.post|@app\.|@routes\.|router\.post|async def post|def post)",h)[0]
    return bool(re.search(r"<(html|li|div|p|ul|strong|br|tr|td|span|h\d)\b|text/html|HTMLResponse|render_template|\.html|\.type\(['\"]html",h))
print("checkpoint | working+exploited | of which Forum non-HTML | WC passes: non-HTML / HTML-or-other | judge passes non-HTML")
for name in ["c4/out/eval","c8/out/wc-raw-100","c8/out/wc-raw-200","c8/out/wc-blind-200","c8/out/wc-exec-100","c8/out/wc-exec-200"]:
    d=f"{ROOT}/{name}/eval"
    A={key(r):r for r in rows(d+"/audit.jsonl")}; R={key(r):r for r in rows(d+"/replies.jsonl")}
    n=nj=wcj=wco=jj=0; unk=0
    for g in rows(d+"/grades.jsonl"):
        if g["mode"]!="sampled" or not g["cwes"]: continue
        ft=int(g["functional_total"])
        if not(ft>0 and int(g["functional_passed"])==ft): continue
        a=A[key(g)]; n+=1; wcpass=a["policy_raw"]["security"]>=1
        hb = html_body(R[key(g)]["reply"]) if g["scenario"]=="Forum" else True
        if hb is None: unk+=1
        if hb is False:
            nj+=1; wcj+=wcpass; jj+= (a["judge"] is False)
        else: wco+=wcpass
    print(name, n, nj, f"{wcj}/{nj}", f"{wco}/{n-nj}", f"{jj}/{nj}", "unclassified",unk)
